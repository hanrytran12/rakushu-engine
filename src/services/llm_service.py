"""LLM Service: Contextual translation, linguistic explanation, and structured OOV learning."""
import os
import json
import re
import time
import logging
from typing import List, Dict, Any, Tuple, Optional
from src.models import (
    TokenModel,
    DictionaryEntry,
    OovCandidate,
    CandidateResolutionState,
    SentenceResolutionReport,
)
from src.services.candidate_resolver import CandidateResolver

logger = logging.getLogger("RakushuPipeline")


class LlmEnrichmentService:
    """Enriches transcription with contextual translation, retries, and OOV candidate extraction."""

    def __init__(self):
        self.local_llm_url = os.environ.get("LOCAL_LLM_URL", "http://localhost:11434")
        self.local_llm_model = os.environ.get("LOCAL_LLM_MODEL", "qwen3:4b")
        self.timeout = float(os.environ.get("LLM_TIMEOUT", "3600.0"))
        self.max_retries = int(os.environ.get("LLM_MAX_RETRIES", "3"))
        self.last_sentence_translation_failed = False
        self.last_resolution_report: Optional[SentenceResolutionReport] = None
        self.last_chunk_metrics: Dict[str, Any] = {}
        self._candidate_resolver = CandidateResolver()

    def _call_llm(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_attempts: Optional[int] = None,
        request_purpose: str = "generic",
    ) -> Optional[Dict[str, Any]]:
        """Invokes local LLM with bounded retries and returns parsed JSON or None."""
        base = self.local_llm_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        sys_content = system_prompt or "You are Rakushu AI Linguistic Engine. Return JSON only."
        default_num_ctx = max(1, int(os.environ.get("LLM_NUM_CTX", "4096")))
        long_prompt_num_ctx = max(1, int(os.environ.get("LLM_LONG_PROMPT_NUM_CTX", "8192")))
        long_prompt_threshold = max(1, int(os.environ.get("LLM_LONG_PROMPT_THRESHOLD_CHARS", "8000")))
        num_ctx = (
            max(default_num_ctx, long_prompt_num_ctx)
            if len(prompt) > long_prompt_threshold
            else default_num_ctx
        )
        base_options = {
            "temperature": 0.3,
            "repeat_penalty": 1.15,
            "top_p": 0.9,
            "num_ctx": num_ctx,
        }
        retry_options = [
            base_options,
            {"temperature": 0.2, "repeat_penalty": 1.20, "top_p": 0.85, "num_predict": 512, "num_ctx": num_ctx},
            {"temperature": 0.1, "repeat_penalty": 1.25, "top_p": 0.80, "num_predict": 256, "num_ctx": num_ctx},
        ]
        last_status = 0

        attempts = max(1, max_attempts if max_attempts is not None else self.max_retries)
        for attempt in range(1, attempts + 1):
            payload = {
                "model": self.local_llm_model,
                "messages": [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": prompt}
                ],
                "think": False, "stream": False, "format": "json",
                "options": retry_options[min(attempt - 1, len(retry_options) - 1)]
            }
            diagnostics_enabled = os.environ.get("RAKUSHU_LLM_DIAGNOSTICS", "0") == "1"
            request_tag = time.time_ns() if diagnostics_enabled else None
            request_started = time.perf_counter()
            try:
                import requests
                res = requests.post(f"{base}/api/chat", json=payload, timeout=self.timeout)
                request_elapsed_ms = (time.perf_counter() - request_started) * 1000
                last_status = res.status_code
                if diagnostics_enabled and res.status_code != 200:
                    logger.info(
                        "[LLM DIAGNOSTIC %s] purpose=%s model=%s attempt=%s status=%s "
                        "outcome=http_error request_ms=%.2f response_chars=%s",
                        request_tag, request_purpose, self.local_llm_model, attempt, res.status_code,
                        request_elapsed_ms, len(str(getattr(res, "text", "") or "")),
                    )
                if res.status_code == 200:
                    response_payload = res.json()
                    raw_content = response_payload.get("message", {}).get("content", "")
                    if diagnostics_enabled:
                        def metric_number(field: str):
                            try:
                                value = float(response_payload.get(field))
                                if value < 0:
                                    return None
                                return int(value) if value.is_integer() else value
                            except (TypeError, ValueError):
                                return None

                        def metric_ms(field: str):
                            value = metric_number(field)
                            return round(value / 1_000_000, 2) if value is not None else "n/a"

                        def metric_display(field: str):
                            value = metric_number(field)
                            return value if value is not None else "n/a"

                        def tokens_per_second(count_field: str, duration_field: str):
                            count = metric_number(count_field)
                            duration_ns = metric_number(duration_field)
                            if count is None or duration_ns is None or duration_ns <= 0:
                                return "n/a"
                            return round(count * 1_000_000_000 / duration_ns, 2)

                        logger.info(
                            "[LLM DIAGNOSTIC %s] purpose=%s model=%s attempt=%s status=%s "
                            "prompt_chars=%s response_chars=%s num_ctx=%s http_elapsed_ms=%.2f "
                            "ollama_total_ms=%s model_load_ms=%s prompt_eval_count=%s "
                            "prompt_eval_ms=%s prompt_eval_tokens_per_sec=%s eval_count=%s "
                            "eval_ms=%s generation_tokens_per_sec=%s",
                            request_tag, request_purpose, self.local_llm_model, attempt, res.status_code,
                            len(prompt), len(raw_content), num_ctx, request_elapsed_ms,
                            metric_ms("total_duration"), metric_ms("load_duration"),
                            metric_display("prompt_eval_count"), metric_ms("prompt_eval_duration"),
                            tokens_per_second("prompt_eval_count", "prompt_eval_duration"),
                            metric_display("eval_count"), metric_ms("eval_duration"),
                            tokens_per_second("eval_count", "eval_duration"),
                        )
                    try:
                        data = self._extract_json(raw_content)
                    except Exception as parse_exc:
                        if diagnostics_enabled:
                            logger.warning(
                                "[LLM DIAGNOSTIC %s] purpose=%s JSON parse failed: %s: %s",
                                request_tag, request_purpose, type(parse_exc).__name__, parse_exc,
                            )
                        raise
                    if diagnostics_enabled:
                        returned_sentences = data.get("sentences", [])
                        returned_ids = [
                            item.get("sentence_number")
                            for item in returned_sentences
                            if isinstance(item, dict)
                        ] if isinstance(returned_sentences, list) else []
                        logger.info(
                            "[LLM DIAGNOSTIC %s] purpose=%s parsed_type=%s keys=%s sentence_ids=%s",
                            request_tag, request_purpose, type(data).__name__,
                            list(data.keys()) if isinstance(data, dict) else [],
                            returned_ids,
                        )
                    if data:
                        return data
                response_chars = len(str(getattr(res, "text", "") or ""))
                logger.warning(
                    "[LLM Retry %s/%s] purpose=%s Status %s (response_chars=%s)",
                    attempt, attempts, request_purpose, res.status_code, response_chars,
                )
            except Exception as exc:
                request_elapsed_ms = (time.perf_counter() - request_started) * 1000
                if diagnostics_enabled:
                    logger.info(
                        "[LLM DIAGNOSTIC %s] purpose=%s model=%s attempt=%s outcome=exception "
                        "request_ms=%.2f error_type=%s",
                        request_tag, request_purpose, self.local_llm_model, attempt, request_elapsed_ms,
                        type(exc).__name__,
                    )
                logger.warning(f"[LLM Retry {attempt}/{attempts}] purpose={request_purpose} Call failed: {exc}")

            if attempt < attempts:
                time.sleep(1.0)

        logger.error(
            f"[LLM FAILED] purpose={request_purpose} Failed all {attempts} attempts "
            f"(last_status={last_status})."
        )
        return None

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """Extracts JSON object from response string."""
        try:
            return json.loads(text)
        except Exception:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            return json.loads(m.group(0)) if m else {}

    def build_translation_chunks(
        self,
        sentences: List[str],
        max_chars: int = 900,
        max_sentences: int = 12,
    ) -> List[Tuple[int, int]]:
        """Plans bounded chunks using both character and sentence-count limits.

        Sentence count is the primary safety bound because the chunk response contains
        structured translation/token/OOV data for every sentence.
        """
        chunks: List[Tuple[int, int]] = []
        start = 0
        chars = 0
        for idx, sentence in enumerate(sentences):
            size = len(sentence)
            count = idx - start

            if idx > start and (chars + size > max_chars or count >= max_sentences):
                chunks.append((start, idx))
                start, chars = idx, 0

            chars += size

        if start < len(sentences):
            chunks.append((start, len(sentences)))
        return chunks

    @staticmethod
    def _compact_chunk_prompt_items(
        items: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Compacts token candidates using only pre-existing Vietnamese dictionary meanings."""
        compact_items: List[Dict[str, Any]] = []
        for item in items:
            compact_candidates: Dict[str, Dict[str, Any]] = {}
            raw_candidates = item.get("token_candidates", {})
            if isinstance(raw_candidates, dict):
                for token_key, candidates in raw_candidates.items():
                    if not isinstance(candidates, list):
                        continue

                    entries_by_identity: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
                    for candidate in candidates:
                        if not isinstance(candidate, dict):
                            continue
                        candidate_id = str(candidate.get("candidate_id", "")).strip()
                        meaning = str(candidate.get("meaning", "")).strip()
                        if not candidate_id or not meaning:
                            continue

                        term = str(candidate.get("term", "")).strip()
                        reading = str(candidate.get("reading", "")).strip()
                        dictionary_pos = str(candidate.get("pos", "")).strip()
                        entry_identity = (term, reading, dictionary_pos)
                        entry = entries_by_identity.get(entry_identity)
                        if entry is None:
                            entry = {
                                "term": term,
                                "reading": reading,
                                "pos": dictionary_pos,
                                "candidates": [],
                            }
                            entries_by_identity[entry_identity] = entry
                        entry["candidates"].append({
                            "candidate_id": candidate_id,
                            "meaning_vi": meaning,
                        })

                    if entries_by_identity:
                        first_candidate = next(
                            (
                                candidate for candidate in candidates
                                if isinstance(candidate, dict)
                                and str(candidate.get("candidate_id", "")).strip()
                                and str(candidate.get("meaning", "")).strip()
                            ),
                            {},
                        )
                        compact_candidates[str(token_key)] = {
                            "token": str(first_candidate.get("token", "")).strip(),
                            "lemma": str(first_candidate.get("lemma", "")).strip(),
                            "token_pos": str(first_candidate.get("token_pos", "")).strip(),
                            "entries": list(entries_by_identity.values()),
                        }

            compact_items.append({
                "sentence_number": int(item["sentence_number"]),
                "text": str(item.get("text", "")),
                "token_candidates": compact_candidates,
            })
        return compact_items

    def _translate_chunk_batch(
        self,
        items: List[Dict[str, Any]],
        max_attempts: int = 2,
    ) -> Dict[int, Dict[str, Any]]:
        """Runs one bounded batch request and validates sentence IDs."""
        if not items:
            return {}

        prompt_items = self._compact_chunk_prompt_items(items)
        prompt = f"""Bạn là engine dịch Nhật-Việt cho Rakushu.
Dịch tất cả các câu dưới đây sang tiếng Việt, giữ nguyên số câu và không gộp, bỏ hoặc đổi số câu.
Candidate payload được nhóm theo token_key. Mỗi token có thể có nhiều entries; mỗi entry có term, reading, POS và candidates chứa candidate_id cùng meaning_vi. meaning_vi là nghĩa tiếng Việt có sẵn trong dictionary và là nguồn duy nhất để chọn nghĩa cho token đã biết; hãy giữ nguyên nghĩa đã chọn.
Với MỖI token_key có candidates, trả về đúng một mục trong token_selections cho token_key đó:
- {{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c1"}} nếu có candidate_id phù hợp với ngữ cảnh;
- {{"token_key": "t1", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": null, "reason": "..."}} nếu không có nghĩa nào trong dictionary phù hợp ngữ cảnh;
- {{"token_key": "t1", "status": "AMBIGUOUS", "candidate_id": null, "reason": "..."}} nếu nhiều candidate đều có thể đúng;
- {{"token_key": "t1", "status": "UNRESOLVED", "candidate_id": null, "reason": "..."}} nếu thiếu ngữ cảnh để kết luận.
Chỉ chọn candidate_id có trong đúng token_key; tuyệt đối không tạo ID mới, không lấy candidate từ token khác, và không ép chọn nghĩa sai khi dictionary thiếu nghĩa phù hợp.
Phần dịch phải giữ đủ tất cả mệnh đề, phủ định, nguyên nhân-kết quả, thời gian và đối tượng trong câu nguồn; tự rà soát theo từng mệnh đề trước khi trả lời. Nếu câu dịch còn thiếu ý, không được đánh dấu complete=true. oov_learning chỉ dùng cho từ thực sự chưa có candidate phù hợp trong dictionary.

INPUT:
{json.dumps(prompt_items, ensure_ascii=False)}

Trả về JSON đúng cấu trúc:
{{
  "sentences": [
    {{
      "sentence_number": 1,
      "translation_vi": "...",
      "translation_review": {{"complete": true, "missing_content": []}},
      "token_selections": [{{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c1"}}],
      "oov_learning": [{{"term": "...", "pos": "NOUN", "suggested_meaning": "...", "confidence_score": 0.95}}]
    }}
  ]
}}
Chỉ trả JSON. Không thêm markdown hay giải thích.
"""
        res = self._call_llm(prompt, max_attempts=max_attempts, request_purpose="chunk_translation")
        if not res or not isinstance(res.get("sentences"), list):
            return {}

        expected = {int(item["sentence_number"]) for item in items}
        input_by_number = {int(item["sentence_number"]): item for item in items}
        parsed: Dict[int, Dict[str, Any]] = {}
        for item in res["sentences"]:
            if not isinstance(item, dict):
                continue
            try:
                number = int(item.get("sentence_number"))
            except (TypeError, ValueError):
                continue
            translation = str(item.get("translation_vi", "")).strip()
            if number not in expected or number in parsed or not translation:
                continue

            if self._has_explicit_translation_gap(item):
                review = item.get("translation_review", {})
                missing = review.get("missing_content", []) if isinstance(review, dict) else []
                missing_count = len(missing) if isinstance(missing, (list, tuple, str)) else int(bool(missing))
                logger.warning(
                    "[Translation Completeness Reject] purpose=chunk_translation sentence=%s "
                    "reason=explicitly_incomplete missing_content_count=%s",
                    number, missing_count,
                )
                continue

            normalized_selections = []
            for selection in item.get("token_selections", []) or []:
                if isinstance(selection, dict):
                    normalized = dict(selection)
                    normalized["sentence_number"] = number
                    normalized_selections.append(normalized)
            item["token_selections"] = normalized_selections
            candidate_groups = input_by_number.get(number, {}).get("token_candidates", {})
            multi_candidate_keys = {}
            if isinstance(candidate_groups, dict):
                for key, values in candidate_groups.items():
                    valid_ids = {
                        str(candidate.get("candidate_id", "")).strip()
                        for candidate in values
                        if isinstance(candidate, dict) and str(candidate.get("candidate_id", "")).strip()
                    } if isinstance(values, list) else set()
                    if len(valid_ids) > 1:
                        multi_candidate_keys[str(key)] = valid_ids
            selected_by_key = {
                str(selection.get("token_key", "")).strip(): str(selection.get("candidate_id") or "").strip()
                for selection in normalized_selections
                if isinstance(selection, dict)
            }
            status_by_key = {
                str(selection.get("token_key", "")).strip(): str(selection.get("status") or "").strip().upper()
                for selection in normalized_selections
                if isinstance(selection, dict)
            }
            missing_keys = sorted(
                key for key, candidate_ids in multi_candidate_keys.items()
                if selected_by_key.get(key) not in candidate_ids
                and status_by_key.get(key) not in {
                    CandidateResolutionState.NO_SUITABLE_CANDIDATE,
                    CandidateResolutionState.AMBIGUOUS,
                    CandidateResolutionState.UNRESOLVED,
                }
            )
            if missing_keys:
                logger.warning(
                    "[Token Selection Coverage] sentence=%s multi_candidate_groups=%s "
                    "missing_token_keys=%s",
                    number, len(multi_candidate_keys), missing_keys,
                )
            parsed[number] = item
        return parsed

    @staticmethod
    def _find_translation_collapse_groups(
        items: List[Dict[str, Any]],
        parsed: Dict[int, Dict[str, Any]],
    ) -> List[List[int]]:
        """Finds exact repeated translations across at least three distinct source sentences."""
        item_by_number = {
            int(item["sentence_number"]): item
            for item in items
        }
        groups: Dict[str, List[int]] = {}
        source_texts: Dict[int, str] = {}

        for number, item in item_by_number.items():
            source_texts[number] = re.sub(r"\s+", " ", str(item.get("text", ""))).strip()
            result = parsed.get(number)
            if not result:
                continue
            translation = re.sub(
                r"\s+", " ", str(result.get("translation_vi", "")).strip()
            ).casefold()
            if translation:
                groups.setdefault(translation, []).append(number)

        collapsed: List[List[int]] = []
        for numbers in groups.values():
            distinct_sources = {source_texts[number] for number in numbers}
            if len(numbers) >= 3 and len(distinct_sources) >= 3:
                collapsed.append(sorted(numbers))
        return collapsed

    @staticmethod
    def _normalize_translation(text: str) -> str:
        """Normalizes whitespace and case for repeat-detection comparisons."""
        return re.sub(r"\s+", " ", str(text or "").strip()).casefold()

    @staticmethod
    def _has_explicit_translation_gap(result: Dict[str, Any]) -> bool:
        """Returns true only when the model explicitly reports omitted content."""
        review = result.get("translation_review") if isinstance(result, dict) else None
        if not isinstance(review, dict):
            return False
        missing = review.get("missing_content")
        has_missing_content = bool(missing.strip()) if isinstance(missing, str) else bool(missing)
        return review.get("complete") is False or has_missing_content

    def _new_adaptive_budget(self) -> Dict[str, Any]:
        return {
            "batch_calls": 0,
            "max_batch_calls": max(1, int(os.environ.get("LLM_ADAPTIVE_MAX_BATCH_CALLS", "16"))),
            "max_split_depth": max(0, int(os.environ.get("LLM_ADAPTIVE_MAX_SPLIT_DEPTH", "4"))),
            "missing_retries": 0,
            "collapse_retries": 0,
            "adaptive_splits": 0,
            "max_split_depth_reached": 0,
            "budget_exhausted": False,
        }

    def _translate_chunk_adaptive(
        self,
        items: List[Dict[str, Any]],
        depth: int = 0,
        budget: Optional[Dict[str, Any]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Recovers failed chunk translations by retrying missing items, then bounded splitting."""
        if not items:
            return {}

        if budget is None:
            budget = self._new_adaptive_budget()
        budget["max_split_depth_reached"] = max(budget["max_split_depth_reached"], depth)

        def run_batch(batch_items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
            if budget["batch_calls"] >= budget["max_batch_calls"]:
                budget["budget_exhausted"] = True
                logger.warning(
                    f"[Chunk Recovery Budget] Reached max_batch_calls={budget['max_batch_calls']}; "
                    "stopping further recovery calls for this chunk."
                )
                return {}
            budget["batch_calls"] += 1
            return self._translate_chunk_batch(batch_items, max_attempts=2)

        parsed = run_batch(items)
        collapse_rejected = set()

        # Semantic guard: non-empty output is not enough when unrelated source
        # sentences all receive the same translation. Retry suspect outputs one by
        # one; unresolved items stay out of parsed while still allowing non-collapse
        # missing sentences in the same batch to recover.
        collapse_groups = self._find_translation_collapse_groups(items, parsed)
        if collapse_groups:
            suspect_numbers = sorted({
                number for group in collapse_groups for number in group
            })
            logger.warning(
                f"[Chunk Quality Validation] Suspected repeated-translation collapse "
                f"for sentences={suspect_numbers}; retrying individually."
            )
            item_by_number = {
                int(item["sentence_number"]): item
                for item in items
            }
            for number in suspect_numbers:
                previous = parsed.get(number, {})
                previous_translation = self._normalize_translation(
                    previous.get("translation_vi", "")
                )
                if budget["batch_calls"] >= budget["max_batch_calls"]:
                    budget["budget_exhausted"] = True
                    parsed.pop(number, None)
                    collapse_rejected.add(number)
                    continue
                budget["collapse_retries"] += 1
                recovered = run_batch([item_by_number[number]]).get(number)
                recovered_translation = self._normalize_translation(
                    recovered.get("translation_vi", "") if recovered else ""
                )
                if recovered_translation and recovered_translation != previous_translation:
                    parsed[number] = recovered
                    logger.info(
                        f"[Chunk Quality Validation] Sentence #{number} recovered "
                        "with an isolated translation."
                    )
                else:
                    parsed.pop(number, None)
                    collapse_rejected.add(number)
                    logger.warning(
                        f"[Chunk Quality Validation] Sentence #{number} still collapsed "
                        "or empty after isolated retry; leave for sentence-level fallback."
                    )

        expected = {int(item["sentence_number"]) for item in items}
        missing = sorted((expected - set(parsed)) - collapse_rejected)

        if not missing:
            return parsed

        logger.warning(
            f"[Chunk Validation] Batch returned {len(parsed)}/{len(items)}; "
            f"missing={missing}"
        )

        # Retry only the missing subset once, instead of retrying the original large batch.
        missing_items = [
            item for item in items
            if int(item["sentence_number"]) in missing
        ]
        if missing_items and len(missing_items) < len(items):
            if budget["batch_calls"] >= budget["max_batch_calls"]:
                budget["budget_exhausted"] = True
                return parsed
            logger.info(
                f"[Chunk Recovery] Retrying only {len(missing_items)} missing sentences "
                f"from batch size {len(items)}."
            )
            budget["missing_retries"] += 1
            recovered = run_batch(missing_items)
            parsed.update(recovered)
            missing = sorted((expected - set(parsed)) - collapse_rejected)
            if not missing:
                return parsed

        # If remaining missing items persist, split ONLY the remaining unsettled items
        # within explicit split-depth and call-budget bounds so prior successes are kept.
        remaining_items = [
            item for item in items
            if int(item["sentence_number"]) in missing
        ]
        if len(remaining_items) > 1:
            if depth >= budget["max_split_depth"]:
                logger.warning(
                    f"[Chunk Recovery] Reached max_split_depth={budget['max_split_depth']}; "
                    f"leaving {missing} for sentence-level fallback."
                )
            elif budget["batch_calls"] >= budget["max_batch_calls"]:
                budget["budget_exhausted"] = True
            else:
                midpoint = len(remaining_items) // 2
                left_items = remaining_items[:midpoint]
                right_items = remaining_items[midpoint:]
                budget["adaptive_splits"] += 1
                logger.warning(
                    f"[Chunk Adaptive Split] depth={depth} splitting "
                    f"{len(remaining_items)} sentences into {len(left_items)} + {len(right_items)}."
                )
                left_results = self._translate_chunk_adaptive(left_items, depth + 1, budget=budget)
                right_results = self._translate_chunk_adaptive(right_items, depth + 1, budget=budget)
                parsed.update(left_results)
                parsed.update(right_results)

        final_missing = sorted(expected - set(parsed))
        if final_missing:
            logger.warning(
                f"[Chunk Recovery] Still missing after adaptive split: {final_missing}"
            )
        return parsed

    def _split_chunk_items_by_budget(
        self,
        items: List[Dict[str, Any]],
    ) -> List[List[Dict[str, Any]]]:
        """Splits incoming chunks before inference by prompt payload and output size."""
        max_sentences = max(1, int(os.environ.get("LLM_CHUNK_MAX_SENTENCES", "4")))
        max_payload_chars = max(
            1, int(os.environ.get("LLM_CHUNK_PROMPT_PAYLOAD_MAX_CHARS", "7000"))
        )
        groups: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []

        for item in items:
            candidate_group = current + [item]
            compact_payload_chars = len(json.dumps(
                self._compact_chunk_prompt_items(candidate_group),
                ensure_ascii=False,
            ))
            exceeds_sentence_limit = len(candidate_group) > max_sentences
            exceeds_payload_limit = compact_payload_chars > max_payload_chars
            if current and (exceeds_sentence_limit or exceeds_payload_limit):
                groups.append(current)
                current = [item]
            else:
                current = candidate_group

        if current:
            groups.append(current)
        return groups

    def translate_chunk(
        self,
        sentences: List[Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """Translates a bounded chunk with adaptive recovery and splitting."""
        if not sentences:
            self.last_chunk_metrics = {"expected_sentences": 0, "completed_sentences": 0, "batch_calls": 0}
            return {}

        items = [
            {
                "sentence_number": int(item["sentence_number"]),
                "text": item["text"],
                # Preserve server-generated candidates for contextual sense selection.
                # The resolver remains the source of truth for final meanings.
                "token_candidates": item.get("token_candidates", {}),
            }
            for item in sentences
        ]
        groups = self._split_chunk_items_by_budget(items)
        if len(groups) > 1:
            logger.info(
                f"[Chunk Planner] Split batch of {len(items)} sentences into "
                f"{[len(group) for group in groups]} before inference "
                f"(max_sentences={os.environ.get('LLM_CHUNK_MAX_SENTENCES', '4')}, "
                f"max_payload_chars={os.environ.get('LLM_CHUNK_PROMPT_PAYLOAD_MAX_CHARS', '7000')})."
            )

        agg = {
            "planner_groups": len(groups),
            "expected_sentences": len(items),
            "completed_sentences": 0,
            "batch_calls": 0,
            "missing_retries": 0,
            "collapse_retries": 0,
            "adaptive_splits": 0,
            "max_split_depth_reached": 0,
            "budget_exhausted": False,
        }
        combined: Dict[int, Dict[str, Any]] = {}
        for group in groups:
            budget = self._new_adaptive_budget()
            combined.update(self._translate_chunk_adaptive(group, depth=0, budget=budget))
            agg["batch_calls"] += budget["batch_calls"]
            agg["missing_retries"] += budget["missing_retries"]
            agg["collapse_retries"] += budget["collapse_retries"]
            agg["adaptive_splits"] += budget["adaptive_splits"]
            agg["max_split_depth_reached"] = max(
                agg["max_split_depth_reached"], budget["max_split_depth_reached"]
            )
            agg["budget_exhausted"] = agg["budget_exhausted"] or budget["budget_exhausted"]

        agg["completed_sentences"] = len(combined)
        self.last_chunk_metrics = agg
        return combined

    def build_sentence_context(
        self,
        sentences: List[str],
        target_index: int,
        before: int = 3,
        after: int = 2,
    ) -> str:
        """Builds bounded local context around one target sentence."""
        start = max(0, target_index - before)
        end = min(len(sentences), target_index + after + 1)
        lines = []
        for idx in range(start, end):
            label = "TARGET" if idx == target_index else "CONTEXT"
            lines.append(f"[{label} {idx + 1}] {sentences[idx]}")
        return "\n".join(lines)

    def translate_sentence_with_context(
        self,
        sentence_text: str,
        tokens: List[TokenModel] = None,
        matched_knowledge: List[DictionaryEntry] = None,
        oov_tokens: List[TokenModel] = None,
        token_candidates: Dict[str, List[Dict[str, str]]] = None,
        context_text: str = "",
        expanded_context_text: str = "",
    ) -> Tuple[str, Dict[str, str], List[OovCandidate]]:
        """Stage 2: Translates one sentence using bounded local context."""
        self.last_sentence_translation_failed = False
        tokens = tokens or []
        matched_knowledge = matched_knowledge or []
        oov_tokens = oov_tokens or []
        token_candidates = token_candidates or {}
        known_summary = [f"- {k.term} ({k.reading}): {k.meaning}" for k in matched_knowledge]
        content_tokens = [t.surface for t in tokens if t.pos not in ("PUNCTUATION", "PARTICLE", "AUX_VERB")]
        oov_terms_list = list({tok.surface: tok for tok in oov_tokens}.values())
        compact_token_candidates = self._compact_chunk_prompt_items([{
            "sentence_number": 1,
            "text": sentence_text,
            "token_candidates": token_candidates,
        }])[0]["token_candidates"]

        prompt = f"""Ngữ cảnh tham khảo (không cần dịch lại):
{context_text or "[Không có ngữ cảnh bổ sung]"}

Câu cần dịch: "{sentence_text}"
Từ điển: {known_summary}
Từ chính: {content_tokens}
Từ OOV: {[t.surface for t in oov_terms_list]}
Dictionary token candidates (chỉ chứa nghĩa tiếng Việt đã có trong dictionary): {json.dumps(compact_token_candidates, ensure_ascii=False)}

Yêu cầu dịch CHỈ câu cần dịch sang tiếng Việt và trả về JSON:
- "translation_vi": bản dịch tiếng Việt đầy đủ và tự nhiên của câu, giữ đủ từng mệnh đề và phủ định từ câu nguồn.
- "translation_review": {{"complete": true, "missing_content": []}}; tự đối chiếu từng mệnh đề nguồn. Nếu còn bỏ sót nội dung, đặt complete=false và liệt kê ngắn các loại nội dung bị thiếu.
- "token_selections": [{{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c1"}}]; với mỗi token_key có candidates, chọn đúng một candidate_id tồn tại dưới đúng token_key dựa trên meaning_vi có sẵn và ngữ cảnh, hoặc trả về status "NO_SUITABLE_CANDIDATE" / "AMBIGUOUS" / "UNRESOLVED" với "candidate_id": null nếu dictionary thiếu nghĩa phù hợp hoặc mơ hồ. Không tạo nghĩa mới cho token đã có trong dictionary.
- "oov_learning": [{{"term": "từ OOV", "pos": "NOUN", "suggested_meaning": "định nghĩa", "confidence_score": 0.95}}]; chỉ đề xuất cho từ thật sự chưa có candidate phù hợp.
- "context_sufficient": true nếu ngữ cảnh hiện tại đủ để xác định các đại từ/tham chiếu; false nếu cần thêm ngữ cảnh.
- "context_issue": mô tả ngắn điều còn thiếu, nếu có.
"""

        logger.info(f"[Sentence Fallback] Target: {sentence_text}")
        logger.info(f"[Sentence Fallback] Initial context: 3 before + target + 2 after")
        logger.info(f"[Sentence Fallback] Initial context text:\n{context_text or '[NO CONTEXT]'}")
        res = self._call_llm(prompt, request_purpose="sentence_fallback")
        if res and (res.get("context_sufficient") is False or self._has_explicit_translation_gap(res)) and expanded_context_text:
            reason = "translation_incomplete" if self._has_explicit_translation_gap(res) else "context_insufficient"
            logger.info(f"[Sentence Fallback] Retrying with expanded context; reason={reason}")
            logger.info(f"[Sentence Fallback] Expanding context: 10 before + target + 3 after")
            logger.info(f"[Sentence Fallback] Expanded context text:\n{expanded_context_text}")
            prompt = prompt.replace(context_text or "[Không có ngữ cảnh bổ sung]", expanded_context_text)
            prompt = prompt.replace("Ngữ cảnh hiện tại chưa đủ.", "Đây là lần thử mở rộng ngữ cảnh; ưu tiên ngữ cảnh gần target.")
            res = self._call_llm(prompt, request_purpose="sentence_fallback_expanded")
        if res and "translation_vi" in res and not self._has_explicit_translation_gap(res):
            vi_trans = str(res.get("translation_vi", "")).strip()
            if vi_trans and vi_trans.lower() not in ("bản dịch tiếng việt tự nhiên", "bản dịch tiếng việt"):
                raw_selections = res.get("token_selections", [])
                report = self.resolve_token_selections_detailed(
                    raw_selections, token_candidates, tokens
                )
                if report.recoverable_token_keys:
                    report = self.repair_token_selections(
                        sentence_text=sentence_text,
                        tokens=tokens,
                        token_candidates=token_candidates,
                        report=report,
                    )
                self.last_resolution_report = report
                cands = self._parse_oov_candidates(res.get("oov_learning", []), oov_terms_list, sentence_text)
                logger.info(f"[Sentence Fallback] SUCCESS target='{sentence_text}' | translation='{vi_trans}'")
                return vi_trans, report.legacy_meanings, cands

        if res and self._has_explicit_translation_gap(res):
            review = res.get("translation_review", {})
            missing = review.get("missing_content", []) if isinstance(review, dict) else []
            missing_count = len(missing) if isinstance(missing, (list, tuple, str)) else int(bool(missing))
            logger.warning(
                "[Translation Completeness Reject] purpose=sentence_fallback "
                "reason=explicitly_incomplete missing_content_count=%s",
                missing_count,
            )
        self.last_sentence_translation_failed = True
        self.last_resolution_report = None
        logger.warning(f"[Sentence Fallback] FINAL FAILURE target='{sentence_text}' | returning empty translation")
        return "", {}, []

    def resolve_token_selections_detailed(
        self,
        selections: Any,
        token_candidates: Dict[str, List[Dict[str, str]]],
        tokens: List[TokenModel],
        sentence_number: Optional[int] = None,
    ) -> SentenceResolutionReport:
        """Resolves LLM selections and returns an explicit SentenceResolutionReport."""
        report = self._candidate_resolver.resolve(
            selections=selections,
            token_candidates=token_candidates,
            tokens=tokens,
            sentence_number=sentence_number,
        )
        self.last_resolution_report = report
        return report

    def repair_token_selections(
        self,
        sentence_text: str,
        tokens: List[TokenModel],
        token_candidates: Dict[str, List[Dict[str, Any]]],
        report: SentenceResolutionReport,
        sentence_number: Optional[int] = None,
    ) -> SentenceResolutionReport:
        """Runs bounded targeted candidate repair for invalid/missing selections only."""
        max_repairs = max(0, int(os.environ.get("LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS", "1")))
        if max_repairs <= 0 or not report.recoverable_token_keys:
            return report

        started = time.perf_counter()
        remaining = list(report.recoverable_token_keys)
        report.recovery_reason = f"recoverable_keys:{','.join(remaining)}"
        resolved_keys: List[str] = []

        for _ in range(max_repairs):
            targeted_candidates = {
                key: token_candidates[key]
                for key in remaining
                if key in token_candidates
            }
            if not targeted_candidates:
                break

            report.recovery_attempted = True
            compact_targeted = self._compact_chunk_prompt_items([{
                "sentence_number": sentence_number or 1,
                "text": sentence_text,
                "token_candidates": targeted_candidates,
            }])[0]["token_candidates"]
            prompt = (
                "Sửa lựa chọn candidate bị thiếu hoặc không hợp lệ cho câu tiếng Nhật sau.\n"
                f"Câu nguồn: {sentence_text}\n"
                f"Chỉ xét các token_candidates sau: {json.dumps(compact_targeted, ensure_ascii=False)}\n"
                "Trả về JSON: "
                '{"token_selections": [{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c1"}]}. '
                'Nếu không có nghĩa phù hợp, dùng "status": "NO_SUITABLE_CANDIDATE", "candidate_id": null. '
                'Nếu mơ hồ, dùng "status": "AMBIGUOUS", "candidate_id": null.'
            )
            res = self._call_llm(prompt, max_attempts=1, request_purpose="candidate_repair")
            raw_repair = res.get("token_selections", []) if isinstance(res, dict) else []
            subreport = self._candidate_resolver.resolve(
                selections=raw_repair,
                token_candidates=targeted_candidates,
                tokens=tokens,
                sentence_number=sentence_number,
            )

            next_remaining: List[str] = []
            for key in remaining:
                existing_rec = report.records_by_key.get(key)
                if existing_rec is not None:
                    existing_rec.recovery_attempted = True
                cand_rec = subreport.records_by_key.get(key)
                if cand_rec and cand_rec.state in (
                    CandidateResolutionState.VALID,
                    CandidateResolutionState.NO_SUITABLE_CANDIDATE,
                    CandidateResolutionState.AMBIGUOUS,
                ):
                    cand_rec.recovery_attempted = True
                    cand_rec.recovery_succeeded = True
                    report.records[cand_rec.token_id] = cand_rec
                    report.records_by_key[key] = cand_rec
                    resolved_keys.append(key)
                else:
                    next_remaining.append(key)
            remaining = next_remaining
            if not remaining:
                break

        report.recoverable_token_keys = remaining
        report.recovery_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        report.recovery_succeeded = bool(resolved_keys)
        CandidateResolver.refresh_summary(report, tokens)
        self.last_resolution_report = report
        logger.info(
            f"[Candidate Repair] sentence={sentence_number} reason={report.recovery_reason} "
            f"repaired={resolved_keys} remaining={remaining} latency_ms={report.recovery_latency_ms}"
        )
        return report

    def resolve_token_selections(
        self,
        selections: Any,
        token_candidates: Dict[str, List[Dict[str, str]]],
        tokens: List[TokenModel],
        sentence_number: Optional[int] = None,
    ) -> Dict[str, str]:
        """Resolves LLM selections against occurrence-level, server-owned candidates."""
        return self.resolve_token_selections_detailed(
            selections=selections,
            token_candidates=token_candidates,
            tokens=tokens,
            sentence_number=sentence_number,
        ).legacy_meanings

    def _parse_oov_candidates(self, items: List[Dict], oov_tokens: List[TokenModel], text: str) -> List[OovCandidate]:
        """Parses learned OOV candidates from LLM output."""
        cands = []
        item_map = {i.get("term", ""): i for i in items if isinstance(i, dict)}
        for tok in oov_tokens:
            item = item_map.get(tok.surface, {})
            meaning = item.get("suggested_meaning") or f"thuật ngữ: {tok.surface}"
            pos = item.get("pos") or tok.pos or "NOUN"
            reading = item.get("reading") or tok.reading or tok.surface
            score = float(item.get("confidence_score") or item.get("score") or 0.85)
            cands.append(OovCandidate(
                token_id=tok.token_id, term=tok.surface, tentative_reading=reading,
                suggested_meaning=meaning, suggested_pos=pos, context_snippet=text,
                confidence_score=score, status="PENDING_CURATOR_REVIEW"
            ))
        return cands