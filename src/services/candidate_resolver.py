"""Server-side validation, abstention handling, and occurrence-safe candidate resolution."""
import logging
from typing import Any, Dict, List, Optional, Tuple
from src.models import (
    CandidateResolutionState,
    SentenceResolutionReport,
    TokenModel,
    TokenResolutionRecord,
)
from src.models.candidate_resolution import VALID_MODEL_STATUSES

logger = logging.getLogger("RakushuPipeline")


class CandidateResolver:
    """Validates LLM candidate selections against server-owned occurrence candidates."""

    @staticmethod
    def build_legacy_meanings(
        records_by_key: Dict[str, TokenResolutionRecord],
        tokens: List[TokenModel],
    ) -> Dict[str, str]:
        """Builds occurrence-safe legacy meaning map preventing repeated-surface bleed."""
        legacy: Dict[str, str] = {}
        records_by_id = {rec.token_id: rec for rec in records_by_key.values()}
        tokens_by_surface: Dict[str, List[TokenModel]] = {}

        for tok in tokens:
            tokens_by_surface.setdefault(tok.surface, []).append(tok)
            rec = records_by_id.get(tok.token_id)
            if rec and rec.state == CandidateResolutionState.VALID and rec.resolved_meaning:
                legacy[tok.token_id] = rec.resolved_meaning

        for surface, occs in tokens_by_surface.items():
            # Only expose a surface alias when every occurrence of this surface in the
            # sentence either shares the exact same resolved meaning or has no conflict.
            # If any occurrence is non-VALID (or differs in meaning), omit the surface
            # alias so unresolved/abstained occurrences never inherit another token's sense.
            if any(
                (tok.token_id in records_by_id and records_by_id[tok.token_id].state != CandidateResolutionState.VALID)
                for tok in occs
            ):
                continue
            resolved_values = [
                records_by_id[tok.token_id].resolved_meaning
                for tok in occs
                if tok.token_id in records_by_id
                and records_by_id[tok.token_id].state == CandidateResolutionState.VALID
                and records_by_id[tok.token_id].resolved_meaning
            ]
            if resolved_values and len(resolved_values) == len(
                [tok for tok in occs if tok.token_id in records_by_id]
            ) and len(set(resolved_values)) == 1:
                legacy[surface] = resolved_values[0]
        return legacy

    def _build_candidate_lookup(
        self,
        token_candidates: Dict[str, List[Dict[str, Any]]],
        token_by_key: Dict[str, TokenModel],
    ) -> Dict[Tuple[str, str], str]:
        candidate_map: Dict[Tuple[str, str], str] = {}
        for token_key, candidates in token_candidates.items():
            token = token_by_key.get(token_key)
            for candidate in candidates or []:
                candidate_id = str(candidate.get("candidate_id", "")).strip()
                candidate_token_id = str(candidate.get("token_id", "")).strip()
                meaning = str(candidate.get("meaning", "")).strip()
                if token is not None and candidate_token_id == token.token_id and candidate_id and meaning:
                    candidate_map[(token_key, candidate_id)] = meaning
        return candidate_map

    def _validate_sentence_scope(self, selection: Dict[str, Any], sentence_number: Optional[int]) -> bool:
        selected_sentence = selection.get("sentence_number")
        if sentence_number is not None and selected_sentence is not None:
            try:
                if int(selected_sentence) != int(sentence_number):
                    logger.warning(
                        f"[Token Selection Reject] reason=sentence_number_mismatch "
                        f"selected_sentence={selected_sentence!r} expected={sentence_number!r}"
                    )
                    return False
            except (TypeError, ValueError):
                logger.warning(
                    f"[Token Selection Reject] reason=invalid_sentence_number "
                    f"selected_sentence={selected_sentence!r} expected={sentence_number!r}"
                )
                return False
        return True

    def resolve(
        self,
        selections: Any,
        token_candidates: Dict[str, List[Dict[str, Any]]],
        tokens: List[TokenModel],
        sentence_number: Optional[int] = None,
    ) -> SentenceResolutionReport:
        """Validates raw selections and produces an explicit SentenceResolutionReport."""
        if not isinstance(selections, list):
            selections = []

        token_by_key = {f"t{index + 1}": token for index, token in enumerate(tokens)}
        candidate_map = self._build_candidate_lookup(token_candidates, token_by_key)
        report = SentenceResolutionReport(sentence_number=sentence_number)

        grouped_by_key: Dict[str, List[Dict[str, Any]]] = {}
        for selection in selections:
            if not isinstance(selection, dict):
                report.raw_invalid_count += 1
                report.raw_selection_count += 1
                continue
            report.raw_selection_count += 1
            if not self._validate_sentence_scope(selection, sentence_number):
                report.raw_invalid_count += 1
                continue

            token_key = str(selection.get("token_key", "")).strip()
            candidate_id = str(selection.get("candidate_id") or "").strip()
            token = token_by_key.get(token_key)
            if token is None or token_key not in token_candidates:
                report.raw_invalid_count += 1
                report.unexpected_selection_count += 1
                logger.warning(
                    f"[Token Selection Reject] reason=unknown_token_key token_key={token_key!r} "
                    f"candidate_id={candidate_id!r}"
                )
                continue
            grouped_by_key.setdefault(token_key, []).append(selection)

        for token_key, candidates in token_candidates.items():
            token = token_by_key.get(token_key)
            if token is None:
                continue
            cand_list = candidates or []
            entries = grouped_by_key.get(token_key, [])

            if not entries:
                if len(cand_list) == 1:
                    cand = cand_list[0]
                    cid = str(cand.get("candidate_id", "")).strip()
                    ctid = str(cand.get("token_id", "")).strip()
                    meaning = str(cand.get("meaning", "")).strip()
                    if ctid == token.token_id and cid and meaning:
                        rec = TokenResolutionRecord(
                            token_key=token_key, token_id=token.token_id,
                            surface=token.surface, lemma=token.lemma,
                            state=CandidateResolutionState.VALID, candidate_id=cid,
                            resolved_meaning=meaning, candidate_count=1,
                        )
                        self._store_record(report, rec)
                        continue
                rec = TokenResolutionRecord(
                    token_key=token_key, token_id=token.token_id,
                    surface=token.surface, lemma=token.lemma,
                    state=CandidateResolutionState.UNRESOLVED, candidate_count=len(cand_list),
                )
                self._store_record(report, rec)
                if len(cand_list) > 1:
                    report.recoverable_token_keys.append(token_key)
                continue

            if len(entries) > 1:
                sigs = {
                    (
                        str(e.get("status") or "SELECTED").strip().upper(),
                        str(e.get("candidate_id") or "").strip(),
                    )
                    for e in entries
                }
                report.duplicate_key_count += len(entries) - 1
                if len(sigs) > 1:
                    report.raw_invalid_count += 1
                    logger.warning(
                        f"[Token Selection Reject] reason=duplicate_token_key "
                        f"token_key={token_key!r} token_id={token.token_id!r}"
                    )
                    rec = TokenResolutionRecord(
                        token_key=token_key, token_id=token.token_id,
                        surface=token.surface, lemma=token.lemma,
                        state=CandidateResolutionState.INVALID_CANDIDATE,
                        rejection_reason="duplicate_token_key",
                        candidate_count=len(cand_list),
                    )
                    self._store_record(report, rec)
                    report.recoverable_token_keys.append(token_key)
                    continue
                logger.warning(
                    f"[Token Selection Notice] reason=duplicate_token_key_ignored token_key={token_key!r}"
                )

            rec = self._evaluate_single_entry(entries[0], token_key, token, cand_list, candidate_map)
            if rec.state == CandidateResolutionState.INVALID_CANDIDATE:
                report.raw_invalid_count += 1
                report.recoverable_token_keys.append(token_key)
            self._store_record(report, rec)

        self.refresh_summary(report, tokens)
        return report

    def _evaluate_single_entry(
        self,
        selection: Dict[str, Any],
        token_key: str,
        token: TokenModel,
        cand_list: List[Dict[str, Any]],
        candidate_map: Dict[Tuple[str, str], str],
    ) -> TokenResolutionRecord:
        candidate_id = str(selection.get("candidate_id") or "").strip()
        selected_token = str(selection.get("token", "")).strip()
        if selected_token and selected_token != token.surface:
            logger.warning(
                f"[Token Selection Reject] reason=token_surface_mismatch token_key={token_key!r} "
                f"selected_token={selected_token!r} expected={token.surface!r} "
                f"candidate_id={candidate_id!r}"
            )
            return TokenResolutionRecord(
                token_key=token_key, token_id=token.token_id, surface=token.surface,
                lemma=token.lemma, state=CandidateResolutionState.INVALID_CANDIDATE,
                candidate_id=candidate_id or None, rejection_reason="token_surface_mismatch",
                candidate_count=len(cand_list),
            )

        raw_status = selection.get("status")
        status = str(raw_status).strip().upper() if raw_status is not None and str(raw_status).strip() else "SELECTED"
        reason_text = str(selection.get("reason", "")).strip()

        if status not in VALID_MODEL_STATUSES:
            logger.warning(
                f"[Token Selection Reject] reason=invalid_status token_key={token_key!r} status={status!r}"
            )
            return TokenResolutionRecord(
                token_key=token_key, token_id=token.token_id, surface=token.surface,
                lemma=token.lemma, state=CandidateResolutionState.INVALID_CANDIDATE,
                candidate_id=candidate_id or None, rejection_reason="invalid_status",
                model_reason=reason_text, candidate_count=len(cand_list),
            )

        if status == CandidateResolutionState.NO_SUITABLE_CANDIDATE:
            return TokenResolutionRecord(
                token_key=token_key, token_id=token.token_id, surface=token.surface,
                lemma=token.lemma, state=CandidateResolutionState.NO_SUITABLE_CANDIDATE,
                model_reason=reason_text, candidate_count=len(cand_list),
                missing_sense_candidate=True,
            )

        if status in (CandidateResolutionState.AMBIGUOUS, CandidateResolutionState.UNRESOLVED):
            return TokenResolutionRecord(
                token_key=token_key, token_id=token.token_id, surface=token.surface,
                lemma=token.lemma, state=status,
                model_reason=reason_text, candidate_count=len(cand_list),
            )

        meaning = candidate_map.get((token_key, candidate_id))
        if not meaning:
            known_ids = [str(c.get("candidate_id", "")) for c in cand_list]
            if candidate_id not in known_ids:
                reason = "unknown_candidate"
            else:
                entry = next((c for c in cand_list if str(c.get("candidate_id", "")) == candidate_id), None)
                reason = (
                    "candidate_token_id_mismatch"
                    if entry and str(entry.get("token_id", "")) != token.token_id
                    else "missing_meaning"
                )
            logger.warning(
                f"[Token Selection Reject] reason={reason} token_key={token_key!r} "
                f"candidate_id={candidate_id!r} token_id={token.token_id!r}"
            )
            return TokenResolutionRecord(
                token_key=token_key, token_id=token.token_id, surface=token.surface,
                lemma=token.lemma, state=CandidateResolutionState.INVALID_CANDIDATE,
                candidate_id=candidate_id or None, rejection_reason=reason,
                candidate_count=len(cand_list),
            )

        return TokenResolutionRecord(
            token_key=token_key, token_id=token.token_id, surface=token.surface,
            lemma=token.lemma, state=CandidateResolutionState.VALID,
            candidate_id=candidate_id, resolved_meaning=meaning,
            model_reason=reason_text, candidate_count=len(cand_list),
        )

    @staticmethod
    def _store_record(report: SentenceResolutionReport, rec: TokenResolutionRecord) -> None:
        report.records[rec.token_id] = rec
        report.records_by_key[rec.token_key] = rec

    @classmethod
    def refresh_summary(cls, report: SentenceResolutionReport, tokens: List[TokenModel]) -> None:
        recs = list(report.records_by_key.values())
        report.abstained_count = sum(
            1 for r in recs if r.state == CandidateResolutionState.NO_SUITABLE_CANDIDATE
        )
        report.ambiguous_count = sum(1 for r in recs if r.state == CandidateResolutionState.AMBIGUOUS)
        report.unresolved_count = sum(
            1 for r in recs if r.state in (CandidateResolutionState.UNRESOLVED, CandidateResolutionState.INVALID_CANDIDATE)
        )
        report.missing_sense_records = [r for r in recs if r.missing_sense_candidate]
        report.accepted_invalid_count = 0
        report.legacy_meanings = cls.build_legacy_meanings(report.records_by_key, tokens)
