"""F03 Contextual Word Sense Disambiguation Benchmark Runner."""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.metrics.classification import strict_and_conditional_wsd_metrics
from evaluation.metrics.reliability import latency_summary
from evaluation.reporting import (
    collect_environment_info,
    get_git_revision,
    write_benchmark_report,
)
from src.models import CandidateResolutionState, TokenModel
from src.services.candidate_resolver import CandidateResolver
from src.services.llm_service import LlmEnrichmentService

DATASET_PATH = os.path.join(ROOT_DIR, "evaluation", "datasets", "wsd_benchmark_v1.json")
OUT_JSON = os.path.join(ROOT_DIR, "reports", "benchmarks", "wsd_ablation_v1.json")
OUT_MD = os.path.join(ROOT_DIR, "reports", "benchmarks", "wsd_ablation_v1.md")


def _sample_to_token(sample: Dict[str, Any]) -> TokenModel:
    c0 = sample["candidates"][0]
    return TokenModel(
        token_id=c0["token_id"],
        surface=sample["target_surface"],
        lemma=sample["target_lemma"],
        reading=sample.get("target_reading", ""),
        pos=sample.get("target_pos", "NOUN"),
        start_position=sample["char_start"],
        end_position=sample["char_end"],
    )


def evaluate_config_a_first_sense(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Config A: Deterministic Dictionary First Sense baseline."""
    records = []
    failures = []
    for s in samples:
        cands = s["candidates"]
        first_cid = cands[0]["candidate_id"] if cands else None
        valid_ids = [c["candidate_id"] for c in cands]
        rec = {
            "sample_id": s["sample_id"],
            "expected_state": s["expected_state"],
            "gold_candidate_ids": s["accepted_candidate_ids"],
            "valid_candidate_ids": valid_ids,
            "raw_selected_candidate_id": first_cid,
            "predicted_state": CandidateResolutionState.VALID if first_cid else CandidateResolutionState.UNRESOLVED,
            "predicted_candidate_id": first_cid,
        }
        records.append(rec)
        is_ok = (
            s["expected_state"] == "VALID"
            and first_cid in s["accepted_candidate_ids"]
        )
        if not is_ok and len(failures) < 12:
            failures.append({
                "sample_id": s["sample_id"],
                "category": s["category"],
                "sentence": s["sentence"],
                "target": s["target_surface"],
                "expected_state": s["expected_state"],
                "first_sense_meaning": cands[0]["meaning"] if cands else None,
                "reference_meaning_vi": s["reference_meaning_vi"],
            })
    return {
        "status": "EXECUTED",
        "metrics": strict_and_conditional_wsd_metrics(records),
        "sample_failures": failures,
    }


def _build_live_prompt(sample: Dict[str, Any], config_id: str) -> str:
    key = sample["token_key"]
    if config_id == "B_llm_only":
        return (
            f'Câu tiếng Nhật: "{sample["sentence"]}"\n'
            f'Hãy cho biết nghĩa tiếng Việt phù hợp ngữ cảnh của từ "{sample["target_surface"]}".\n'
            'Trả về JSON: {"meaning_vi": "..."}'
        )

    if config_id == "C_llm_candidates_only":
        slim = [{"candidate_id": c["candidate_id"], "meaning_vi": c["meaning"]} for c in sample["candidates"]]
        return (
            f'Câu: "{sample["sentence"]}"\n'
            f'Từ mục tiêu ({key}): "{sample["target_surface"]}"\n'
            f'Candidates: {json.dumps(slim, ensure_ascii=False)}\n'
            'Chọn candidate phù hợp nhất. Trả về JSON: {"token_key": "' + key + '", "candidate_id": "..."}'
        )

    if config_id == "D_llm_candidates_linguistic_context":
        rich = [
            {
                "candidate_id": c["candidate_id"],
                "term": c["term"],
                "reading": c["reading"],
                "pos": c["pos"],
                "meaning_vi": c["meaning"],
            }
            for c in sample["candidates"]
        ]
        return (
            f'Ngữ cảnh trước: "{sample.get("context_before", "")}"\n'
            f'Câu mục tiêu: "{sample["sentence"]}"\n'
            f'Ngữ cảnh sau: "{sample.get("context_after", "")}"\n'
            f'Token ({key}): surface="{sample["target_surface"]}", lemma="{sample["target_lemma"]}", '
            f'reading="{sample.get("target_reading", "")}", pos="{sample.get("target_pos", "")}"\n'
            f'Candidates: {json.dumps(rich, ensure_ascii=False)}\n'
            'Chọn candidate phù hợp nhất. Trả về JSON: {"token_key": "' + key + '", "candidate_id": "..."}'
        )

    # Config E: Full F04 abstention prompt
    rich = [
        {
            "candidate_id": c["candidate_id"],
            "term": c["term"],
            "reading": c["reading"],
            "pos": c["pos"],
            "meaning_vi": c["meaning"],
        }
        for c in sample["candidates"]
    ]
    return (
        f'Ngữ cảnh trước: "{sample.get("context_before", "")}"\n'
        f'Câu mục tiêu: "{sample["sentence"]}"\n'
        f'Ngữ cảnh sau: "{sample.get("context_after", "")}"\n'
        f'Token ({key}): surface="{sample["target_surface"]}", lemma="{sample["target_lemma"]}", '
        f'reading="{sample.get("target_reading", "")}", pos="{sample.get("target_pos", "")}"\n'
        f'Candidates: {json.dumps(rich, ensure_ascii=False)}\n'
        'Trả về JSON: {"token_selections": [{"token_key": "' + key + '", '
        '"status": "SELECTED|NO_SUITABLE_CANDIDATE|AMBIGUOUS|UNRESOLVED", "candidate_id": "... hoặc null", "reason": "..."}]}'
    )


def run_live_ablation(samples: Sequence[Dict[str, Any]], ollama_url: str, model: str) -> Dict[str, Any]:
    """Executes Configs B, C, D, E against a real Ollama endpoint."""
    os.environ["LOCAL_LLM_URL"] = ollama_url
    os.environ["LOCAL_LLM_MODEL"] = model
    llm = LlmEnrichmentService()
    resolver = CandidateResolver()

    out: Dict[str, Any] = {}
    rubric_rows: List[Dict[str, Any]] = []

    for config_id in ("B_llm_only", "C_llm_candidates_only", "D_llm_candidates_linguistic_context", "E_full_hardened_pipeline"):
        records: List[Dict[str, Any]] = []
        latencies: List[float] = []
        for s in samples:
            t0 = time.perf_counter()
            res = llm._call_llm(_build_live_prompt(s, config_id), max_attempts=1, request_purpose=f"wsd_{config_id}")
            latencies.append((time.perf_counter() - t0) * 1000)

            if config_id == "B_llm_only":
                rubric_rows.append({
                    "sample_id": s["sample_id"],
                    "sentence": s["sentence"],
                    "target_surface": s["target_surface"],
                    "reference_meaning_vi": s["reference_meaning_vi"],
                    "llm_free_form_meaning_vi": res.get("meaning_vi", "") if isinstance(res, dict) else "",
                    "human_judgment": "PENDING_HUMAN_REVIEW",
                })
                continue

            token = _sample_to_token(s)
            tok_cands = {s["token_key"]: s["candidates"]}
            valid_ids = [c["candidate_id"] for c in s["candidates"]]

            if config_id in ("C_llm_candidates_only", "D_llm_candidates_linguistic_context"):
                raw_cid = str(res.get("candidate_id") or "").strip() if isinstance(res, dict) else ""
                report = resolver.resolve([{"token_key": s["token_key"], "candidate_id": raw_cid}], tok_cands, [token])
            else:
                raw_sels = res.get("token_selections", []) if isinstance(res, dict) else []
                raw_cid = str(raw_sels[0].get("candidate_id") or "").strip() if raw_sels and isinstance(raw_sels[0], dict) else None
                report = llm.resolve_token_selections_detailed(raw_sels, tok_cands, [token])
                if report.recoverable_token_keys:
                    report = llm.repair_token_selections(s["sentence"], [token], tok_cands, report)

            rec = report.records[token.token_id]
            records.append({
                "sample_id": s["sample_id"],
                "expected_state": s["expected_state"],
                "gold_candidate_ids": s["accepted_candidate_ids"],
                "valid_candidate_ids": valid_ids,
                "raw_selected_candidate_id": raw_cid,
                "predicted_state": rec.state,
                "predicted_candidate_id": rec.candidate_id,
            })

        if config_id == "B_llm_only":
            out[config_id] = {
                "status": "EXECUTED_AWAITING_HUMAN_GRADING",
                "latency_ms": latency_summary(latencies),
                "rubric_samples": rubric_rows,
            }
        else:
            out[config_id] = {
                "status": "EXECUTED",
                "latency_ms": latency_summary(latencies),
                "metrics": strict_and_conditional_wsd_metrics(records),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="F03 Contextual WSD Benchmark")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--ollama-url", default=os.environ.get("LOCAL_LLM_URL", "http://localhost:11434"))
    parser.add_argument("--model", default=os.environ.get("LOCAL_LLM_MODEL", "qwen3:4b"))
    args = parser.parse_args()

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_samples = [s for sp in ("dev", "regression", "held_out") for s in data["splits"].get(sp, [])]
    coverage_by_split: Dict[str, Any] = {}
    config_a_by_split: Dict[str, Any] = {}
    for sp in ("dev", "regression", "held_out"):
        sp_samples = data["splits"][sp]
        res_a = evaluate_config_a_first_sense(sp_samples)
        config_a_by_split[sp] = res_a["metrics"]
        coverage_by_split[sp] = {
            "total": len(sp_samples),
            "answerable": res_a["metrics"]["answerable_samples"],
            "missing_sense": res_a["metrics"]["missing_sense_samples"],
            "candidate_coverage": res_a["metrics"]["candidate_coverage"],
        }

    overall_a = evaluate_config_a_first_sense(all_samples)
    if args.mode == "live":
        live_results = run_live_ablation(all_samples, args.ollama_url, args.model)
        ablation_results = {"A_dictionary_first_sense": overall_a, **live_results}
    else:
        blocked_reason = "Local Ollama runtime is not installed/running on host; live LLM configurations B-E are blocked."
        ablation_results = {
            "A_dictionary_first_sense": {
                "overall": overall_a["metrics"],
                "by_split": config_a_by_split,
                "sample_failures": overall_a["sample_failures"],
            },
            "B_llm_only": {"status": "BLOCKED", "reason": blocked_reason},
            "C_llm_candidates_only": {"status": "BLOCKED", "reason": blocked_reason},
            "D_llm_candidates_linguistic_context": {"status": "BLOCKED", "reason": blocked_reason},
            "E_full_hardened_pipeline": {"status": "BLOCKED", "reason": blocked_reason},
        }

    report = {
        "code_revision": get_git_revision(),
        "dataset_version": data["version"],
        "dataset_size": {k: len(v) for k, v in data["splits"].items()},
        "annotation_status": {"source": data["annotation_methodology"], "human_reviewed": data["human_reviewed"]},
        "model_id": args.model if args.mode == "live" else "baseline:dictionary_first_sense (live LLM BLOCKED)",
        "runtime_config": {
            "mode": args.mode,
            "db_path": "data/jmdict_1000_staging.db",
            "candidate_limit": 5,
            "lemma_overlap_dev_vs_held_out": data["lemma_overlap_dev_vs_held_out"],
        },
        "environment": collect_environment_info(),
        "metric_definitions": {
            "candidate_coverage": "Fraction of answerable samples whose gold candidate_id appears in the top-5 DB candidate set.",
            "strict_answerable_accuracy": "Correct Top-1 selection over ALL answerable samples (including missing/unresolved).",
            "end_to_end_wsd_accuracy": "Correct selection on VALID + correct abstention on NO_SUITABLE_CANDIDATE + valid/ambiguous on AMBIGUOUS over ALL 64 samples.",
            "false_acceptance_rate": "Fraction of NO_SUITABLE_CANDIDATE samples incorrectly accepted with a dictionary sense.",
        },
        "results": {
            "candidate_coverage_by_split": coverage_by_split,
            "ablation": ablation_results,
        },
        "failure_cases": overall_a["sample_failures"],
        "known_limitations": [
            "Live LLM configurations B, C, D, and E are BLOCKED because Ollama is not installed on this machine.",
            "WSD gold labels and reference Vietnamese meanings are AI-provisional pending human review.",
            "Dictionary candidate generation uses limit=5 ordered by staging_entries rowid, causing occasional missing-sense gaps.",
        ],
        "reproduction_commands": [
            "python evaluation/runners/run_wsd_benchmark.py --mode offline",
            "python evaluation/runners/run_wsd_benchmark.py --mode live --ollama-url http://localhost:11434 --model qwen3:4b",
        ],
    }

    write_benchmark_report(report, OUT_JSON, OUT_MD, "F03 Contextual WSD Ablation Benchmark (v1)")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
