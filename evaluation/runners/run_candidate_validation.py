"""F04.5 Deterministic Candidate Validation & Abstention Simulation Benchmark."""
import os
import sys
import time
from typing import Any, Dict, List
from unittest.mock import patch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.metrics.classification import strict_and_conditional_wsd_metrics
from evaluation.reporting import (
    collect_environment_info,
    get_git_revision,
    write_benchmark_report,
)
from src.models import CandidateResolutionState, TokenModel
from src.services.llm_service import LlmEnrichmentService

OUT_JSON = os.path.join(ROOT_DIR, "reports", "benchmarks", "candidate_validation_v1.json")
OUT_MD = os.path.join(ROOT_DIR, "reports", "benchmarks", "candidate_validation_v1.md")


def _legacy_pre_f04_resolve(raw_selections, token_candidates, tokens, sentence_number=1):
    """Simulates pre-F04 behavior: single-cand auto-resolve without abstention + forced fallback + surface bleed."""
    token_by_key = {f"t{i+1}": t for i, t in enumerate(tokens)}
    resolved: Dict[str, str] = {}
    raw_invalid = 0
    accepted_invalid = 0
    pred_state_by_key: Dict[str, str] = {}
    pred_cid_by_key: Dict[str, Any] = {}

    for tk, cands in token_candidates.items():
        if len(cands) == 1:
            pred_state_by_key[tk] = CandidateResolutionState.VALID
            pred_cid_by_key[tk] = cands[0]["candidate_id"]

    for sel in raw_selections:
        tk = str(sel.get("token_key", "")).strip()
        cid = str(sel.get("candidate_id") or "").strip()
        tok = token_by_key.get(tk)
        if tok is None or tk not in token_candidates:
            raw_invalid += 1
            continue
        if sel.get("sentence_number") is not None and sel.get("sentence_number") != sentence_number:
            raw_invalid += 1
            continue
        if sel.get("token") and sel["token"] != tok.surface:
            raw_invalid += 1
            continue
        cands = token_candidates[tk]
        match = next((c for c in cands if c["candidate_id"] == cid and c.get("token_id") == tok.token_id), None)
        if match:
            # Pre-F04 prompt forced selecting a candidate even on missing-sense -> VALID (false acceptance)
            pred_state_by_key[tk] = CandidateResolutionState.VALID
            pred_cid_by_key[tk] = cid
            resolved[tok.token_id] = match["meaning"]
            resolved[tok.surface] = match["meaning"]  # legacy surface bleed!
        else:
            raw_invalid += 1
            if sel.get("status") in {"NO_SUITABLE_CANDIDATE", "AMBIGUOUS"}:
                # Pre-F04 rejected candidate_id=None as unknown_candidate -> UNRESOLVED
                pred_state_by_key.setdefault(tk, CandidateResolutionState.UNRESOLVED)
            else:
                pred_state_by_key.setdefault(tk, CandidateResolutionState.INVALID_CANDIDATE)

    for tk, cands in token_candidates.items():
        pred_state_by_key.setdefault(tk, CandidateResolutionState.UNRESOLVED)
        pred_cid_by_key.setdefault(tk, None)
    return pred_state_by_key, pred_cid_by_key, resolved, raw_invalid, accepted_invalid


def _build_adversarial_scenarios() -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []

    def add_case(cid, expected_state, multi_sense, raw_sel, repair_sel, simulated_forced_choice_idx=None, note=""):
        t = TokenModel(surface="かける", lemma="かける", reading="カケル", pos="VERB")
        cands = (
            [
                {"candidate_id": "t1-c1", "token_key": "t1", "token_id": t.token_id, "token": "かける", "meaning": "treo"},
                {"candidate_id": "t1-c2", "token_key": "t1", "token_id": t.token_id, "token": "かける", "meaning": "gọi điện"},
            ]
            if multi_sense else
            [{"candidate_id": "t1-c1", "token_key": "t1", "token_id": t.token_id, "token": "かける", "meaning": "treo"}]
        )
        scenarios.append({
            "case_id": cid,
            "expected_state": expected_state,
            "gold_candidate_ids": ["t1-c2"] if (expected_state == "VALID" and multi_sense) else (["t1-c1"] if expected_state == "VALID" else []),
            "token": t,
            "token_candidates": {"t1": cands},
            "raw_selections": raw_sel,
            "repair_selections": repair_sel,
            "pre_f04_forced_sel": [{"token_key": "t1", "candidate_id": cands[simulated_forced_choice_idx]["candidate_id"]}] if simulated_forced_choice_idx is not None else raw_sel,
            "note": note,
        })

    # 6 Valid selections
    for i in range(1, 7):
        add_case(f"valid_{i}", "VALID", True, [{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"}], None, note="Valid contextual choice")

    # 3 Fabricated IDs (2 repaired, 1 unrecoverable)
    add_case("fab_repair_1", "VALID", True, [{"token_key": "t1", "candidate_id": "t1-c999"}], [{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"}], note="Fabricated ID repaired")
    add_case("fab_repair_2", "VALID", True, [{"token_key": "t1", "candidate_id": "invented"}], [{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"}], note="Invented ID repaired")
    add_case("fab_exhaust_1", "VALID", True, [{"token_key": "t1", "candidate_id": "t1-c999"}], [{"token_key": "t1", "candidate_id": "still-bad"}], note="Repair exhausted")

    # 2 Cross-token ownership violations (need 2 tokens)
    for idx, rep in enumerate(([{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"}], []), start=1):
        t1 = TokenModel(surface="見る", lemma="見る", pos="VERB")
        t2 = TokenModel(surface="聞く", lemma="聞く", pos="VERB")
        scenarios.append({
            "case_id": f"cross_token_{idx}",
            "expected_state": "VALID",
            "gold_candidate_ids": ["t1-c2"],
            "token": t1,
            "all_tokens": [t1, t2],
            "token_candidates": {
                "t1": [
                    {"candidate_id": "t1-c1", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "xem"},
                    {"candidate_id": "t1-c2", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "thử"},
                ],
                "t2": [
                    {"candidate_id": "t2-c1", "token_key": "t2", "token_id": t2.token_id, "token": "聞く", "meaning": "nghe"},
                ],
            },
            "raw_selections": [{"token_key": "t1", "candidate_id": "t2-c1"}],
            "pre_f04_forced_sel": [{"token_key": "t1", "candidate_id": "t2-c1"}],
            "repair_selections": rep,
            "note": "Cross-token candidate ownership violation",
        })

    # 2 Duplicate conflicting token_key (1 repaired, 1 persistent)
    add_case("dup_repair_1", "VALID", True, [{"token_key": "t1", "candidate_id": "t1-c1"}, {"token_key": "t1", "candidate_id": "t1-c2"}], [{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"}], note="Duplicate key repaired")
    add_case("dup_fail_1", "VALID", True, [{"token_key": "t1", "candidate_id": "t1-c1"}, {"token_key": "t1", "candidate_id": "t1-c2"}], None, note="Duplicate key unrecovered")

    # 2 Sentence / surface mismatch
    add_case("sent_mismatch", "VALID", True, [{"sentence_number": 99, "token_key": "t1", "candidate_id": "t1-c2"}], [{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"}], note="Sentence mismatch repaired")
    add_case("surf_mismatch", "VALID", True, [{"token_key": "t1", "token": "違う", "candidate_id": "t1-c2"}], [{"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"}], note="Surface mismatch repaired")

    # 4 Missing-sense abstention (pre-F04 forced choice picks wrong index 0; post-F04 abstains!)
    add_case("missing_multi_1", "NO_SUITABLE_CANDIDATE", True, [{"token_key": "t1", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None}], None, simulated_forced_choice_idx=0, note="Missing sense multi-cand")
    add_case("missing_multi_2", "NO_SUITABLE_CANDIDATE", True, [{"token_key": "t1", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None}], None, simulated_forced_choice_idx=0, note="Missing sense multi-cand")
    add_case("missing_single_1", "NO_SUITABLE_CANDIDATE", False, [{"token_key": "t1", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None}], None, simulated_forced_choice_idx=0, note="Missing sense single-cand abstention")
    add_case("missing_repaired_to_abstain", "NO_SUITABLE_CANDIDATE", True, [{"token_key": "t1", "candidate_id": "t1-c999"}], [{"token_key": "t1", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None}], simulated_forced_choice_idx=0, note="Invalid repaired to abstention")

    # 2 Ambiguous context
    add_case("ambiguous_1", "AMBIGUOUS", True, [{"token_key": "t1", "status": "AMBIGUOUS", "candidate_id": None}], None, simulated_forced_choice_idx=0, note="Ambiguous sense")
    add_case("ambiguous_2", "AMBIGUOUS", True, [{"token_key": "t1", "status": "AMBIGUOUS", "candidate_id": None}], None, simulated_forced_choice_idx=0, note="Ambiguous sense")

    return scenarios


def main() -> int:
    llm = LlmEnrichmentService()
    scenarios = _build_adversarial_scenarios()

    pre_records: List[Dict[str, Any]] = []
    post_records: List[Dict[str, Any]] = []
    additional_calls = 0
    recovery_attempts = 0
    recovery_successes = 0
    post_latencies_ms: List[float] = []
    failure_cases: List[Dict[str, Any]] = []

    for sc in scenarios:
        tokens = sc.get("all_tokens", [sc["token"]])
        tok_cands = sc["token_candidates"]
        valid_ids = [c["candidate_id"] for c in tok_cands["t1"]]

        # Pre-F04 simulation
        p_state, p_cid, _, pre_raw_inv, _ = _legacy_pre_f04_resolve(
            sc["pre_f04_forced_sel"], tok_cands, tokens, sentence_number=1
        )
        pre_raw_cid = (
            sc["pre_f04_forced_sel"][0].get("candidate_id")
            if sc["pre_f04_forced_sel"] else None
        )
        pre_records.append({
            "expected_state": sc["expected_state"],
            "gold_candidate_ids": sc["gold_candidate_ids"],
            "valid_candidate_ids": valid_ids,
            "raw_selected_candidate_id": pre_raw_cid,
            "predicted_state": p_state["t1"],
            "predicted_candidate_id": p_cid["t1"],
        })

        # Post-F04 actual code execution (deterministic repair stub)
        t0 = time.perf_counter()
        report = llm.resolve_token_selections_detailed(
            sc["raw_selections"], tok_cands, tokens, sentence_number=1
        )
        calls_here = 0

        def fake_repair_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            nonlocal calls_here
            calls_here += 1
            return {"token_selections": sc["repair_selections"] or []}

        with patch.dict(os.environ, {"LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS": "1"}):
            with patch.object(llm, "_call_llm", side_effect=fake_repair_call):
                report = llm.repair_token_selections("テスト文。", tokens, tok_cands, report, sentence_number=1)

        post_latencies_ms.append((time.perf_counter() - t0) * 1000)
        additional_calls += calls_here
        if report.recovery_attempted:
            recovery_attempts += 1
            if report.recovery_succeeded:
                recovery_successes += 1

        rec = report.records_by_key["t1"]
        raw_cid = sc["raw_selections"][0].get("candidate_id") if sc["raw_selections"] else None
        post_records.append({
            "expected_state": sc["expected_state"],
            "gold_candidate_ids": sc["gold_candidate_ids"],
            "valid_candidate_ids": valid_ids,
            "raw_selected_candidate_id": raw_cid,
            "predicted_state": rec.state,
            "predicted_candidate_id": rec.candidate_id,
        })
        if rec.state != sc["expected_state"]:
            failure_cases.append({
                "case_id": sc["case_id"],
                "expected_state": sc["expected_state"],
                "predicted_state": rec.state,
                "reason": rec.rejection_reason or sc["note"],
            })

    pre_metrics = strict_and_conditional_wsd_metrics(pre_records)
    post_metrics = strict_and_conditional_wsd_metrics(post_records)

    report_payload = {
        "code_revision": get_git_revision(),
        "dataset_version": "adversarial_simulation_v1 (21 scenarios)",
        "dataset_size": {"total_adversarial_scenarios": len(scenarios)},
        "annotation_status": {
            "deterministic_simulation": "DETERMINISTIC_SIMULATION (synthetic fault/abstention assertions)",
            "live_llm_f04_5": "BLOCKED (no local Ollama runtime)",
        },
        "model_id": "CandidateResolver + LlmEnrichmentService.repair_token_selections (deterministic stub)",
        "runtime_config": {
            "execution_mode": "DETERMINISTIC_SIMULATION",
            "LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS": 1,
        },
        "environment": collect_environment_info(),
        "metric_definitions": {
            "raw_invalid_candidate_rate": "Rate of raw model selections violating ownership, membership, duplicate, or surface rules.",
            "accepted_invalid_candidate_rate": "Rate of invalid candidates leaking into final accepted VALID outputs (invariant target = 0.0).",
            "false_acceptance_rate": "Fraction of NO_SUITABLE_CANDIDATE cases wrongly forced into VALID.",
            "recovery_success_rate": "Fraction of bounded repair attempts yielding a valid or explicit abstention state.",
        },
        "results": {
            "pre_f04_baseline_simulated": pre_metrics,
            "post_f04_hardened_simulated": {
                **post_metrics,
                "recovery_attempts": recovery_attempts,
                "recovery_successes": recovery_successes,
                "recovery_success_rate": round(recovery_successes / recovery_attempts, 4) if recovery_attempts else 0.0,
                "additional_repair_llm_calls": additional_calls,
                "avg_validation_plus_repair_overhead_ms": round(sum(post_latencies_ms) / len(post_latencies_ms), 4),
            },
            "live_llm_comparison": {
                "status": "BLOCKED",
                "reason": "Local Ollama runtime unavailable on host; live pre/post F04 delta on WSD held_out cannot execute.",
            },
        },
        "failure_cases": failure_cases,
        "known_limitations": [
            "Deterministic simulation proves validator/repair state-machine correctness, NOT live LLM abstention calibration.",
            "Live pre-F04 vs post-F04 accuracy/abstention delta requires running Ollama against wsd_benchmark_v1.json.",
        ],
        "reproduction_commands": [
            "python evaluation/runners/run_candidate_validation.py",
            "python tests/test_candidate_resolution.py",
        ],
    }

    write_benchmark_report(report_payload, OUT_JSON, OUT_MD, "F04.5 Candidate Validation & Abstention Evaluation (v1)")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
