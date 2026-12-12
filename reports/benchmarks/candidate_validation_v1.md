# F04.5 Candidate Validation & Abstention Evaluation (v1)

## Provenance & Configuration
- **Code revision**: `9148f349a9657eff67140e483ea910d10c63ff4f`
- **Dataset version**: `adversarial_simulation_v1 (21 scenarios)`
- **Dataset size**: `{"total_adversarial_scenarios": 21}`
- **Annotation status**: `{"deterministic_simulation": "DETERMINISTIC_SIMULATION (synthetic fault/abstention assertions)", "live_llm_f04_5": "BLOCKED (no local Ollama runtime)"}`
- **Model / Component ID**: `CandidateResolver + LlmEnrichmentService.repair_token_selections (deterministic stub)`
- **Runtime config**: `{"execution_mode": "DETERMINISTIC_SIMULATION", "LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS": 1}`
- **Environment**: `Windows-10-10.0.26300-SP0` | Python `3.11.9`

## Metric Definitions
- `raw_invalid_candidate_rate`: Rate of raw model selections violating ownership, membership, duplicate, or surface rules.
- `accepted_invalid_candidate_rate`: Rate of invalid candidates leaking into final accepted VALID outputs (invariant target = 0.0).
- `false_acceptance_rate`: Fraction of NO_SUITABLE_CANDIDATE cases wrongly forced into VALID.
- `recovery_success_rate`: Fraction of bounded repair attempts yielding a valid or explicit abstention state.

## Results
```json
{
  "pre_f04_baseline_simulated": {
    "total_samples": 21,
    "answerable_samples": 15,
    "gold_present_samples": 15,
    "missing_sense_samples": 4,
    "candidate_coverage": 1.0,
    "strict_answerable_accuracy": 0.5333333333333333,
    "conditional_accuracy_given_gold_present": 0.5333333333333333,
    "end_to_end_wsd_accuracy": 0.38095238095238093,
    "valid_selection_coverage": 0.6666666666666666,
    "raw_invalid_candidate_rate": 0.23809523809523808,
    "accepted_invalid_candidate_rate": 0.0,
    "abstention_rate": 0.0,
    "accuracy_among_accepted": 0.5714285714285714,
    "incorrect_selection_rate": 0.2857142857142857,
    "unresolved_selection_rate": 0.3333333333333333,
    "false_acceptance_rate": 1.0,
    "false_abstention_rate": 0.13333333333333333,
    "missing_sense_detection": {
      "tp": 0,
      "fp": 0,
      "fn": 4,
      "precision": 0.0,
      "recall": 0.0,
      "f1": 0.0
    }
  },
  "post_f04_hardened_simulated": {
    "total_samples": 21,
    "answerable_samples": 15,
    "gold_present_samples": 15,
    "missing_sense_samples": 4,
    "candidate_coverage": 1.0,
    "strict_answerable_accuracy": 0.8,
    "conditional_accuracy_given_gold_present": 0.8,
    "end_to_end_wsd_accuracy": 0.8571428571428571,
    "valid_selection_coverage": 0.5714285714285714,
    "raw_invalid_candidate_rate": 0.2857142857142857,
    "accepted_invalid_candidate_rate": 0.0,
    "abstention_rate": 0.2857142857142857,
    "accuracy_among_accepted": 1.0,
    "incorrect_selection_rate": 0.0,
    "unresolved_selection_rate": 0.14285714285714285,
    "false_acceptance_rate": 0.0,
    "false_abstention_rate": 0.0,
    "missing_sense_detection": {
      "tp": 4,
      "fp": 0,
      "fn": 0,
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0
    },
    "recovery_attempts": 10,
    "recovery_successes": 7,
    "recovery_success_rate": 0.7,
    "additional_repair_llm_calls": 10,
    "avg_validation_plus_repair_overhead_ms": 17.068
  },
  "live_llm_comparison": {
    "status": "BLOCKED",
    "reason": "Local Ollama runtime unavailable on host; live pre/post F04 delta on WSD held_out cannot execute."
  }
}
```

## Representative Failure Cases
- `{"case_id": "fab_exhaust_1", "expected_state": "VALID", "predicted_state": "INVALID_CANDIDATE", "reason": "unknown_candidate"}`
- `{"case_id": "cross_token_2", "expected_state": "VALID", "predicted_state": "INVALID_CANDIDATE", "reason": "unknown_candidate"}`
- `{"case_id": "dup_fail_1", "expected_state": "VALID", "predicted_state": "INVALID_CANDIDATE", "reason": "duplicate_token_key"}`

## Known Limitations
- Deterministic simulation proves validator/repair state-machine correctness, NOT live LLM abstention calibration.
- Live pre-F04 vs post-F04 accuracy/abstention delta requires running Ollama against wsd_benchmark_v1.json.

## Reproduction Commands
```bash
python evaluation/runners/run_candidate_validation.py
python tests/test_candidate_resolution.py
```
