# F05 Adaptive Translation Reliability Benchmark (v1)

## Provenance & Configuration
- **Code revision**: `9148f349a9657eff67140e483ea910d10c63ff4f`
- **Dataset version**: `1.0.0`
- **Dataset size**: `{"dev": 3, "held_out": 3}`
- **Annotation status**: `{"source": "ai_provisional_reliability_only", "human_reviewed": false}`
- **Model / Component ID**: `LlmEnrichmentService fault-injection harness (live Ollama BLOCKED)`
- **Runtime config**: `{"mode": "fault-injection", "LLM_CHUNK_MAX_SENTENCES": 4, "LLM_CHUNK_PROMPT_PAYLOAD_MAX_CHARS": 7000, "LLM_ADAPTIVE_MAX_SPLIT_DEPTH": 4, "LLM_ADAPTIVE_MAX_BATCH_CALLS": 16}`
- **Environment**: `Windows-10-10.0.26300-SP0` | Python `3.11.9`

## Metric Definitions
- `sentence_completion_rate`: Fraction of expected sentence IDs returning non-empty translation_vi with valid identity.
- `duplicate_sentence_rate`: Duplicate sentence ID emissions normalized by expected sentence count.
- `total_llm_calls`: Exact _call_llm invocations across the transcript.
- `fault_injection_note`: Fault injection verifies software recovery mechanics and MUST NOT be interpreted as live translation quality.

## Results
```json
{
  "deterministic_fault_injection": {
    "B_fixed_chunking": {
      "execution_mode": "FAULT_INJECTION",
      "avg_sentence_completion_rate": 0.4333,
      "total_llm_calls_across_10_scenarios": 30,
      "scenarios": {
        "01_missing_sentences": {
          "description": "Batch drops half the sentences; single-sentence retries succeed.",
          "total_expected": 12,
          "completed_sentences": 3,
          "sentence_completion_rate": 0.25,
          "missing_sentence_rate": 0.75,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.75,
          "total_llm_calls": 3,
          "elapsed_ms": 0.53
        },
        "02_duplicate_sentence_ids": {
          "description": "Batch duplicates sentence 1 and omits sentence 2.",
          "total_expected": 12,
          "completed_sentences": 3,
          "sentence_completion_rate": 0.25,
          "missing_sentence_rate": 0.75,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.75,
          "total_llm_calls": 3,
          "elapsed_ms": 0.35
        },
        "03_invalid_json": {
          "description": "First batch emits malformed JSON; retry or split returns valid JSON.",
          "total_expected": 12,
          "completed_sentences": 0,
          "sentence_completion_rate": 0.0,
          "missing_sentence_rate": 1.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 0.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 1.0,
          "total_llm_calls": 3,
          "elapsed_ms": 0.3
        },
        "04_truncated_output": {
          "description": "Batch truncates tail with blank translation.",
          "total_expected": 12,
          "completed_sentences": 3,
          "sentence_completion_rate": 0.25,
          "missing_sentence_rate": 0.75,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.75,
          "total_llm_calls": 3,
          "elapsed_ms": 0.31
        },
        "05_wrong_ordering": {
          "description": "Batch shuffles sentence numbers in output.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 3,
          "elapsed_ms": 0.36
        },
        "06_timeout_transient": {
          "description": "Initial batch raises Timeout; bounded retry/split recovers.",
          "total_expected": 12,
          "completed_sentences": 0,
          "sentence_completion_rate": 0.0,
          "missing_sentence_rate": 1.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 0.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 1.0,
          "total_llm_calls": 3,
          "elapsed_ms": 0.25
        },
        "07_partial_persistent_failure": {
          "description": "Sentence #4 permanently fails while others succeed.",
          "total_expected": 12,
          "completed_sentences": 11,
          "sentence_completion_rate": 0.9167,
          "missing_sentence_rate": 0.0833,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0833,
          "total_llm_calls": 3,
          "elapsed_ms": 0.34
        },
        "08_repeated_translation_collapse_plus_missing": {
          "description": "Sentences 1-3 collapse and sentence 4 is missing.",
          "total_expected": 12,
          "completed_sentences": 9,
          "sentence_completion_rate": 0.75,
          "missing_sentence_rate": 0.25,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.25,
          "total_llm_calls": 3,
          "elapsed_ms": 0.58
        },
        "09_incomplete_self_review": {
          "description": "Model flags complete=false on sentence 2 in batch, recovers on retry.",
          "total_expected": 12,
          "completed_sentences": 11,
          "sentence_completion_rate": 0.9167,
          "missing_sentence_rate": 0.0833,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0833,
          "total_llm_calls": 3,
          "elapsed_ms": 0.62
        },
        "10_retry_and_budget_exhaustion": {
          "description": "Total LLM outage verifying bounded termination.",
          "total_expected": 12,
          "completed_sentences": 0,
          "sentence_completion_rate": 0.0,
          "missing_sentence_rate": 1.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 0.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 1.0,
          "total_llm_calls": 3,
          "elapsed_ms": 0.31
        }
      }
    },
    "C_fixed_bounded_retry": {
      "execution_mode": "FAULT_INJECTION",
      "avg_sentence_completion_rate": 0.6333,
      "total_llm_calls_across_10_scenarios": 39,
      "scenarios": {
        "01_missing_sentences": {
          "description": "Batch drops half the sentences; single-sentence retries succeed.",
          "total_expected": 12,
          "completed_sentences": 3,
          "sentence_completion_rate": 0.25,
          "missing_sentence_rate": 0.75,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.75,
          "total_llm_calls": 3,
          "elapsed_ms": 0.31
        },
        "02_duplicate_sentence_ids": {
          "description": "Batch duplicates sentence 1 and omits sentence 2.",
          "total_expected": 12,
          "completed_sentences": 3,
          "sentence_completion_rate": 0.25,
          "missing_sentence_rate": 0.75,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.75,
          "total_llm_calls": 3,
          "elapsed_ms": 0.31
        },
        "03_invalid_json": {
          "description": "First batch emits malformed JSON; retry or split returns valid JSON.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.5,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 1.0,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 6,
          "elapsed_ms": 0.36
        },
        "04_truncated_output": {
          "description": "Batch truncates tail with blank translation.",
          "total_expected": 12,
          "completed_sentences": 3,
          "sentence_completion_rate": 0.25,
          "missing_sentence_rate": 0.75,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.75,
          "total_llm_calls": 3,
          "elapsed_ms": 0.29
        },
        "05_wrong_ordering": {
          "description": "Batch shuffles sentence numbers in output.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 3,
          "elapsed_ms": 0.35
        },
        "06_timeout_transient": {
          "description": "Initial batch raises Timeout; bounded retry/split recovers.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.5,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 1.0,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 6,
          "elapsed_ms": 0.39
        },
        "07_partial_persistent_failure": {
          "description": "Sentence #4 permanently fails while others succeed.",
          "total_expected": 12,
          "completed_sentences": 11,
          "sentence_completion_rate": 0.9167,
          "missing_sentence_rate": 0.0833,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0833,
          "total_llm_calls": 3,
          "elapsed_ms": 0.5
        },
        "08_repeated_translation_collapse_plus_missing": {
          "description": "Sentences 1-3 collapse and sentence 4 is missing.",
          "total_expected": 12,
          "completed_sentences": 9,
          "sentence_completion_rate": 0.75,
          "missing_sentence_rate": 0.25,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.25,
          "total_llm_calls": 3,
          "elapsed_ms": 0.46
        },
        "09_incomplete_self_review": {
          "description": "Model flags complete=false on sentence 2 in batch, recovers on retry.",
          "total_expected": 12,
          "completed_sentences": 11,
          "sentence_completion_rate": 0.9167,
          "missing_sentence_rate": 0.0833,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0833,
          "total_llm_calls": 3,
          "elapsed_ms": 0.6
        },
        "10_retry_and_budget_exhaustion": {
          "description": "Total LLM outage verifying bounded termination.",
          "total_expected": 12,
          "completed_sentences": 0,
          "sentence_completion_rate": 0.0,
          "missing_sentence_rate": 1.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 0.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 1.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 1.0,
          "total_llm_calls": 6,
          "elapsed_ms": 0.54
        }
      }
    },
    "D_adaptive_recovery": {
      "execution_mode": "FAULT_INJECTION",
      "avg_sentence_completion_rate": 0.8917,
      "total_llm_calls_across_10_scenarios": 116,
      "scenarios": {
        "01_missing_sentences": {
          "description": "Batch drops half the sentences; single-sentence retries succeed.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.75,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 12,
          "elapsed_ms": 2.02
        },
        "02_duplicate_sentence_ids": {
          "description": "Batch duplicates sentence 1 and omits sentence 2.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.75,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 12,
          "elapsed_ms": 1.91
        },
        "03_invalid_json": {
          "description": "First batch emits malformed JSON; retry or split returns valid JSON.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.5,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 1.0,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 6,
          "elapsed_ms": 0.57
        },
        "04_truncated_output": {
          "description": "Batch truncates tail with blank translation.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.75,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 12,
          "elapsed_ms": 1.29
        },
        "05_wrong_ordering": {
          "description": "Batch shuffles sentence numbers in output.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 3,
          "elapsed_ms": 0.55
        },
        "06_timeout_transient": {
          "description": "Initial batch raises Timeout; bounded retry/split recovers.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.5,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 1.0,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 6,
          "elapsed_ms": 0.58
        },
        "07_partial_persistent_failure": {
          "description": "Sentence #4 permanently fails while others succeed.",
          "total_expected": 12,
          "completed_sentences": 11,
          "sentence_completion_rate": 0.9167,
          "missing_sentence_rate": 0.0833,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.75,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0833,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 0.0833,
          "total_llm_calls": 4,
          "elapsed_ms": 0.89
        },
        "08_repeated_translation_collapse_plus_missing": {
          "description": "Sentences 1-3 collapse and sentence 4 is missing.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 1.0,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 15,
          "elapsed_ms": 1.78
        },
        "09_incomplete_self_review": {
          "description": "Model flags complete=false on sentence 2 in batch, recovers on retry.",
          "total_expected": 12,
          "completed_sentences": 12,
          "sentence_completion_rate": 1.0,
          "missing_sentence_rate": 0.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 1.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 1.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 0.0833,
          "recovery_success_rate": 1.0,
          "unresolved_sentence_rate": 0.0,
          "total_llm_calls": 4,
          "elapsed_ms": 0.9
        },
        "10_retry_and_budget_exhaustion": {
          "description": "Total LLM outage verifying bounded termination.",
          "total_expected": 12,
          "completed_sentences": 0,
          "sentence_completion_rate": 0.0,
          "missing_sentence_rate": 1.0,
          "duplicate_sentence_rate": 0.0,
          "sentence_identity_preservation_rate": 0.0,
          "invalid_identity_count": 0,
          "valid_structured_output_rate": 0.0,
          "candidate_selection_coverage": null,
          "recovery_attempt_rate": 1.0,
          "recovery_success_rate": 0.0,
          "unresolved_sentence_rate": 1.0,
          "total_llm_calls": 42,
          "elapsed_ms": 3.18
        }
      }
    }
  },
  "live_inference": {
    "A_single_request": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host."
    },
    "B_fixed_chunking": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host."
    },
    "C_fixed_bounded_retry": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host."
    },
    "D_adaptive_recovery": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host."
    }
  }
}
```

## Representative Failure Cases
- `{"scenario": "07_partial_persistent_failure", "finding": "Adaptive recovery preserves 11/12 valid sentences and leaves persistent #4 unresolved rather than dropping the chunk."}`
- `{"scenario": "10_retry_and_budget_exhaustion", "finding": "Total LLM outage triggers LLM_ADAPTIVE_MAX_BATCH_CALLS cap cleanly without unbounded recursion."}`

## Known Limitations
- Live A-D translation runs are BLOCKED without a local Ollama runtime.
- Fault-injection demonstrates recovery control-flow reliability, not Vietnamese semantic fluency or chrF/BLEU.
- Semantic translation quality (chrF/SacreBLEU) is unmeasured because no human-verified Vietnamese reference translations exist yet.

## Reproduction Commands
```bash
python evaluation/runners/run_translation_reliability.py --mode fault-injection
python evaluation/runners/run_translation_reliability.py --mode live --ollama-url http://localhost:11434 --model qwen3:4b
```
