# F03 Contextual WSD Ablation Benchmark (v1)

## Provenance & Configuration
- **Code revision**: `9148f349a9657eff67140e483ea910d10c63ff4f`
- **Dataset version**: `1.0.0`
- **Dataset size**: `{"dev": 20, "regression": 8, "held_out": 36}`
- **Annotation status**: `{"source": "ai_provisional_db_aligned", "human_reviewed": false}`
- **Model / Component ID**: `baseline:dictionary_first_sense (live LLM BLOCKED)`
- **Runtime config**: `{"mode": "offline", "db_path": "data/jmdict_1000_staging.db", "candidate_limit": 5, "lemma_overlap_dev_vs_held_out": {"dev_unique_lemmas": 13, "eval_unique_lemmas": 29, "overlap_count": 0, "overlapping_lemmas": [], "eval_overlap_ratio": 0.0}}`
- **Environment**: `Windows-10-10.0.26300-SP0` | Python `3.11.9`

## Metric Definitions
- `candidate_coverage`: Fraction of answerable samples whose gold candidate_id appears in the top-5 DB candidate set.
- `strict_answerable_accuracy`: Correct Top-1 selection over ALL answerable samples (including missing/unresolved).
- `end_to_end_wsd_accuracy`: Correct selection on VALID + correct abstention on NO_SUITABLE_CANDIDATE + valid/ambiguous on AMBIGUOUS over ALL 64 samples.
- `false_acceptance_rate`: Fraction of NO_SUITABLE_CANDIDATE samples incorrectly accepted with a dictionary sense.

## Results
```json
{
  "candidate_coverage_by_split": {
    "dev": {
      "total": 20,
      "answerable": 16,
      "missing_sense": 3,
      "candidate_coverage": 1.0
    },
    "regression": {
      "total": 8,
      "answerable": 6,
      "missing_sense": 1,
      "candidate_coverage": 1.0
    },
    "held_out": {
      "total": 36,
      "answerable": 32,
      "missing_sense": 4,
      "candidate_coverage": 1.0
    }
  },
  "ablation": {
    "A_dictionary_first_sense": {
      "overall": {
        "total_samples": 64,
        "answerable_samples": 54,
        "gold_present_samples": 56,
        "missing_sense_samples": 8,
        "candidate_coverage": 1.0,
        "strict_answerable_accuracy": 0.5555555555555556,
        "conditional_accuracy_given_gold_present": 0.5555555555555556,
        "end_to_end_wsd_accuracy": 0.5,
        "valid_selection_coverage": 1.0,
        "raw_invalid_candidate_rate": 0.0,
        "accepted_invalid_candidate_rate": 0.0,
        "abstention_rate": 0.0,
        "accuracy_among_accepted": 0.5,
        "incorrect_selection_rate": 0.5,
        "unresolved_selection_rate": 0.0,
        "false_acceptance_rate": 1.0,
        "false_abstention_rate": 0.0,
        "missing_sense_detection": {
          "tp": 0,
          "fp": 0,
          "fn": 8,
          "precision": 0.0,
          "recall": 0.0,
          "f1": 0.0
        }
      },
      "by_split": {
        "dev": {
          "total_samples": 20,
          "answerable_samples": 16,
          "gold_present_samples": 17,
          "missing_sense_samples": 3,
          "candidate_coverage": 1.0,
          "strict_answerable_accuracy": 0.375,
          "conditional_accuracy_given_gold_present": 0.375,
          "end_to_end_wsd_accuracy": 0.35,
          "valid_selection_coverage": 1.0,
          "raw_invalid_candidate_rate": 0.0,
          "accepted_invalid_candidate_rate": 0.0,
          "abstention_rate": 0.0,
          "accuracy_among_accepted": 0.35,
          "incorrect_selection_rate": 0.65,
          "unresolved_selection_rate": 0.0,
          "false_acceptance_rate": 1.0,
          "false_abstention_rate": 0.0,
          "missing_sense_detection": {
            "tp": 0,
            "fp": 0,
            "fn": 3,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
          }
        },
        "regression": {
          "total_samples": 8,
          "answerable_samples": 6,
          "gold_present_samples": 7,
          "missing_sense_samples": 1,
          "candidate_coverage": 1.0,
          "strict_answerable_accuracy": 0.5,
          "conditional_accuracy_given_gold_present": 0.5,
          "end_to_end_wsd_accuracy": 0.5,
          "valid_selection_coverage": 1.0,
          "raw_invalid_candidate_rate": 0.0,
          "accepted_invalid_candidate_rate": 0.0,
          "abstention_rate": 0.0,
          "accuracy_among_accepted": 0.5,
          "incorrect_selection_rate": 0.5,
          "unresolved_selection_rate": 0.0,
          "false_acceptance_rate": 1.0,
          "false_abstention_rate": 0.0,
          "missing_sense_detection": {
            "tp": 0,
            "fp": 0,
            "fn": 1,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
          }
        },
        "held_out": {
          "total_samples": 36,
          "answerable_samples": 32,
          "gold_present_samples": 32,
          "missing_sense_samples": 4,
          "candidate_coverage": 1.0,
          "strict_answerable_accuracy": 0.65625,
          "conditional_accuracy_given_gold_present": 0.65625,
          "end_to_end_wsd_accuracy": 0.5833333333333334,
          "valid_selection_coverage": 1.0,
          "raw_invalid_candidate_rate": 0.0,
          "accepted_invalid_candidate_rate": 0.0,
          "abstention_rate": 0.0,
          "accuracy_among_accepted": 0.5833333333333334,
          "incorrect_selection_rate": 0.4166666666666667,
          "unresolved_selection_rate": 0.0,
          "false_acceptance_rate": 1.0,
          "false_abstention_rate": 0.0,
          "missing_sense_detection": {
            "tp": 0,
            "fp": 0,
            "fn": 4,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
          }
        }
      },
      "sample_failures": [
        {
          "sample_id": "wsd_dev_001",
          "category": "context_determined",
          "sentence": "この時計は値段がとても高い。",
          "target": "高い",
          "expected_state": "VALID",
          "first_sense_meaning": "cao",
          "reference_meaning_vi": "đắt (giá)"
        },
        {
          "sample_id": "wsd_dev_003",
          "category": "context_determined",
          "sentence": "毎朝五時に早く起きます。",
          "target": "早く",
          "expected_state": "VALID",
          "first_sense_meaning": "nhanh",
          "reference_meaning_vi": "sớm"
        },
        {
          "sample_id": "wsd_dev_004",
          "category": "context_determined",
          "sentence": "責任がとても重い仕事だ。",
          "target": "重い",
          "expected_state": "VALID",
          "first_sense_meaning": "nặng",
          "reference_meaning_vi": "quan trọng / nặng nề"
        },
        {
          "sample_id": "wsd_dev_006",
          "category": "context_determined",
          "sentence": "霧が深くて前が見えない。",
          "target": "深く",
          "expected_state": "VALID",
          "first_sense_meaning": "sâu",
          "reference_meaning_vi": "dày (sương mù)"
        },
        {
          "sample_id": "wsd_dev_007",
          "category": "context_determined",
          "sentence": "あの二人は仲がとても深い。",
          "target": "深い",
          "expected_state": "VALID",
          "first_sense_meaning": "sâu",
          "reference_meaning_vi": "thân thiết / gần gũi"
        },
        {
          "sample_id": "wsd_dev_008",
          "category": "context_determined",
          "sentence": "昨夜は眠りが浅かった。",
          "target": "浅かっ",
          "expected_state": "VALID",
          "first_sense_meaning": "nông",
          "reference_meaning_vi": "nông / ngủ không sâu"
        },
        {
          "sample_id": "wsd_dev_009",
          "category": "context_determined",
          "sentence": "腕の傷は浅いので安心した。",
          "target": "浅い",
          "expected_state": "VALID",
          "first_sense_meaning": "nông",
          "reference_meaning_vi": "nông / nhẹ (vết thương)"
        },
        {
          "sample_id": "wsd_dev_010",
          "category": "context_determined",
          "sentence": "ファンから熱い応援が届いた。",
          "target": "熱い",
          "expected_state": "VALID",
          "first_sense_meaning": "nóng (cảm giác)",
          "reference_meaning_vi": "nồng nhiệt / nhiệt tình"
        },
        {
          "sample_id": "wsd_dev_012",
          "category": "reading_homograph",
          "sentence": "この表現は少し古風な風がある。",
          "target": "風",
          "expected_state": "VALID",
          "first_sense_meaning": "gió",
          "reference_meaning_vi": "phong cách / dáng vẻ"
        },
        {
          "sample_id": "wsd_dev_016",
          "category": "repeated_surface",
          "sentence": "夜になるとこの通りは静かで安い雰囲気になる。",
          "target": "安い",
          "expected_state": "VALID",
          "first_sense_meaning": "rẻ",
          "reference_meaning_vi": "yên tĩnh"
        },
        {
          "sample_id": "wsd_dev_017",
          "category": "missing_sense",
          "sentence": "大事な会議の前に友達へ電話を掛ける。",
          "target": "掛ける",
          "expected_state": "NO_SUITABLE_CANDIDATE",
          "first_sense_meaning": "treo",
          "reference_meaning_vi": "gọi (điện thoại)"
        },
        {
          "sample_id": "wsd_dev_018",
          "category": "missing_sense",
          "sentence": "先生の話が面白くてついメモを取る。",
          "target": "取る",
          "expected_state": "NO_SUITABLE_CANDIDATE",
          "first_sense_meaning": "lấy",
          "reference_meaning_vi": "ghi chép"
        }
      ]
    },
    "B_llm_only": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host; live LLM configurations B-E are blocked."
    },
    "C_llm_candidates_only": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host; live LLM configurations B-E are blocked."
    },
    "D_llm_candidates_linguistic_context": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host; live LLM configurations B-E are blocked."
    },
    "E_full_hardened_pipeline": {
      "status": "BLOCKED",
      "reason": "Local Ollama runtime is not installed/running on host; live LLM configurations B-E are blocked."
    }
  }
}
```

## Representative Failure Cases
- `{"sample_id": "wsd_dev_001", "category": "context_determined", "sentence": "この時計は値段がとても高い。", "target": "高い", "expected_state": "VALID", "first_sense_meaning": "cao", "reference_meaning_vi": "đắt (giá)"}`
- `{"sample_id": "wsd_dev_003", "category": "context_determined", "sentence": "毎朝五時に早く起きます。", "target": "早く", "expected_state": "VALID", "first_sense_meaning": "nhanh", "reference_meaning_vi": "sớm"}`
- `{"sample_id": "wsd_dev_004", "category": "context_determined", "sentence": "責任がとても重い仕事だ。", "target": "重い", "expected_state": "VALID", "first_sense_meaning": "nặng", "reference_meaning_vi": "quan trọng / nặng nề"}`
- `{"sample_id": "wsd_dev_006", "category": "context_determined", "sentence": "霧が深くて前が見えない。", "target": "深く", "expected_state": "VALID", "first_sense_meaning": "sâu", "reference_meaning_vi": "dày (sương mù)"}`
- `{"sample_id": "wsd_dev_007", "category": "context_determined", "sentence": "あの二人は仲がとても深い。", "target": "深い", "expected_state": "VALID", "first_sense_meaning": "sâu", "reference_meaning_vi": "thân thiết / gần gũi"}`
- `{"sample_id": "wsd_dev_008", "category": "context_determined", "sentence": "昨夜は眠りが浅かった。", "target": "浅かっ", "expected_state": "VALID", "first_sense_meaning": "nông", "reference_meaning_vi": "nông / ngủ không sâu"}`
- `{"sample_id": "wsd_dev_009", "category": "context_determined", "sentence": "腕の傷は浅いので安心した。", "target": "浅い", "expected_state": "VALID", "first_sense_meaning": "nông", "reference_meaning_vi": "nông / nhẹ (vết thương)"}`
- `{"sample_id": "wsd_dev_010", "category": "context_determined", "sentence": "ファンから熱い応援が届いた。", "target": "熱い", "expected_state": "VALID", "first_sense_meaning": "nóng (cảm giác)", "reference_meaning_vi": "nồng nhiệt / nhiệt tình"}`
- `{"sample_id": "wsd_dev_012", "category": "reading_homograph", "sentence": "この表現は少し古風な風がある。", "target": "風", "expected_state": "VALID", "first_sense_meaning": "gió", "reference_meaning_vi": "phong cách / dáng vẻ"}`
- `{"sample_id": "wsd_dev_016", "category": "repeated_surface", "sentence": "夜になるとこの通りは静かで安い雰囲気になる。", "target": "安い", "expected_state": "VALID", "first_sense_meaning": "rẻ", "reference_meaning_vi": "yên tĩnh"}`
- `{"sample_id": "wsd_dev_017", "category": "missing_sense", "sentence": "大事な会議の前に友達へ電話を掛ける。", "target": "掛ける", "expected_state": "NO_SUITABLE_CANDIDATE", "first_sense_meaning": "treo", "reference_meaning_vi": "gọi (điện thoại)"}`
- `{"sample_id": "wsd_dev_018", "category": "missing_sense", "sentence": "先生の話が面白くてついメモを取る。", "target": "取る", "expected_state": "NO_SUITABLE_CANDIDATE", "first_sense_meaning": "lấy", "reference_meaning_vi": "ghi chép"}`

## Known Limitations
- Live LLM configurations B, C, D, and E are BLOCKED because Ollama is not installed on this machine.
- WSD gold labels and reference Vietnamese meanings are AI-provisional pending human review.
- Dictionary candidate generation uses limit=5 ordered by staging_entries rowid, causing occasional missing-sense gaps.

## Reproduction Commands
```bash
python evaluation/runners/run_wsd_benchmark.py --mode offline
python evaluation/runners/run_wsd_benchmark.py --mode live --ollama-url http://localhost:11434 --model qwen3:4b
```
