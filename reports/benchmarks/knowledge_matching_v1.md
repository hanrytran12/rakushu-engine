# F02.3 Hierarchical Knowledge Matching Benchmark (v1)

## Provenance & Configuration
- **Code revision**: `9148f349a9657eff67140e483ea910d10c63ff4f`
- **Dataset version**: `1.0.0`
- **Dataset size**: `{"dev": 20, "regression": 10, "held_out": 34}`
- **Annotation status**: `{"source": "ai_provisional_with_db_cross_check", "human_reviewed": false}`
- **Model / Component ID**: `HierarchicalKnowledgeMatcher + data/jmdict_1000_staging.db`
- **Runtime config**: `{"db_path": "data/jmdict_1000_staging.db", "exclude_terms": [], "max_span_tokens": 8, "priority_order": ["GRAMMAR", "PHRASE", "COMPOUND_WORD", "WORD"]}`
- **Environment**: `Windows-10-10.0.26300-SP0` | Python `3.11.9`

## Metric Definitions
- `span_typed_prf1`: Exact character-span AND unit_type (GRAMMAR/PHRASE/COMPOUND_WORD/WORD) P/R/F1.
- `knowledge_type_accuracy_aligned`: Layer classification accuracy conditioned on aligned character spans.
- `exact_match_rate`: Fraction of sentences whose predicted knowledge + OOV spans match gold 100%.
- `unmatched_knowledge_rate`: Gold knowledge items missed by the matcher (FN / total gold knowledge items).
- `overlapping_match_error_rate`: Predicted units partially overlapping or mis-layered against multi-token gold spans.
- `oov_detection_prf1`: Character-span P/R/F1 of OOV tokens against gold OOV labels.

## Results
```json
{
  "dev": {
    "hierarchical_matcher": {
      "sentence_count": 20,
      "span_untyped_prf1": {
        "tp": 59,
        "fp": 14,
        "fn": 5,
        "precision": 0.8082,
        "recall": 0.9219,
        "f1": 0.8613
      },
      "span_typed_prf1": {
        "tp": 59,
        "fp": 14,
        "fn": 5,
        "precision": 0.8082,
        "recall": 0.9219,
        "f1": 0.8613
      },
      "knowledge_type_accuracy_aligned": 1.0,
      "exact_match_rate": 0.45,
      "unmatched_knowledge_rate": 0.0781,
      "overlapping_match_error_rate": 0.0548,
      "oov_detection_prf1": {
        "tp": 0,
        "fp": 0,
        "fn": 2,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0
      }
    },
    "dictionary_only_baseline": {
      "sentence_count": 20,
      "span_untyped_prf1": {
        "tp": 56,
        "fp": 22,
        "fn": 8,
        "precision": 0.7179,
        "recall": 0.875,
        "f1": 0.7887
      },
      "span_typed_prf1": {
        "tp": 55,
        "fp": 23,
        "fn": 9,
        "precision": 0.7051,
        "recall": 0.8594,
        "f1": 0.7746
      },
      "knowledge_type_accuracy_aligned": 0.9818,
      "exact_match_rate": 0.2,
      "unmatched_knowledge_rate": 0.1406,
      "overlapping_match_error_rate": 0.1667,
      "oov_detection_prf1": {
        "tp": 0,
        "fp": 0,
        "fn": 2,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0
      }
    }
  },
  "regression": {
    "hierarchical_matcher": {
      "sentence_count": 10,
      "span_untyped_prf1": {
        "tp": 25,
        "fp": 6,
        "fn": 8,
        "precision": 0.8065,
        "recall": 0.7576,
        "f1": 0.7812
      },
      "span_typed_prf1": {
        "tp": 23,
        "fp": 8,
        "fn": 10,
        "precision": 0.7419,
        "recall": 0.697,
        "f1": 0.7188
      },
      "knowledge_type_accuracy_aligned": 0.9565,
      "exact_match_rate": 0.3,
      "unmatched_knowledge_rate": 0.303,
      "overlapping_match_error_rate": 0.1935,
      "oov_detection_prf1": {
        "tp": 1,
        "fp": 5,
        "fn": 0,
        "precision": 0.1667,
        "recall": 1.0,
        "f1": 0.2857
      }
    },
    "dictionary_only_baseline": {
      "sentence_count": 10,
      "span_untyped_prf1": {
        "tp": 26,
        "fp": 5,
        "fn": 7,
        "precision": 0.8387,
        "recall": 0.7879,
        "f1": 0.8125
      },
      "span_typed_prf1": {
        "tp": 25,
        "fp": 6,
        "fn": 8,
        "precision": 0.8065,
        "recall": 0.7576,
        "f1": 0.7812
      },
      "knowledge_type_accuracy_aligned": 0.9583,
      "exact_match_rate": 0.3,
      "unmatched_knowledge_rate": 0.2424,
      "overlapping_match_error_rate": 0.1935,
      "oov_detection_prf1": {
        "tp": 1,
        "fp": 5,
        "fn": 0,
        "precision": 0.1667,
        "recall": 1.0,
        "f1": 0.2857
      }
    }
  },
  "held_out": {
    "hierarchical_matcher": {
      "sentence_count": 34,
      "span_untyped_prf1": {
        "tp": 108,
        "fp": 22,
        "fn": 13,
        "precision": 0.8308,
        "recall": 0.8926,
        "f1": 0.8606
      },
      "span_typed_prf1": {
        "tp": 105,
        "fp": 25,
        "fn": 16,
        "precision": 0.8077,
        "recall": 0.8678,
        "f1": 0.8367
      },
      "knowledge_type_accuracy_aligned": 0.9804,
      "exact_match_rate": 0.2647,
      "unmatched_knowledge_rate": 0.1322,
      "overlapping_match_error_rate": 0.0846,
      "oov_detection_prf1": {
        "tp": 0,
        "fp": 7,
        "fn": 3,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0
      }
    },
    "dictionary_only_baseline": {
      "sentence_count": 34,
      "span_untyped_prf1": {
        "tp": 102,
        "fp": 24,
        "fn": 19,
        "precision": 0.8095,
        "recall": 0.843,
        "f1": 0.8259
      },
      "span_typed_prf1": {
        "tp": 100,
        "fp": 26,
        "fn": 21,
        "precision": 0.7937,
        "recall": 0.8264,
        "f1": 0.8097
      },
      "knowledge_type_accuracy_aligned": 0.9787,
      "exact_match_rate": 0.1176,
      "unmatched_knowledge_rate": 0.1736,
      "overlapping_match_error_rate": 0.1429,
      "oov_detection_prf1": {
        "tp": 0,
        "fp": 9,
        "fn": 3,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0
      }
    }
  }
}
```

## Representative Failure Cases
- `{"split": "regression", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_022", "category": "grammar_pattern", "text": "約束を破るわけにはいきませんでした。", "notes": "Polite negative past inflected grammar challenge", "gold": ["約束[WORD]", "破る[WORD]", "わけにはいきませんでした[GRAMMAR]"], "predicted": ["約束を破る[PHRASE]", "わけにはいきません[PHRASE]", "でした[GRAMMAR]"]}`
- `{"split": "regression", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_023", "category": "multi_token_phrase", "text": "いつもお世話になっております。", "notes": "Conjugated honorific phrase challenge", "gold": ["いつも[WORD]", "世話になっております[PHRASE]"], "predicted": ["いつもお世話[OOV]", "なっ[WORD]", "ております[GRAMMAR]"]}`
- `{"split": "regression", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_025", "category": "oov", "text": "その配信はガチ恋勢が多い。", "notes": "Compound internet slang OOV", "gold": ["配信[WORD]", "ガチ恋勢[OOV]", "多い[WORD]"], "predicted": ["その[WORD]", "配信[WORD]", "ガチ恋勢[OOV]", "多い[WORD]"]}`
- `{"split": "regression", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_027", "category": "proper_noun", "text": "佐藤さんと田中さんは新宿駅で会った。", "notes": "Person + station proper nouns", "gold": ["佐藤[WORD]", "田中[WORD]", "新宿駅[WORD]", "会っ[WORD]"], "predicted": ["佐藤さん[OOV]", "田中さん[OOV]", "新宿駅[OOV]", "会っ[WORD]"]}`
- `{"split": "regression", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_028", "category": "ambiguous_expression", "text": "古い橋の下を川が流れている。", "notes": "Homograph noun context", "gold": ["古い[WORD]", "橋[WORD]", "下[WORD]", "川[WORD]", "流れ[WORD]"], "predicted": ["古い[WORD]", "橋[WORD]", "下[WORD]", "川[WORD]", "流れ[WORD]", "ている[GRAMMAR]"]}`
- `{"split": "regression", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_029", "category": "informal", "text": "マジで？それヤバくない？", "notes": "Question-mark multi-sentence casual slang", "gold": ["マジ[WORD]", "それ[WORD]", "ヤバく[WORD]"], "predicted": ["マジ[OOV]", "それ[WORD]", "ない[WORD]"]}`
- `{"split": "regression", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_030", "category": "omitted_subject", "text": "まだ決めていません。もう少し考えます。", "notes": "Multi-sentence omitted subject", "gold": ["まだ[WORD]", "決め[WORD]", "もう少し[WORD]", "考え[WORD]"], "predicted": ["まだ[WORD]", "決め[WORD]", "もう少し[PHRASE]", "考え[WORD]"]}`
- `{"split": "held_out", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_032", "category": "simple", "text": "子供たちが公園で遊んでいる。", "notes": "Plural suffix + te-iru", "gold": ["子供[WORD]", "公園[WORD]", "遊ん[WORD]"], "predicted": ["子供たち[COMPOUND_WORD]", "公園[WORD]", "遊ん[WORD]"]}`
- `{"split": "held_out", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_033", "category": "conversational", "text": "おはよう。よく眠れた？", "notes": "Morning greeting + casual question", "gold": ["おはよう[WORD]", "よく[WORD]", "眠れ[WORD]"], "predicted": ["おはよう[WORD]", "よく[WORD]", "眠れ[OOV]"]}`
- `{"split": "held_out", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_034", "category": "conversational", "text": "すみません、駅はどこですか。", "notes": "Greeting comma + location question", "gold": ["すみません[WORD]", "駅[WORD]", "どこ[WORD]"], "predicted": ["すみません[PHRASE]", "駅[WORD]", "どこ[WORD]", "ですか[PHRASE]"]}`
- `{"split": "held_out", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_036", "category": "polite", "text": "部長はもうお帰りになりました。", "notes": "Honorific o-...-ni naru", "gold": ["部長[WORD]", "もう[WORD]", "お[WORD]", "帰り[WORD]", "なり[WORD]"], "predicted": ["部長[WORD]", "もう[WORD]", "お帰り[WORD]", "なり[WORD]"]}`
- `{"split": "held_out", "earliest_stage": "KNOWLEDGE_MATCHING", "sample_id": "rakushu_nlp_037", "category": "verb_conjugation", "text": "食べさせられたくなかった。", "notes": "Causative-passive-desiderative-negative-past verb chain", "gold": ["食べ[WORD]"], "predicted": ["食べ[WORD]", "なかっ[WORD]"]}`

## Known Limitations
- Gold spans are AI-authored provisional annotations pending human linguistic verification.
- HierarchicalKnowledgeMatcher concatenates surface tokens only (no lemma-normalized inflection matching for grammar/phrases/compounds).
- Tokenization adjacent-NOUN merging can alter single-token boundaries before matching runs.

## Reproduction Commands
```bash
python scripts/build_benchmark_datasets.py
python evaluation/runners/run_knowledge_benchmark.py
```
