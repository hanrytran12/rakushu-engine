# F02 Japanese NLP Evaluation Report (v1)

## Provenance & Configuration
- **Code revision**: `9148f349a9657eff67140e483ea910d10c63ff4f`
- **Dataset version**: `{'nlp_ud_gsd_v1': '1.0.0', 'nlp_knowledge_rakushu_v1': '1.0.0'}`
- **Dataset size**: `{"ud_gsd_dev": 20, "ud_gsd_held_out": 40, "rakushu_sentence_splits": {"dev": 20, "regression": 10, "held_out": 34}}`
- **Annotation status**: `{"nlp_ud_gsd_v1": {"source": "external_ud_treebank", "human_reviewed": true, "license": "CC BY-SA 4.0 (Universal Dependencies / Google Universal Dependency Treebanks v2.0)"}, "nlp_knowledge_rakushu_v1": {"source": "ai_provisional", "human_reviewed": false}}`
- **Model / Component ID**: `spacy:ja_ginza-5.2.0 + Janome-0.5.0`
- **Runtime config**: `{"ud_eval_modes": ["ginza_raw", "rakushu_ginza_merged", "janome_raw", "rakushu_janome_merged"], "alignment": "character_offset_exact_span", "janome_dependency_parsing": "NOT_SUPPORTED_EXCLUDED"}`
- **Environment**: `Windows-10-10.0.26300-SP0` | Python `3.11.9`

## Metric Definitions
- `token_boundary_f1`: Exact (start_char, end_char) token span F1 against UD Japanese GSD.
- `pos_accuracy_aligned`: Normalized Rakushu coarse POS accuracy conditioned on aligned character spans.
- `pos_accuracy_end_to_end`: Tokens matching BOTH character span and coarse POS divided by total reference tokens.
- `reading_accuracy_aligned_exact`: Exact katakana match vs UD UnidicInfo[4] pronunciation on aligned tokens.
- `reading_accuracy_aligned_folded`: Katakana match after folding long vowel marks (e.g. ー -> ウ) to separate spelling convention from reading errors.
- `uas_las`: Unlabeled/Labeled Attachment Score computed for GiNZA only via character-offset head alignment; null for Janome.
- `sentence_boundary_f1`: Character-span F1 of NlpService.split_sentences on nlp_knowledge_rakushu_v1.

## Results
```json
{
  "ud_gsd_tokenization_and_pos": {
    "dev": {
      "ginza_raw": {
        "sentence_count": 20,
        "pred_tokens": 423,
        "ref_tokens": 440,
        "aligned_tokens": 403,
        "token_boundary_precision": 0.9527,
        "token_boundary_recall": 0.9159,
        "token_boundary_f1": 0.934,
        "pos_accuracy_aligned": 0.995,
        "pos_accuracy_end_to_end": 0.9114,
        "lemma_accuracy_aligned": 0.8834,
        "lemma_accuracy_end_to_end": 0.8091,
        "reading_accuracy_aligned_exact": 0.7618,
        "reading_accuracy_aligned_folded": 0.8006,
        "uas": 0.8205,
        "las": 0.8068
      },
      "rakushu_ginza_merged": {
        "sentence_count": 20,
        "pred_tokens": 384,
        "ref_tokens": 440,
        "aligned_tokens": 350,
        "token_boundary_precision": 0.9115,
        "token_boundary_recall": 0.7955,
        "token_boundary_f1": 0.8495,
        "pos_accuracy_aligned": 0.9514,
        "pos_accuracy_end_to_end": 0.7568,
        "lemma_accuracy_aligned": 0.88,
        "lemma_accuracy_end_to_end": 0.7,
        "reading_accuracy_aligned_exact": 0.7792,
        "reading_accuracy_aligned_folded": 0.8084,
        "uas": null,
        "las": null
      },
      "janome_raw": {
        "sentence_count": 20,
        "pred_tokens": 428,
        "ref_tokens": 440,
        "aligned_tokens": 394,
        "token_boundary_precision": 0.9206,
        "token_boundary_recall": 0.8955,
        "token_boundary_f1": 0.9078,
        "pos_accuracy_aligned": 0.8731,
        "pos_accuracy_end_to_end": 0.7818,
        "lemma_accuracy_aligned": 0.8959,
        "lemma_accuracy_end_to_end": 0.8023,
        "reading_accuracy_aligned_exact": 0.728,
        "reading_accuracy_aligned_folded": 0.7649,
        "uas": null,
        "las": null
      },
      "rakushu_janome_merged": {
        "sentence_count": 20,
        "pred_tokens": 364,
        "ref_tokens": 440,
        "aligned_tokens": 303,
        "token_boundary_precision": 0.8324,
        "token_boundary_recall": 0.6886,
        "token_boundary_f1": 0.7537,
        "pos_accuracy_aligned": 0.8812,
        "pos_accuracy_end_to_end": 0.6068,
        "lemma_accuracy_aligned": 0.8779,
        "lemma_accuracy_end_to_end": 0.6045,
        "reading_accuracy_aligned_exact": 0.7757,
        "reading_accuracy_aligned_folded": 0.8023,
        "uas": null,
        "las": null
      }
    },
    "held_out": {
      "ginza_raw": {
        "sentence_count": 40,
        "pred_tokens": 790,
        "ref_tokens": 812,
        "aligned_tokens": 771,
        "token_boundary_precision": 0.9759,
        "token_boundary_recall": 0.9495,
        "token_boundary_f1": 0.9625,
        "pos_accuracy_aligned": 0.9857,
        "pos_accuracy_end_to_end": 0.936,
        "lemma_accuracy_aligned": 0.8288,
        "lemma_accuracy_end_to_end": 0.7869,
        "reading_accuracy_aligned_exact": 0.8011,
        "reading_accuracy_aligned_folded": 0.8412,
        "uas": 0.8571,
        "las": 0.8411
      },
      "rakushu_ginza_merged": {
        "sentence_count": 40,
        "pred_tokens": 744,
        "ref_tokens": 812,
        "aligned_tokens": 695,
        "token_boundary_precision": 0.9341,
        "token_boundary_recall": 0.8559,
        "token_boundary_f1": 0.8933,
        "pos_accuracy_aligned": 0.9468,
        "pos_accuracy_end_to_end": 0.8103,
        "lemma_accuracy_aligned": 0.8259,
        "lemma_accuracy_end_to_end": 0.7069,
        "reading_accuracy_aligned_exact": 0.8138,
        "reading_accuracy_aligned_folded": 0.8491,
        "uas": null,
        "las": null
      },
      "janome_raw": {
        "sentence_count": 40,
        "pred_tokens": 789,
        "ref_tokens": 812,
        "aligned_tokens": 738,
        "token_boundary_precision": 0.9354,
        "token_boundary_recall": 0.9089,
        "token_boundary_f1": 0.9219,
        "pos_accuracy_aligned": 0.8049,
        "pos_accuracy_end_to_end": 0.7315,
        "lemma_accuracy_aligned": 0.8347,
        "lemma_accuracy_end_to_end": 0.7586,
        "reading_accuracy_aligned_exact": 0.7654,
        "reading_accuracy_aligned_folded": 0.8,
        "uas": null,
        "las": null
      },
      "rakushu_janome_merged": {
        "sentence_count": 40,
        "pred_tokens": 693,
        "ref_tokens": 812,
        "aligned_tokens": 616,
        "token_boundary_precision": 0.8889,
        "token_boundary_recall": 0.7586,
        "token_boundary_f1": 0.8186,
        "pos_accuracy_aligned": 0.8295,
        "pos_accuracy_end_to_end": 0.6293,
        "lemma_accuracy_aligned": 0.8133,
        "lemma_accuracy_end_to_end": 0.617,
        "reading_accuracy_aligned_exact": 0.819,
        "reading_accuracy_aligned_folded": 0.8519,
        "uas": null,
        "las": null
      }
    }
  },
  "rakushu_sentence_segmentation": {
    "dev": {
      "sample_count": 20,
      "tp": 22,
      "fp": 0,
      "fn": 0,
      "sentence_boundary_precision": 1.0,
      "sentence_boundary_recall": 1.0,
      "sentence_boundary_f1": 1.0
    },
    "regression": {
      "sample_count": 10,
      "tp": 12,
      "fp": 0,
      "fn": 0,
      "sentence_boundary_precision": 1.0,
      "sentence_boundary_recall": 1.0,
      "sentence_boundary_f1": 1.0
    },
    "held_out": {
      "sample_count": 34,
      "tp": 36,
      "fp": 2,
      "fn": 1,
      "sentence_boundary_precision": 0.9474,
      "sentence_boundary_recall": 0.973,
      "sentence_boundary_f1": 0.96
    }
  }
}
```

## Representative Failure Cases
- `{"sample_id": "rakushu_nlp_034", "stage": "SEGMENTATION", "text": "すみません、駅はどこですか。", "expected_sentences": ["すみません、駅はどこですか。"], "predicted_sentences": ["すみません。", "駅はどこですか。"]}`
- `{"sample_id": "ud_gsd_held_out_02", "stage": "TOKENIZATION", "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries", "text": "民族派のみなさんにとって陛下はいちばん大切な方ですから,その霊言について“あり得ない”という前提でお話をされる。", "raw_boundary_f1": 0.9589, "rakushu_merged_boundary_f1": 0.8732}`
- `{"sample_id": "ud_gsd_held_out_04", "stage": "TOKENIZATION", "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries", "text": "“カンボジア三百万人大量虐殺をほめたたえ,カンパ集める”", "raw_boundary_f1": 0.88, "rakushu_merged_boundary_f1": 0.6957}`
- `{"sample_id": "ud_gsd_held_out_04", "stage": "POS_LEMMA", "text": "“カンボジア三百万人大量虐殺をほめたたえ,カンパ集める”", "pos_mismatches": [{"surface": "カンパ", "ref_pos": "NOUN", "pred_pos": "VERB", "upos": "NOUN"}]}`
- `{"sample_id": "ud_gsd_held_out_05", "stage": "POS_LEMMA", "text": "しかし,心配には及ばないようです。", "pos_mismatches": [{"surface": "心配", "ref_pos": "NOUN", "pred_pos": "ADJECTIVE", "upos": "NOUN"}, {"surface": "に", "ref_pos": "PARTICLE", "pred_pos": "AUX_VERB", "upos": "PARTICLE"}]}`
- `{"sample_id": "ud_gsd_held_out_06", "stage": "TOKENIZATION", "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries", "text": "“心筋梗塞になったが神様に命を救っていただいた”", "raw_boundary_f1": 1.0, "rakushu_merged_boundary_f1": 0.8125}`
- `{"sample_id": "ud_gsd_held_out_06", "stage": "POS_LEMMA", "text": "“心筋梗塞になったが神様に命を救っていただいた”", "pos_mismatches": [{"surface": "に", "ref_pos": "PARTICLE", "pred_pos": "AUX_VERB", "upos": "PARTICLE"}]}`
- `{"sample_id": "ud_gsd_held_out_10", "stage": "TOKENIZATION", "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries", "text": "このページに掲載されている記事・写真・図表などの無断転載を禁じます。", "raw_boundary_f1": 1.0, "rakushu_merged_boundary_f1": 0.9268}`
- `{"sample_id": "ud_gsd_held_out_11", "stage": "TOKENIZATION", "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries", "text": "3年ぶりにボランチでプレーしたので自己評価は出来ない。", "raw_boundary_f1": 0.9091, "rakushu_merged_boundary_f1": 0.8125}`
- `{"sample_id": "ud_gsd_held_out_12", "stage": "TOKENIZATION", "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries", "text": "車を所有する人の割合は前回平成13年度調査の71・2%から11・9ポイント減少した。", "raw_boundary_f1": 1.0, "rakushu_merged_boundary_f1": 0.8846}`
- `{"sample_id": "ud_gsd_held_out_12", "stage": "POS_LEMMA", "text": "車を所有する人の割合は前回平成13年度調査の71・2%から11・9ポイント減少した。", "pos_mismatches": [{"surface": "前回", "ref_pos": "ADVERB", "pred_pos": "NOUN", "upos": "ADVERB"}]}`
- `{"sample_id": "ud_gsd_held_out_13", "stage": "TOKENIZATION", "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries", "text": "先が気になるストーリー展開や、3人の演技に引き込まれてしまうこと間違いナシだ!", "raw_boundary_f1": 1.0, "rakushu_merged_boundary_f1": 0.8372}`
- `{"sample_id": "ud_gsd_held_out_14", "stage": "POS_LEMMA", "text": "自由で不思議でキュートな女の子、AKB48チームBのメンバーメンバー小林香菜。", "pos_mismatches": [{"surface": "48", "ref_pos": "NOUN", "pred_pos": "OTHER", "upos": "NOUN"}]}`
- `{"sample_id": "ud_gsd_held_out_18", "stage": "POS_LEMMA", "text": "最近かなり混んで来ましたが先生は相変わらずマイペースでしっかり診療してくれるので予約が遅くなっても不満はありません。", "pos_mismatches": [{"surface": "で", "ref_pos": "PARTICLE", "pred_pos": "AUX_VERB", "upos": "PARTICLE"}]}`
- `{"sample_id": "ud_gsd_held_out_24", "stage": "POS_LEMMA", "text": "自分でも趣味で料理をするもので一層感心することが多いのです。", "pos_mismatches": [{"surface": "で", "ref_pos": "PARTICLE", "pred_pos": "AUX_VERB", "upos": "PARTICLE"}]}`

## Known Limitations
- ja_ginza uses UD GSD / Sudachi short-unit tokenization while NlpService deliberately merges adjacent NOUN tokens.
- Janome IPA-based dic segmentation differs systematically from UD GSD SUW on verb/aux boundaries and compound nouns.
- Janome does not provide dependency trees, so UAS/LAS is reported strictly for GiNZA.
- UD UnidicInfo[4] records phonological pronunciation rather than orthographic kana reading.

## Reproduction Commands
```bash
python scripts/prepare_ud_gsd_subset.py
python evaluation/runners/run_nlp_benchmark.py
```
