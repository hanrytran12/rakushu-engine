"""Unit tests for evaluation framework metrics and report validation."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.metrics.alignment import (
    JANOME_TO_RAKUSHU_POS,
    UD_TO_RAKUSHU_POS,
    align_tokens_by_offsets,
    dependency_uas_las,
    evaluate_token_predictions,
    sentence_boundary_f1,
)
from evaluation.metrics.asr_metrics import (
    character_error_rate,
    compute_asr_metrics,
    normalize_japanese_asr_text,
)
from evaluation.metrics.classification import (
    classification_accuracy,
    precision_recall_f1,
    span_prf1,
    strict_and_conditional_wsd_metrics,
)
from evaluation.metrics.failure_taxonomy import FailureStage, categorize_failures
from evaluation.metrics.reliability import (
    compute_throughput,
    latency_summary,
    translation_reliability_metrics,
)
from evaluation.reporting import REQUIRED_REPORT_FIELDS, write_benchmark_report


class TestEvaluationMetrics(unittest.TestCase):
    def test_precision_recall_f1_and_span_prf1(self):
        prf = precision_recall_f1(tp=3, fp=1, fn=2)
        self.assertAlmostEqual(prf["precision"], 0.75)
        self.assertAlmostEqual(prf["recall"], 0.60)
        self.assertAlmostEqual(prf["f1"], 2 * 0.75 * 0.60 / 1.35)

        zero = precision_recall_f1(tp=0, fp=0, fn=0)
        self.assertEqual(zero["f1"], 0.0)

        span_res = span_prf1(
            predicted=[(0, 2, "NOUN"), (4, 6, "VERB")],
            gold=[(0, 2, "NOUN"), (2, 4, "PARTICLE"), (4, 6, "VERB")],
        )
        self.assertEqual(span_res["tp"], 2)
        self.assertEqual(span_res["fp"], 0)
        self.assertEqual(span_res["fn"], 1)
        self.assertAlmostEqual(span_res["recall"], 2 / 3)
        self.assertAlmostEqual(classification_accuracy(["A", "B", "C"], ["A", "X", "C"]), 2 / 3)

    def test_character_offset_alignment_handles_different_segmentation(self):
        # Reference splits compound into 2 tokens; prediction merges them into 1 token,
        # shifting array indices of all following tokens. Offset alignment must still match!
        ref_tokens = [
            {"surface": "若者", "start": 0, "end": 2, "pos": "NOUN", "lemma": "若者", "reading": "ワカモノ"},
            {"surface": "言葉", "start": 2, "end": 4, "pos": "NOUN", "lemma": "言葉", "reading": "コトバ"},
            {"surface": "を", "start": 4, "end": 5, "pos": "PARTICLE", "lemma": "を", "reading": "ヲ"},
            {"surface": "話す", "start": 5, "end": 7, "pos": "VERB", "lemma": "話す", "reading": "ハナス"},
        ]
        pred_tokens = [
            {"surface": "若者言葉", "start": 0, "end": 4, "pos": "NOUN", "lemma": "若者言葉", "reading": "ワカモノコトバ"},
            {"surface": "を", "start": 4, "end": 5, "pos": "PARTICLE", "lemma": "を", "reading": "ヲ"},
            {"surface": "話す", "start": 5, "end": 7, "pos": "VERB", "lemma": "話す", "reading": "ハナス"},
        ]
        aligned = align_tokens_by_offsets(pred_tokens, ref_tokens)
        self.assertEqual(len(aligned["aligned_pairs"]), 2)
        self.assertAlmostEqual(aligned["precision"], 2 / 3)
        self.assertAlmostEqual(aligned["recall"], 2 / 4)

        eval_res = evaluate_token_predictions(pred_tokens, ref_tokens)
        self.assertAlmostEqual(eval_res["pos_accuracy_aligned"], 1.0)
        self.assertAlmostEqual(eval_res["pos_accuracy_end_to_end"], 0.5)
        self.assertAlmostEqual(eval_res["lemma_accuracy_aligned"], 1.0)
        self.assertAlmostEqual(eval_res["reading_accuracy_aligned"], 1.0)
        self.assertIn("PROPN", UD_TO_RAKUSHU_POS)
        self.assertIn("名詞", JANOME_TO_RAKUSHU_POS)

    def test_sentence_boundary_f1_and_dependency_uas_las(self):
        text = "今日は晴れです。明日も晴れです。"
        sb = sentence_boundary_f1(["今日は晴れです。", "明日も晴れです。"], ["今日は晴れです。", "明日も晴れです。"], text)
        self.assertAlmostEqual(sb["f1"], 1.0)

        ref = [
            {"id": 1, "start": 0, "end": 2, "head": 3, "deprel": "obl"},
            {"id": 2, "start": 2, "end": 3, "head": 1, "deprel": "case"},
            {"id": 3, "start": 3, "end": 5, "head": 0, "deprel": "root"},
        ]
        pred = [
            {"id": 1, "start": 0, "end": 2, "head": 3, "deprel": "nsubj"},
            {"id": 2, "start": 2, "end": 3, "head": 1, "deprel": "case"},
            {"id": 3, "start": 3, "end": 5, "head": 0, "deprel": "root"},
        ]
        dep = dependency_uas_las(pred, ref)
        self.assertAlmostEqual(dep["uas"], 1.0)
        self.assertAlmostEqual(dep["las"], 2 / 3)

    def test_strict_wsd_metrics_retain_missing_and_invalid_in_denominator(self):
        records = [
            # 1: Answerable, gold present, predicted correctly
            {
                "expected_state": "VALID",
                "gold_candidate_ids": ["t1-c1"],
                "valid_candidate_ids": ["t1-c1", "t1-c2"],
                "raw_selected_candidate_id": "t1-c1",
                "predicted_state": "VALID",
                "predicted_candidate_id": "t1-c1",
            },
            # 2: Answerable, gold present, wrongly abstained
            {
                "expected_state": "VALID",
                "gold_candidate_ids": ["t1-c1"],
                "valid_candidate_ids": ["t1-c1", "t1-c2"],
                "raw_selected_candidate_id": None,
                "predicted_state": "NO_SUITABLE_CANDIDATE",
                "predicted_candidate_id": None,
            },
            # 3: Answerable, gold absent from candidate set (coverage miss), unresolved
            {
                "expected_state": "VALID",
                "gold_candidate_ids": [],
                "valid_candidate_ids": ["t1-c1"],
                "raw_selected_candidate_id": "t1-c999",
                "predicted_state": "INVALID_CANDIDATE",
                "predicted_candidate_id": None,
            },
            # 4: Missing-sense sample, model correctly abstains
            {
                "expected_state": "NO_SUITABLE_CANDIDATE",
                "gold_candidate_ids": [],
                "valid_candidate_ids": ["t1-c1"],
                "raw_selected_candidate_id": None,
                "predicted_state": "NO_SUITABLE_CANDIDATE",
                "predicted_candidate_id": None,
            },
        ]
        metrics = strict_and_conditional_wsd_metrics(records)
        self.assertEqual(metrics["total_samples"], 4)
        self.assertEqual(metrics["answerable_samples"], 3)
        # Only 1 of 3 answerable samples got correct candidate
        self.assertAlmostEqual(metrics["strict_answerable_accuracy"], 1 / 3)
        # Conditional on gold present (samples 1 and 2): 1 of 2
        self.assertAlmostEqual(metrics["conditional_accuracy_given_gold_present"], 0.5)
        # End-to-end across all 4 (sample 1 correct + sample 4 correct abstention = 2/4)
        self.assertAlmostEqual(metrics["end_to_end_wsd_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["raw_invalid_candidate_rate"], 0.25)
        self.assertEqual(metrics["accepted_invalid_candidate_rate"], 0.0)
        self.assertAlmostEqual(metrics["false_abstention_rate"], 0.5)

    def test_asr_metrics_cer_normalization_and_rtf(self):
        norm = normalize_japanese_asr_text("ＡＢＣ　今日は、晴れ！", strip_punctuation=True)
        self.assertEqual(norm, "ABC今日は晴れ")
        cer_raw = character_error_rate("今日は晴れ。", "今日は雨")
        self.assertGreater(cer_raw["cer"], 0.3)
        asr = compute_asr_metrics("今日は晴れ。", "今日は、晴れ！", audio_duration_sec=4.0, inference_sec=1.0)
        self.assertGreater(asr["raw_cer"], 0.0)
        self.assertEqual(asr["normalized_cer"], 0.0)
        self.assertAlmostEqual(asr["rtf"], 0.25)

    def test_reliability_latency_and_throughput(self):
        lat = latency_summary([10.0, 20.0, 30.0, 40.0, 100.0])
        self.assertEqual(lat["count"], 5)
        self.assertAlmostEqual(lat["p50_ms"], 30.0)
        self.assertGreaterEqual(lat["p95_ms"], 40.0)
        self.assertAlmostEqual(compute_throughput(50, 2_000_000_000), 25.0)
        self.assertIsNone(compute_throughput(50, 0))

        rel = translation_reliability_metrics(
            expected_ids=[1, 2, 3, 4],
            returned_records=[
                {"sentence_number": 1, "translation_vi": "Một", "valid_json": True},
                {"sentence_number": 2, "translation_vi": "Hai", "valid_json": True},
                {"sentence_number": 2, "translation_vi": "Hai trùng", "valid_json": True},
            ],
            total_llm_calls=3,
            recovery_attempts=1,
            recovery_successes=0,
        )
        self.assertAlmostEqual(rel["sentence_completion_rate"], 0.5)
        self.assertAlmostEqual(rel["missing_sentence_rate"], 0.5)
        self.assertAlmostEqual(rel["duplicate_sentence_rate"], 0.25)

    def test_failure_taxonomy_and_report_header_enforcement(self):
        summary = categorize_failures([
            {"sample_id": "s1", "earliest_stage": FailureStage.TOKENIZATION},
            {"sample_id": "s2", "earliest_stage": FailureStage.KNOWLEDGE_MATCHING},
            {"sample_id": "s3", "earliest_stage": FailureStage.TOKENIZATION},
        ])
        self.assertEqual(summary["total_failures"], 3)
        self.assertEqual(summary["by_stage"][FailureStage.TOKENIZATION], 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "rep.json")
            md_path = os.path.join(tmpdir, "rep.md")
            with self.assertRaises(ValueError):
                write_benchmark_report({"code_revision": "abc"}, json_path, md_path, "Bad")

            full_report = {field: f"val-{field}" for field in REQUIRED_REPORT_FIELDS}
            full_report["results"] = {"metric": 1.0}
            full_report["failure_cases"] = []
            full_report["known_limitations"] = ["demo"]
            full_report["reproduction_commands"] = ["python test.py"]
            write_benchmark_report(full_report, json_path, md_path, "Sample Report")
            self.assertTrue(os.path.exists(json_path))
            self.assertTrue(os.path.exists(md_path))
            with open(json_path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.assertEqual(loaded["results"]["metric"], 1.0)


if __name__ == "__main__":
    unittest.main()
