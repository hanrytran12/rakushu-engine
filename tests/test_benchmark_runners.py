"""Unit tests for F06/F07 runner utilities and F09.1 benchmark report integrity."""
import json
import os
import sys
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.reporting import validate_report_dict
from evaluation.runners.run_asr_benchmark import evaluate_asr_predictions
from evaluation.runners.run_llm_performance import (
    parse_ollama_response_metrics,
    summarize_llm_performance_runs,
)

EXPECTED_P0_REPORTS = (
    "nlp_evaluation_v1.json",
    "knowledge_matching_v1.json",
    "wsd_ablation_v1.json",
    "candidate_validation_v1.json",
    "translation_reliability_v1.json",
)
FORBIDDEN_EMPTY_REPORTS = (
    "asr_inference_v1.json",
    "asr_inference_v1.md",
    "llm_performance_v1.json",
    "llm_performance_v1.md",
)
EXPECTED_STAGING_SHA256 = "1d500ba459be13c869b1c6d4a62dc70286b8bf777a8e807e030d52c008d4c1f4"


class TestBenchmarkRunners(unittest.TestCase):
    def test_evaluate_asr_predictions_aggregates_cer_and_rtf(self):
        samples = [
            {
                "sample_id": "s1",
                "reference_text": "今日はいい天気ですね。",
                "hypothesis_text": "今日はいい天気ですね",
                "audio_duration_sec": 2.0,
                "inference_sec": 0.4,
            },
            {
                "sample_id": "s2",
                "reference_text": "東京駅に行く",
                "hypothesis_text": "大阪駅に行く",
                "audio_duration_sec": 3.0,
                "inference_sec": 0.6,
            },
        ]
        res = evaluate_asr_predictions(samples, model_size="tiny", model_load_sec=1.25)
        self.assertEqual(res["sample_count"], 2)
        self.assertEqual(res["model_load_sec"], 1.25)
        self.assertGreater(res["avg_raw_cer"], res["avg_normalized_cer"])
        self.assertAlmostEqual(res["overall_rtf"], 0.2, places=4)
        self.assertEqual(res["config"]["compute_type"], "int8")

    def test_parse_ollama_response_metrics_does_not_estimate_ttft(self):
        payload = {
            "load_duration": 500_000_000,
            "prompt_eval_count": 200,
            "prompt_eval_duration": 2_000_000_000,
            "eval_count": 50,
            "eval_duration": 2_500_000_000,
            "total_duration": 5_000_000_000,
        }
        parsed = parse_ollama_response_metrics(payload, http_elapsed_ms=5120.5)
        self.assertIsNone(parsed["ttft_ms"])
        self.assertAlmostEqual(parsed["model_load_ms"], 500.0, places=2)
        self.assertAlmostEqual(parsed["prompt_tokens_per_sec"], 100.0, places=2)
        self.assertAlmostEqual(parsed["generation_tokens_per_sec"], 20.0, places=2)
        self.assertAlmostEqual(parsed["ollama_total_ms"], 5000.0, places=2)

    def test_summarize_llm_performance_runs_separates_cold_and_warm(self):
        records = [
            {
                "run_type": "cold",
                "http_elapsed_ms": 4000.0,
                "prompt_tokens_per_sec": 80.0,
                "generation_tokens_per_sec": 15.0,
                "valid_json": True,
            },
            {
                "run_type": "warm",
                "http_elapsed_ms": 1000.0,
                "prompt_tokens_per_sec": 120.0,
                "generation_tokens_per_sec": 25.0,
                "valid_json": True,
            },
            {
                "run_type": "warm",
                "http_elapsed_ms": 1500.0,
                "prompt_tokens_per_sec": 100.0,
                "generation_tokens_per_sec": 20.0,
                "valid_json": False,
            },
        ]
        summary = summarize_llm_performance_runs(records)
        self.assertEqual(summary["total_runs"], 3)
        self.assertEqual(summary["cold_start"]["count"], 1)
        self.assertEqual(summary["warm_runs"]["count"], 2)
        self.assertAlmostEqual(summary["warm_runs"]["json_validity_rate"], 0.5, places=4)
        self.assertAlmostEqual(summary["cold_start"]["avg_generation_tokens_per_sec"], 15.0, places=2)

    def test_committed_benchmark_reports_pass_schema_and_omit_empty_p1_reports(self):
        reports_dir = os.path.join(ROOT_DIR, "reports", "benchmarks")
        self.assertTrue(os.path.isdir(reports_dir))

        for fname in EXPECTED_P0_REPORTS:
            fpath = os.path.join(reports_dir, fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing benchmark report: {fpath}")
            with open(fpath, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            missing = validate_report_dict(data)
            self.assertEqual(missing, [], f"{fname} missing required fields: {missing}")

        for forbidden in FORBIDDEN_EMPTY_REPORTS:
            self.assertFalse(
                os.path.exists(os.path.join(reports_dir, forbidden)),
                f"Unexecuted P1 report must not exist: {forbidden}",
            )

    def test_frozen_config_records_baseline_db_and_runtime_status(self):
        frozen_path = os.path.join(ROOT_DIR, "evaluation", "configs", "frozen_v1.json")
        self.assertTrue(os.path.isfile(frozen_path))
        with open(frozen_path, "r", encoding="utf-8") as handle:
            frozen = json.load(handle)
        self.assertEqual(
            frozen["databases"]["jmdict_1000_staging.db"]["sha256"],
            EXPECTED_STAGING_SHA256,
        )
        self.assertEqual(frozen["llm_runtime_config"]["status"], "NO_LOCAL_RUNTIME")


if __name__ == "__main__":
    unittest.main()
