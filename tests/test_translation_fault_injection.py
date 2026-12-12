"""Deterministic 10-scenario fault-injection tests for F05 adaptive translation recovery."""
import json
import os
import sys
import unittest
from unittest.mock import patch

import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.metrics.reliability import translation_reliability_metrics
from src.models import TokenModel
from src.services.llm_service import LlmEnrichmentService


def _make_items(n: int):
    return [{"sentence_number": i, "text": f"文{i}のテストです。"} for i in range(1, n + 1)]


class TestTranslationFaultInjection(unittest.TestCase):
    def test_01_missing_sentences_recovered_without_retranslating_successes(self):
        svc = LlmEnrichmentService()
        calls = []

        def fake_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            items = json.loads(prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0])
            sids = [x["sentence_number"] for x in items]
            calls.append(sids)
            if sids == [1, 2, 3, 4]:
                return {"sentences": [
                    {"sentence_number": 1, "translation_vi": "Dịch 1"},
                    {"sentence_number": 3, "translation_vi": "Dịch 3"},
                ]}
            return {"sentences": [{"sentence_number": x["sentence_number"], "translation_vi": f"Dịch {x['sentence_number']}"} for x in items]}

        svc._call_llm = fake_call
        out = svc.translate_chunk(_make_items(4))
        self.assertEqual(sorted(out), [1, 2, 3, 4])
        self.assertEqual(calls, [[1, 2, 3, 4], [2, 4]])

    def test_02_duplicate_sentence_ids_keep_first_and_recover_omitted(self):
        svc = LlmEnrichmentService()

        def fake_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            items = json.loads(prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0])
            sids = [x["sentence_number"] for x in items]
            if len(sids) > 1:
                return {"sentences": [
                    {"sentence_number": 1, "translation_vi": "Bản đầu 1"},
                    {"sentence_number": 1, "translation_vi": "Bản trùng 1"},
                ]}
            return {"sentences": [{"sentence_number": sids[0], "translation_vi": f"Dịch {sids[0]}"}]}

        svc._call_llm = fake_call
        out = svc.translate_chunk(_make_items(2))
        self.assertEqual(out[1]["translation_vi"], "Bản đầu 1")
        self.assertEqual(out[2]["translation_vi"], "Dịch 2")

    def test_03_invalid_json_recovered_via_retry_and_split(self):
        svc = LlmEnrichmentService()

        class FakeResp:
            def __init__(self, status_code, content):
                self.status_code = status_code
                self._content = content
                self.text = content

            def json(self):
                return {"message": {"content": self._content}}

        def fake_post(url, json=None, timeout=None):
            prompt = json["messages"][1]["content"]
            items = eval_items(prompt)
            if len(items) > 1:
                return FakeResp(200, "NOT_JSON{{{broken")
            return FakeResp(200, '{"sentences":[{"sentence_number":' + str(items[0]["sentence_number"]) + ',"translation_vi":"OK"}]}')

        def eval_items(prompt):
            return json_loads_input(prompt)

        def json_loads_input(prompt):
            return json.loads(prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0])

        with patch("time.sleep"), patch("requests.post", side_effect=fake_post):
            out = svc.translate_chunk(_make_items(2))
        self.assertEqual(sorted(out), [1, 2])

    def test_04_truncated_llm_output_recovers_missing_tail(self):
        svc = LlmEnrichmentService()

        def fake_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            items = json.loads(prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0])
            if len(items) == 4:
                # Truncated: only sentences 1 & 2 returned cleanly; 3 has empty translation
                return {"sentences": [
                    {"sentence_number": 1, "translation_vi": "Dịch 1"},
                    {"sentence_number": 2, "translation_vi": "Dịch 2"},
                    {"sentence_number": 3, "translation_vi": ""},
                ]}
            return {"sentences": [{"sentence_number": x["sentence_number"], "translation_vi": f"Dịch {x['sentence_number']}"} for x in items]}

        svc._call_llm = fake_call
        out = svc.translate_chunk(_make_items(4))
        self.assertEqual(sorted(out), [1, 2, 3, 4])

    def test_05_incorrect_candidate_identifiers_rejected_safely(self):
        svc = LlmEnrichmentService()
        tok = TokenModel(surface="見る", lemma="見る", reading="ミル", pos="VERB")
        cands = {"t1": [
            {"candidate_id": "t1-c1", "token_key": "t1", "token_id": tok.token_id, "token": "見る", "meaning": "xem"},
            {"candidate_id": "t1-c2", "token_key": "t1", "token_id": tok.token_id, "token": "見る", "meaning": "thử"},
        ]}
        report = svc.resolve_token_selections_detailed(
            [{"token_key": "t1", "candidate_id": "t9-fake"}], cands, [tok], sentence_number=1
        )
        self.assertEqual(report.accepted_invalid_count, 0)
        self.assertEqual(report.raw_invalid_count, 1)
        self.assertEqual(report.legacy_meanings, {})

    def test_06_out_of_order_sentences_preserved_by_identity(self):
        svc = LlmEnrichmentService()

        def fake_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            return {"sentences": [
                {"sentence_number": 3, "translation_vi": "Ba"},
                {"sentence_number": 1, "translation_vi": "Một"},
                {"sentence_number": 2, "translation_vi": "Hai"},
            ]}

        svc._call_llm = fake_call
        out = svc.translate_chunk(_make_items(3))
        self.assertEqual((out[1]["translation_vi"], out[2]["translation_vi"], out[3]["translation_vi"]), ("Một", "Hai", "Ba"))

    def test_07_llm_timeout_handled_without_crashing(self):
        svc = LlmEnrichmentService()
        with patch("time.sleep"), patch("requests.post", side_effect=requests.exceptions.Timeout("read timeout")):
            out = svc.translate_chunk(_make_items(2))
        self.assertEqual(out, {})

    def test_08_partial_chunk_failure_preserves_previously_succeeded_results(self):
        svc = LlmEnrichmentService()

        def fake_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            items = json.loads(prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0])
            sids = [x["sentence_number"] for x in items]
            if sids == [1, 2, 3]:
                return {"sentences": [{"sentence_number": 1, "translation_vi": "Giữ lại câu 1"}]}
            if sids == [2, 3]:
                return {"sentences": [{"sentence_number": 2, "translation_vi": "Giữ lại câu 2"}]}
            return None  # sentence 3 persistently fails

        svc._call_llm = fake_call
        out = svc.translate_chunk(_make_items(3))
        self.assertEqual(sorted(out), [1, 2])
        self.assertEqual(out[1]["translation_vi"], "Giữ lại câu 1")
        self.assertEqual(out[2]["translation_vi"], "Giữ lại câu 2")

    def test_09_collapse_and_missing_in_same_batch_both_recovered(self):
        svc = LlmEnrichmentService()
        calls = []

        def fake_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            items = json.loads(prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0])
            sids = [x["sentence_number"] for x in items]
            calls.append(sids)
            if sids == [1, 2, 3, 4]:
                # 1, 2, 3 collapsed to identical output AND 4 is missing!
                return {"sentences": [
                    {"sentence_number": 1, "translation_vi": "Lặp lại."},
                    {"sentence_number": 2, "translation_vi": "Lặp lại."},
                    {"sentence_number": 3, "translation_vi": "Lặp lại."},
                ]}
            return {"sentences": [{"sentence_number": x["sentence_number"], "translation_vi": f"Riêng {x['sentence_number']}"} for x in items]}

        svc._call_llm = fake_call
        out = svc.translate_chunk(_make_items(4))
        # Must recover BOTH the collapsed sentences AND the missing sentence #4!
        self.assertEqual(sorted(out), [1, 2, 3, 4])
        self.assertEqual(out[4]["translation_vi"], "Riêng 4")
        self.assertIn([4], calls)

    def test_10_retry_and_call_budget_exhaustion_bounds_calls(self):
        svc = LlmEnrichmentService()
        calls = []

        def fake_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            items = json.loads(prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0])
            calls.append([x["sentence_number"] for x in items])
            return None  # total failure on every call

        svc._call_llm = fake_call
        with patch.dict(os.environ, {"LLM_ADAPTIVE_MAX_BATCH_CALLS": "3", "LLM_ADAPTIVE_MAX_SPLIT_DEPTH": "4"}):
            out = svc.translate_chunk(_make_items(4))

        self.assertEqual(out, {})
        self.assertLessEqual(len(calls), 3)
        self.assertTrue(svc.last_chunk_metrics.get("budget_exhausted"))
        self.assertEqual(svc.last_chunk_metrics.get("batch_calls"), 3)

        rel = translation_reliability_metrics([1, 2, 3, 4], [], total_llm_calls=len(calls))
        self.assertEqual(rel["sentence_completion_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
