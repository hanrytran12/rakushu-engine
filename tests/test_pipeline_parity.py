"""Parity tests ensuring streaming and non-streaming pipelines apply F04 candidate resolution identically."""
import importlib
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import DictionaryEntry, SubtitleSegment
from src.services.knowledge_service import KnowledgeService
from src.services.llm_service import LlmEnrichmentService


class FakeKnowledgeService:
    def __init__(self, *args, **kwargs):
        pass

    def build_token_candidates(self, tokens, limit=5):
        out = {}
        for idx, tok in enumerate(tokens, start=1):
            if tok.pos in ("PUNCTUATION", "PARTICLE", "AUX_VERB"):
                continue
            key = f"t{idx}"
            if tok.surface == "見る":
                out[key] = [
                    {
                        "candidate_id": f"{key}-c1",
                        "token_key": key,
                        "token_id": tok.token_id,
                        "token": tok.surface,
                        "lemma": tok.lemma,
                        "token_pos": tok.pos,
                        "term": "見る",
                        "reading": "みる",
                        "pos": "Ichidan verb",
                        "meaning": "xem",
                    },
                    {
                        "candidate_id": f"{key}-c2",
                        "token_key": key,
                        "token_id": tok.token_id,
                        "token": tok.surface,
                        "lemma": tok.lemma,
                        "token_pos": tok.pos,
                        "term": "見る",
                        "reading": "みる",
                        "pos": "Ichidan verb",
                        "meaning": "thử",
                    },
                ]
        return out

    def match_hierarchical(self, tokens, sentence_text=""):
        from src.models import MatchedKnowledgeUnit
        matched = []
        oov = []
        for idx, tok in enumerate(tokens):
            if tok.pos in ("PUNCTUATION", "PARTICLE", "AUX_VERB"):
                continue
            if tok.surface == "見る":
                matched.append(MatchedKnowledgeUnit(
                    unit_type="WORD", surface=tok.surface, reading=tok.reading,
                    meaning="xem", start_token_idx=idx, end_token_idx=idx,
                ))
            else:
                oov.append(tok)
        return matched, oov


class TestPipelineParity(unittest.TestCase):
    def test_runner_and_streamer_produce_identical_occurrence_meanings_and_preserve_sse_contract(self):
        runner_mod = importlib.import_module("src.pipeline.pipeline_runner")
        streamer_mod = importlib.import_module("src.pipeline.pipeline_streamer")

        test_text = "映画を見るし、友達と見る。"
        fake_asr_seg = SubtitleSegment(segment_id="seg-parity", video_id="vid-parity", start_time=0.0, end_time=4.0, text=test_text)

        def fake_call_llm(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            if request_purpose == "chunk_translation":
                # Identify exact token_keys for the two "見る" tokens from prompt JSON
                payload_json = prompt.split("INPUT:\n", 1)[1].split("\n\nTrả về JSON", 1)[0]
                items = json.loads(payload_json)
                keys = sorted(items[0]["token_candidates"].keys())
                # First 見る is VALID ("t2-c1"), second 見る is NO_SUITABLE_CANDIDATE -> must NOT bleed!
                return {
                    "sentences": [{
                        "sentence_number": 1,
                        "translation_vi": "Tôi xem phim và cũng gặp bạn.",
                        "translation_review": {"complete": True, "missing_content": []},
                        "token_selections": [
                            {"token_key": keys[0], "status": "SELECTED", "candidate_id": f"{keys[0]}-c1"},
                            {"token_key": keys[1], "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None},
                        ],
                        "oov_learning": [],
                    }]
                }
            return None

        class NoOpOovService:
            def __init__(self, *args, **kwargs):
                pass

            def persist_candidate(self, cand):
                return cand

        with patch.object(runner_mod, "AsrService") as mock_asr_r, \
             patch.object(streamer_mod, "AsrService") as mock_asr_s, \
             patch.object(runner_mod, "KnowledgeService", FakeKnowledgeService), \
             patch.object(streamer_mod, "KnowledgeService", FakeKnowledgeService), \
             patch.object(runner_mod, "OovService", NoOpOovService), \
             patch.object(streamer_mod, "OovService", NoOpOovService), \
             patch.object(streamer_mod, "push_oovs_to_backend", return_value=0), \
             patch.object(LlmEnrichmentService, "_call_llm", side_effect=fake_call_llm):

            mock_asr_r.return_value.transcribe.return_value = fake_asr_seg
            mock_asr_s.return_value.transcribe.return_value = fake_asr_seg

            runner_res = runner_mod.run_pipeline("dummy.mp4")
            sse_events = list(streamer_mod.stream_pipeline("dummy.mp4", video_id="vid-parity"))

        sentence_events = []
        event_names = []
        for raw in sse_events:
            if raw.startswith("event: "):
                lines = raw.strip().splitlines()
                evt = lines[0].replace("event: ", "", 1)
                event_names.append(evt)
                data_line = next((ln for ln in lines if ln.startswith("data: ")), "")
                if evt == "sentence_processed" and data_line:
                    sentence_events.append(json.loads(data_line[6:])["data"])

        self.assertIn("sentence_processed", event_names)
        self.assertIn("pipeline_completed", event_names)
        self.assertEqual(len(runner_res.sentences), 1)
        self.assertEqual(len(sentence_events), 1)

        runner_miru = [t.context_meaning for t in runner_res.sentences[0].tokens if t.surface == "見る"]
        stream_miru = [t["context_meaning"] for t in sentence_events[0]["tokens"] if t["surface"] == "見る"]

        self.assertEqual(runner_miru, ["xem", ""])
        self.assertEqual(stream_miru, ["xem", ""])
        # Verify SSE wire payload remains backward-compatible (no unexpected internal candidate_resolutions key)
        self.assertNotIn("candidate_resolutions", sentence_events[0])
        # Internal runner keeps candidate_resolutions for auditing
        self.assertTrue(len(runner_res.sentences[0].candidate_resolutions) >= 2)


if __name__ == "__main__":
    unittest.main()
