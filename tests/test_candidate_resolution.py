"""TDD tests for F04 candidate resolution states, abstention, ownership, and bounded repair."""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import (
    CandidateResolutionState,
    SentenceResolutionReport,
    TokenModel,
    TokenResolutionRecord,
)
from src.services.candidate_resolver import CandidateResolver
from src.services.llm_service import LlmEnrichmentService


class TestCandidateResolution(unittest.TestCase):
    def _make_token_and_candidates(self, surface="かける", lemma="かける", meanings=("treo", "gọi điện")):
        tok = TokenModel(surface=surface, lemma=lemma, reading="カケル", pos="VERB")
        cands = {
            "t1": [
                {
                    "candidate_id": f"t1-c{i}",
                    "token_key": "t1",
                    "token_id": tok.token_id,
                    "token": surface,
                    "lemma": lemma,
                    "token_pos": "VERB",
                    "term": lemma,
                    "reading": "かける",
                    "pos": "Ichidan verb",
                    "meaning": m,
                }
                for i, m in enumerate(meanings, start=1)
            ]
        }
        return tok, cands

    def test_valid_selection_uses_server_meaning_only(self):
        tok, cands = self._make_token_and_candidates()
        resolver = CandidateResolver()
        report = resolver.resolve(
            selections=[{
                "token_key": "t1",
                "status": "SELECTED",
                "candidate_id": "t1-c2",
                "meaning": "LLM_HALLUCINATED_MEANING",
            }],
            token_candidates=cands,
            tokens=[tok],
            sentence_number=1,
        )
        self.assertIsInstance(report, SentenceResolutionReport)
        rec = report.records[tok.token_id]
        self.assertEqual(rec.state, CandidateResolutionState.VALID)
        self.assertEqual(rec.resolved_meaning, "gọi điện")
        self.assertEqual(report.accepted_invalid_count, 0)
        self.assertEqual(report.legacy_meanings[tok.token_id], "gọi điện")
        self.assertEqual(report.legacy_meanings[tok.surface], "gọi điện")

    def test_explicit_abstention_no_suitable_candidate_and_ambiguous(self):
        tok, cands = self._make_token_and_candidates()
        resolver = CandidateResolver()

        rep_no = resolver.resolve(
            selections=[{
                "token_key": "t1",
                "status": "NO_SUITABLE_CANDIDATE",
                "candidate_id": None,
                "reason": "Idiomatic usage missing from candidates",
            }],
            token_candidates=cands,
            tokens=[tok],
        )
        rec_no = rep_no.records[tok.token_id]
        self.assertEqual(rec_no.state, CandidateResolutionState.NO_SUITABLE_CANDIDATE)
        self.assertTrue(rec_no.missing_sense_candidate)
        self.assertIsNone(rec_no.resolved_meaning)
        self.assertEqual(rep_no.abstained_count, 1)
        self.assertEqual(rep_no.recoverable_token_keys, [])
        self.assertEqual(rep_no.legacy_meanings, {})

        rep_amb = resolver.resolve(
            selections=[{"token_key": "t1", "status": "AMBIGUOUS", "candidate_id": None}],
            token_candidates=cands,
            tokens=[tok],
        )
        self.assertEqual(rep_amb.records[tok.token_id].state, CandidateResolutionState.AMBIGUOUS)
        self.assertEqual(rep_amb.ambiguous_count, 1)
        self.assertEqual(rep_amb.recoverable_token_keys, [])

    def test_single_candidate_auto_resolves_when_omitted_but_honors_explicit_abstention(self):
        tok, cands = self._make_token_and_candidates(meanings=("treo",))
        resolver = CandidateResolver()

        rep_auto = resolver.resolve(selections=[], token_candidates=cands, tokens=[tok])
        self.assertEqual(rep_auto.records[tok.token_id].state, CandidateResolutionState.VALID)
        self.assertEqual(rep_auto.legacy_meanings[tok.token_id], "treo")

        rep_abstain = resolver.resolve(
            selections=[{"token_key": "t1", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None}],
            token_candidates=cands,
            tokens=[tok],
        )
        self.assertEqual(
            rep_abstain.records[tok.token_id].state,
            CandidateResolutionState.NO_SUITABLE_CANDIDATE,
        )
        self.assertEqual(rep_abstain.legacy_meanings, {})

    def test_duplicate_conflicting_token_key_rejected_as_invalid(self):
        tok, cands = self._make_token_and_candidates()
        resolver = CandidateResolver()
        with self.assertLogs("RakushuPipeline", level="WARNING") as logs:
            report = resolver.resolve(
                selections=[
                    {"token_key": "t1", "candidate_id": "t1-c1"},
                    {"token_key": "t1", "candidate_id": "t1-c2"},
                ],
                token_candidates=cands,
                tokens=[tok],
            )
        rec = report.records[tok.token_id]
        self.assertEqual(rec.state, CandidateResolutionState.INVALID_CANDIDATE)
        self.assertEqual(rec.rejection_reason, "duplicate_token_key")
        self.assertEqual(report.duplicate_key_count, 1)
        self.assertEqual(report.accepted_invalid_count, 0)
        self.assertEqual(report.legacy_meanings, {})
        self.assertIn("t1", report.recoverable_token_keys)
        self.assertTrue(any("duplicate_token_key" in line for line in logs.output))

    def test_repeated_surface_prevents_alias_bleed_when_one_occurrence_abstained(self):
        t1 = TokenModel(surface="見る", lemma="見る", reading="ミル", pos="VERB")
        t2 = TokenModel(surface="見る", lemma="見る", reading="ミル", pos="VERB")
        cands = {
            "t1": [
                {"candidate_id": "t1-c1", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "xem"},
                {"candidate_id": "t1-c2", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "thử xem"},
            ],
            "t2": [
                {"candidate_id": "t2-c1", "token_key": "t2", "token_id": t2.token_id, "token": "見る", "meaning": "xem"},
                {"candidate_id": "t2-c2", "token_key": "t2", "token_id": t2.token_id, "token": "見る", "meaning": "gặp"},
            ],
        }
        report = CandidateResolver().resolve(
            selections=[
                {"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c1"},
                {"token_key": "t2", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None},
            ],
            token_candidates=cands,
            tokens=[t1, t2],
        )
        self.assertEqual(report.records[t1.token_id].state, CandidateResolutionState.VALID)
        self.assertEqual(report.records[t2.token_id].state, CandidateResolutionState.NO_SUITABLE_CANDIDATE)
        self.assertEqual(report.legacy_meanings.get(t1.token_id), "xem")
        self.assertNotIn(t2.token_id, report.legacy_meanings)
        # Surface alias MUST NOT be emitted so t2 cannot accidentally inherit t1's meaning!
        self.assertNotIn("見る", report.legacy_meanings)

    def test_cross_token_candidate_ownership_rejected(self):
        t1 = TokenModel(surface="見る", lemma="見る", reading="ミル", pos="VERB")
        t2 = TokenModel(surface="聞く", lemma="聞く", reading="キク", pos="VERB")
        cands = {
            "t1": [
                {"candidate_id": "t1-c1", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "xem"},
                {"candidate_id": "t1-c2", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "nhìn"},
            ],
            "t2": [
                {"candidate_id": "t2-c1", "token_key": "t2", "token_id": t2.token_id, "token": "聞く", "meaning": "nghe"},
                {"candidate_id": "t2-c2", "token_key": "t2", "token_id": t2.token_id, "token": "聞く", "meaning": "hỏi"},
            ],
        }
        report = CandidateResolver().resolve(
            selections=[
                {"token_key": "t1", "candidate_id": "t2-c1"},
                {"token_key": "t2", "candidate_id": "t2-c1"},
            ],
            token_candidates=cands,
            tokens=[t1, t2],
        )
        self.assertEqual(report.records[t1.token_id].state, CandidateResolutionState.INVALID_CANDIDATE)
        self.assertEqual(report.records[t2.token_id].state, CandidateResolutionState.VALID)
        self.assertEqual(report.recoverable_token_keys, ["t1"])

    def test_bounded_repair_preserves_valid_and_skips_abstentions(self):
        llm_svc = LlmEnrichmentService()
        t1 = TokenModel(surface="見る", lemma="見る", reading="ミル", pos="VERB")
        t2 = TokenModel(surface="かける", lemma="かける", reading="カケル", pos="VERB")
        t3 = TokenModel(surface="行く", lemma="行く", reading="イク", pos="VERB")
        cands = {
            "t1": [
                {"candidate_id": "t1-c1", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "xem"},
                {"candidate_id": "t1-c2", "token_key": "t1", "token_id": t1.token_id, "token": "見る", "meaning": "thử"},
            ],
            "t2": [
                {"candidate_id": "t2-c1", "token_key": "t2", "token_id": t2.token_id, "token": "かける", "meaning": "treo"},
                {"candidate_id": "t2-c2", "token_key": "t2", "token_id": t2.token_id, "token": "かける", "meaning": "gọi điện"},
            ],
            "t3": [
                {"candidate_id": "t3-c1", "token_key": "t3", "token_id": t3.token_id, "token": "行く", "meaning": "đi"},
                {"candidate_id": "t3-c2", "token_key": "t3", "token_id": t3.token_id, "token": "行く", "meaning": "tiến hành"},
            ],
        }
        initial_report = llm_svc.resolve_token_selections_detailed(
            [
                {"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c1"},
                {"token_key": "t2", "status": "SELECTED", "candidate_id": "t2-c999"},
                {"token_key": "t3", "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None},
            ],
            cands,
            [t1, t2, t3],
            sentence_number=1,
        )
        self.assertEqual(initial_report.recoverable_token_keys, ["t2"])

        calls = []

        def fake_repair_call(prompt, system_prompt=None, max_attempts=None, request_purpose=None):
            calls.append((request_purpose, max_attempts, prompt))
            return {
                "token_selections": [
                    {"token_key": "t2", "status": "SELECTED", "candidate_id": "t2-c2"},
                    # Maliciously attempt to overwrite already-valid t1: MUST be ignored!
                    {"token_key": "t1", "status": "SELECTED", "candidate_id": "t1-c2"},
                ]
            }

        with patch.dict(os.environ, {"LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS": "1"}):
            with patch.object(llm_svc, "_call_llm", side_effect=fake_repair_call):
                repaired = llm_svc.repair_token_selections(
                    sentence_text="見てから電話をかける。",
                    tokens=[t1, t2, t3],
                    token_candidates=cands,
                    report=initial_report,
                    sentence_number=1,
                )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "candidate_repair")
        self.assertEqual(calls[0][1], 1)
        self.assertNotIn("t3-c1", calls[0][2])  # abstained token must not be re-queried
        self.assertEqual(repaired.records[t1.token_id].resolved_meaning, "xem")  # preserved!
        self.assertEqual(repaired.records[t2.token_id].resolved_meaning, "gọi điện")
        self.assertEqual(repaired.records[t3.token_id].state, CandidateResolutionState.NO_SUITABLE_CANDIDATE)
        self.assertTrue(repaired.recovery_attempted)
        self.assertTrue(repaired.recovery_succeeded)

    def test_repair_disabled_when_budget_zero(self):
        llm_svc = LlmEnrichmentService()
        tok, cands = self._make_token_and_candidates()
        report = llm_svc.resolve_token_selections_detailed(
            [{"token_key": "t1", "candidate_id": "t1-c999"}], cands, [tok]
        )
        with patch.dict(os.environ, {"LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS": "0"}):
            with patch.object(llm_svc, "_call_llm") as mock_call:
                out = llm_svc.repair_token_selections("かける。", [tok], cands, report)
        mock_call.assert_not_called()
        self.assertFalse(out.recovery_attempted)
        self.assertEqual(out.records[tok.token_id].state, CandidateResolutionState.INVALID_CANDIDATE)

    def test_sentence_fallback_failure_does_not_fabricate_first_dictionary_sense(self):
        from src.models import DictionaryEntry
        llm_svc = LlmEnrichmentService()
        tok = TokenModel(surface="日本", lemma="日本", reading="ニホン", pos="NOUN")
        mk = [DictionaryEntry(term="日本", reading="にほん", pos="NOUN", meaning="Nhật Bản")]
        with patch.object(llm_svc, "_call_llm", return_value=None):
            trans, meanings, oovs = llm_svc.translate_sentence_with_context(
                sentence_text="日本に行く。",
                tokens=[tok],
                matched_knowledge=mk,
            )
        self.assertEqual(trans, "")
        self.assertEqual(meanings, {})
        self.assertEqual(oovs, [])
        self.assertTrue(llm_svc.last_sentence_translation_failed)


if __name__ == "__main__":
    unittest.main()
