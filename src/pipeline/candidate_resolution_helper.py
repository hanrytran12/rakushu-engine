"""Shared pipeline helper for F04 candidate resolution, bounded repair, and token assignment."""
import os
from typing import Any, Dict, List, Optional, Tuple
from src.models import CandidateResolutionState, SentenceResolutionReport, TokenModel


def candidate_repair_enabled() -> bool:
    return max(0, int(os.environ.get("LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS", "1"))) > 0


def apply_token_meanings(
    tokens: List[TokenModel],
    token_meanings: Dict[str, str],
    report: Optional[SentenceResolutionReport] = None,
) -> None:
    """Assigns contextual meanings safely without bleeding surface aliases across unresolved tokens."""
    records_by_id = report.records if report is not None else {}
    for tok in tokens:
        if tok.token_id in token_meanings:
            tok.context_meaning = token_meanings[tok.token_id]
        else:
            rec = records_by_id.get(tok.token_id)
            if rec is not None and rec.state != CandidateResolutionState.VALID:
                continue
            if tok.surface in token_meanings:
                tok.context_meaning = token_meanings[tok.surface]


def resolve_sentence_candidates(
    llm_svc: Any,
    raw_selections: Any,
    token_candidates: Dict[str, List[Dict[str, Any]]],
    tokens: List[TokenModel],
    sentence_text: str,
    sentence_number: int,
) -> Tuple[Dict[str, str], Optional[SentenceResolutionReport]]:
    """Synchronous resolution + bounded repair shared by non-streaming pipeline_runner."""
    if not hasattr(llm_svc, "resolve_token_selections_detailed"):
        meanings = llm_svc.resolve_token_selections(
            raw_selections, token_candidates, tokens, sentence_number=sentence_number
        )
        apply_token_meanings(tokens, meanings, None)
        return meanings, None

    report = llm_svc.resolve_token_selections_detailed(
        raw_selections, token_candidates, tokens, sentence_number=sentence_number
    )
    if report.recoverable_token_keys and candidate_repair_enabled() and hasattr(llm_svc, "repair_token_selections"):
        report = llm_svc.repair_token_selections(
            sentence_text=sentence_text,
            tokens=tokens,
            token_candidates=token_candidates,
            report=report,
            sentence_number=sentence_number,
        )
    apply_token_meanings(tokens, report.legacy_meanings, report)
    return report.legacy_meanings, report


def stream_resolve_sentence_candidates(
    llm_svc: Any,
    raw_selections: Any,
    token_candidates: Dict[str, List[Dict[str, Any]]],
    tokens: List[TokenModel],
    sentence_text: str,
    sentence_number: int,
    heartbeat_runner: Any,
):
    """Streaming resolution + heartbeat-wrapped bounded repair for pipeline_streamer."""
    if not hasattr(llm_svc, "resolve_token_selections_detailed"):
        meanings = llm_svc.resolve_token_selections(
            raw_selections, token_candidates, tokens, sentence_number=sentence_number
        )
        apply_token_meanings(tokens, meanings, None)
        return meanings, None

    report = llm_svc.resolve_token_selections_detailed(
        raw_selections, token_candidates, tokens, sentence_number=sentence_number
    )
    if report.recoverable_token_keys and candidate_repair_enabled() and hasattr(llm_svc, "repair_token_selections"):
        report = yield from heartbeat_runner(
            llm_svc.repair_token_selections,
            sentence_text=sentence_text,
            tokens=tokens,
            token_candidates=token_candidates,
            report=report,
            sentence_number=sentence_number,
        )
    apply_token_meanings(tokens, report.legacy_meanings, report)
    return report.legacy_meanings, report
