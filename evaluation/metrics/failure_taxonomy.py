"""Earliest-stage failure categorization for cascading NLP/LLM pipeline errors."""
from collections import Counter
from typing import Any, Dict, Sequence


class FailureStage:
    ASR = "ASR"
    SEGMENTATION = "SEGMENTATION"
    TOKENIZATION = "TOKENIZATION"
    POS_LEMMA = "POS_LEMMA"
    KNOWLEDGE_MATCHING = "KNOWLEDGE_MATCHING"
    CANDIDATE_GEN = "CANDIDATE_GEN"
    LLM_SELECTION = "LLM_SELECTION"
    LLM_TRANSLATION = "LLM_TRANSLATION"
    VALIDATION = "VALIDATION"
    RECOVERY = "RECOVERY"
    RUNTIME = "RUNTIME"


def categorize_failures(cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Groups failures by earliest causal pipeline stage."""
    counts = Counter(str(case.get("earliest_stage", "UNKNOWN")) for case in cases)
    return {
        "total_failures": len(cases),
        "by_stage": dict(counts),
    }
