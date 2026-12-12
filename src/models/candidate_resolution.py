"""Models for server-owned candidate resolution states and validation audits."""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class CandidateResolutionState:
    VALID = "VALID"
    INVALID_CANDIDATE = "INVALID_CANDIDATE"
    NO_SUITABLE_CANDIDATE = "NO_SUITABLE_CANDIDATE"
    AMBIGUOUS = "AMBIGUOUS"
    UNRESOLVED = "UNRESOLVED"


VALID_MODEL_STATUSES = {
    "SELECTED",
    CandidateResolutionState.NO_SUITABLE_CANDIDATE,
    CandidateResolutionState.AMBIGUOUS,
    CandidateResolutionState.UNRESOLVED,
}


@dataclass
class TokenResolutionRecord:
    token_key: str
    token_id: str
    surface: str
    lemma: str
    state: str
    candidate_id: Optional[str] = None
    resolved_meaning: Optional[str] = None
    rejection_reason: Optional[str] = None
    model_reason: str = ""
    candidate_count: int = 0
    missing_sense_candidate: bool = False
    recovery_attempted: bool = False
    recovery_succeeded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SentenceResolutionReport:
    sentence_number: Optional[int] = None
    records: Dict[str, TokenResolutionRecord] = field(default_factory=dict)
    records_by_key: Dict[str, TokenResolutionRecord] = field(default_factory=dict)
    legacy_meanings: Dict[str, str] = field(default_factory=dict)
    raw_selection_count: int = 0
    raw_invalid_count: int = 0
    accepted_invalid_count: int = 0
    duplicate_key_count: int = 0
    unexpected_selection_count: int = 0
    abstained_count: int = 0
    ambiguous_count: int = 0
    unresolved_count: int = 0
    missing_sense_records: List[TokenResolutionRecord] = field(default_factory=list)
    recoverable_token_keys: List[str] = field(default_factory=list)
    recovery_attempted: bool = False
    recovery_reason: str = ""
    recovery_latency_ms: float = 0.0
    recovery_succeeded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentence_number": self.sentence_number,
            "records": [rec.to_dict() for rec in self.records_by_key.values()],
            "raw_selection_count": self.raw_selection_count,
            "raw_invalid_count": self.raw_invalid_count,
            "accepted_invalid_count": self.accepted_invalid_count,
            "duplicate_key_count": self.duplicate_key_count,
            "unexpected_selection_count": self.unexpected_selection_count,
            "abstained_count": self.abstained_count,
            "ambiguous_count": self.ambiguous_count,
            "unresolved_count": self.unresolved_count,
            "missing_sense_count": len(self.missing_sense_records),
            "recoverable_token_keys": list(self.recoverable_token_keys),
            "recovery_attempted": self.recovery_attempted,
            "recovery_reason": self.recovery_reason,
            "recovery_latency_ms": self.recovery_latency_ms,
            "recovery_succeeded": self.recovery_succeeded,
        }
