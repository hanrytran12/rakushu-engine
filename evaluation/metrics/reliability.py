"""Translation reliability, latency summary, and throughput metrics."""
import math
from typing import Any, Dict, Optional, Sequence


def latency_summary(latencies_ms: Sequence[float]) -> Dict[str, Any]:
    """Computes count, mean, P50, P95, min, and max latency in milliseconds."""
    values = sorted(float(v) for v in latencies_ms)
    if not values:
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

    def percentile(pct: float) -> float:
        idx = max(0, min(len(values) - 1, math.ceil(pct * len(values)) - 1))
        return values[idx]

    return {
        "count": len(values),
        "avg_ms": round(sum(values) / len(values), 2),
        "p50_ms": round(percentile(0.50), 2),
        "p95_ms": round(percentile(0.95), 2),
        "min_ms": round(values[0], 2),
        "max_ms": round(values[-1], 2),
    }


def compute_throughput(token_count: int, duration_ns: int) -> Optional[float]:
    """Computes tokens per second from nanosecond duration; None if duration invalid."""
    if token_count is None or duration_ns is None or duration_ns <= 0:
        return None
    return round(float(token_count) * 1_000_000_000 / float(duration_ns), 2)


def translation_reliability_metrics(
    expected_ids: Sequence[int],
    returned_records: Sequence[Dict[str, Any]],
    total_llm_calls: int = 0,
    recovery_attempts: int = 0,
    recovery_successes: int = 0,
    valid_json_calls: Optional[int] = None,
    total_json_calls: Optional[int] = None,
    candidate_coverage_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes strict completion, identity, duplicate, and recovery reliability rates."""
    expected_set = set(expected_ids)
    total_expected = len(expected_set)
    if total_expected == 0:
        return {"total_expected": 0}

    seen_counts: Dict[int, int] = {}
    valid_completed: set = set()
    invalid_identity_count = 0

    for rec in returned_records:
        try:
            sid = int(rec.get("sentence_number"))
        except (TypeError, ValueError):
            invalid_identity_count += 1
            continue
        if sid not in expected_set:
            invalid_identity_count += 1
            continue
        seen_counts[sid] = seen_counts.get(sid, 0) + 1
        translation = str(rec.get("translation_vi", "")).strip()
        if translation:
            valid_completed.add(sid)

    duplicate_events = sum(max(0, cnt - 1) for cnt in seen_counts.values())
    missing_count = len(expected_set - valid_completed)
    valid_identities = sum(seen_counts.values())
    total_returned = len(returned_records)

    json_calls = total_json_calls if total_json_calls is not None else max(total_llm_calls, 1)
    json_valid = valid_json_calls if valid_json_calls is not None else json_calls

    return {
        "total_expected": total_expected,
        "completed_sentences": len(valid_completed),
        "sentence_completion_rate": round(len(valid_completed) / total_expected, 4),
        "missing_sentence_rate": round(missing_count / total_expected, 4),
        "duplicate_sentence_rate": round(duplicate_events / total_expected, 4),
        "sentence_identity_preservation_rate": (
            round(valid_identities / total_returned, 4) if total_returned > 0 else 0.0
        ),
        "invalid_identity_count": invalid_identity_count,
        "valid_structured_output_rate": round(json_valid / json_calls, 4) if json_calls > 0 else 0.0,
        "candidate_selection_coverage": candidate_coverage_rate,
        "recovery_attempt_rate": round(recovery_attempts / total_expected, 4),
        "recovery_success_rate": (
            round(recovery_successes / recovery_attempts, 4) if recovery_attempts > 0 else 0.0
        ),
        "unresolved_sentence_rate": round(missing_count / total_expected, 4),
        "total_llm_calls": total_llm_calls,
    }
