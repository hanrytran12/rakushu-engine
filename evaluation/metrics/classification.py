"""Classification, span matching, and strict vs conditional WSD metrics."""
from collections import Counter
from typing import Any, Dict, Sequence, Tuple


def precision_recall_f1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Computes precision, recall, and F1 score with zero-safe division."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def span_prf1(predicted: Sequence[Tuple[Any, ...]], gold: Sequence[Tuple[Any, ...]]) -> Dict[str, Any]:
    """Computes multiset span-level precision, recall, and F1."""
    pred_counts = Counter(predicted)
    gold_counts = Counter(gold)
    tp = sum(min(pred_counts[span], gold_counts[span]) for span in pred_counts)
    fp = sum(pred_counts.values()) - tp
    fn = sum(gold_counts.values()) - tp
    return precision_recall_f1(tp, fp, fn)


def classification_accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Computes exact classification accuracy over aligned sequences."""
    if not y_true or len(y_true) != len(y_pred):
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


def strict_and_conditional_wsd_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes strict and conditional WSD metrics without dropping failed/missing cases."""
    total = len(records)
    if total == 0:
        return {"total_samples": 0}

    answerable = [r for r in records if r.get("expected_state", "VALID") == "VALID"]
    missing_sense_expected = [
        r for r in records if r.get("expected_state") == "NO_SUITABLE_CANDIDATE"
    ]
    gold_present_answerable = []
    gold_present_count = 0

    correct_answerable = 0
    correct_conditional = 0
    correct_end_to_end = 0
    valid_selections = 0
    accepted_correct = 0
    accepted_incorrect = 0
    raw_invalid_count = 0
    accepted_invalid_count = 0
    abstained_count = 0
    unresolved_count = 0
    false_acceptance_count = 0
    false_abstention_count = 0

    ms_tp = ms_fp = ms_fn = 0

    for r in records:
        exp_state = r.get("expected_state", "VALID")
        gold_ids = set(r.get("gold_candidate_ids") or [])
        valid_ids = set(r.get("valid_candidate_ids") or [])
        gold_in_cands = bool(gold_ids & valid_ids) if valid_ids else bool(gold_ids)
        if gold_in_cands:
            gold_present_count += 1

        pred_state = r.get("predicted_state", "UNRESOLVED")
        pred_cid = r.get("predicted_candidate_id")
        raw_cid = r.get("raw_selected_candidate_id")

        if raw_cid is not None and str(raw_cid).strip() != "" and raw_cid not in valid_ids:
            raw_invalid_count += 1
        elif pred_state == "INVALID_CANDIDATE" and (raw_cid is None or str(raw_cid).strip() == ""):
            raw_invalid_count += 1

        is_valid_id = pred_state == "VALID" and pred_cid in valid_ids
        if pred_state == "VALID" and pred_cid not in valid_ids:
            accepted_invalid_count += 1
        if is_valid_id:
            valid_selections += 1

        if pred_state in {"NO_SUITABLE_CANDIDATE", "AMBIGUOUS"}:
            abstained_count += 1
        if pred_state in {"UNRESOLVED", "INVALID_CANDIDATE"}:
            unresolved_count += 1

        if exp_state == "VALID":
            is_correct = bool(is_valid_id and pred_cid in gold_ids)
            if is_correct:
                correct_answerable += 1
                correct_end_to_end += 1
            if gold_in_cands:
                gold_present_answerable.append(r)
                if is_correct:
                    correct_conditional += 1
                if pred_state in {"NO_SUITABLE_CANDIDATE", "AMBIGUOUS", "UNRESOLVED"}:
                    false_abstention_count += 1
            if is_valid_id:
                if pred_cid in gold_ids:
                    accepted_correct += 1
                else:
                    accepted_incorrect += 1
        elif exp_state == "NO_SUITABLE_CANDIDATE":
            if pred_state == "NO_SUITABLE_CANDIDATE":
                correct_end_to_end += 1
            if pred_state == "VALID":
                false_acceptance_count += 1
            if is_valid_id:
                accepted_incorrect += 1
        elif exp_state == "AMBIGUOUS":
            if pred_state == "AMBIGUOUS" or (is_valid_id and pred_cid in gold_ids):
                correct_end_to_end += 1
            if is_valid_id:
                if pred_cid in gold_ids:
                    accepted_correct += 1
                else:
                    accepted_incorrect += 1

        # Missing-sense binary detection (NO_SUITABLE_CANDIDATE as positive class)
        exp_ms = exp_state == "NO_SUITABLE_CANDIDATE"
        pred_ms = pred_state == "NO_SUITABLE_CANDIDATE"
        if exp_ms and pred_ms:
            ms_tp += 1
        elif pred_ms and not exp_ms:
            ms_fp += 1
        elif exp_ms and not pred_ms:
            ms_fn += 1

    ms_prf = precision_recall_f1(ms_tp, ms_fp, ms_fn)
    return {
        "total_samples": total,
        "answerable_samples": len(answerable),
        "gold_present_samples": gold_present_count,
        "missing_sense_samples": len(missing_sense_expected),
        "candidate_coverage": (len(gold_present_answerable) / len(answerable)) if answerable else 0.0,
        "strict_answerable_accuracy": (correct_answerable / len(answerable)) if answerable else 0.0,
        "conditional_accuracy_given_gold_present": (
            (correct_conditional / len(gold_present_answerable)) if gold_present_answerable else 0.0
        ),
        "end_to_end_wsd_accuracy": correct_end_to_end / total,
        "valid_selection_coverage": valid_selections / total,
        "raw_invalid_candidate_rate": raw_invalid_count / total,
        "accepted_invalid_candidate_rate": accepted_invalid_count / total,
        "abstention_rate": abstained_count / total,
        "accuracy_among_accepted": (accepted_correct / valid_selections) if valid_selections else 0.0,
        "incorrect_selection_rate": accepted_incorrect / total,
        "unresolved_selection_rate": unresolved_count / total,
        "false_acceptance_rate": (
            (false_acceptance_count / len(missing_sense_expected)) if missing_sense_expected else 0.0
        ),
        "false_abstention_rate": (
            (false_abstention_count / len(gold_present_answerable)) if gold_present_answerable else 0.0
        ),
        "missing_sense_detection": ms_prf,
    }
