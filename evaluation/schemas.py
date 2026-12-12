"""Dataset schema validation, provenance tracking, and split leakage checks."""
from typing import Any, Dict, Iterable, List, Set

REQUIRED_DATASET_METADATA = (
    "dataset_id",
    "version",
    "source",
    "license",
    "annotation_methodology",
    "human_reviewed",
    "splits",
    "known_limitations",
)
VALID_SPLITS = ("dev", "regression", "held_out")


def validate_dataset_payload(payload: Dict[str, Any]) -> List[str]:
    """Validates dataset provenance, split isolation, and human-review honesty."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return ["Dataset payload must be a JSON object."]

    for field in REQUIRED_DATASET_METADATA:
        if field not in payload:
            errors.append(f"Missing required metadata field: '{field}'.")

    if not isinstance(payload.get("human_reviewed"), bool):
        errors.append("'human_reviewed' must be a boolean.")

    methodology = str(payload.get("annotation_methodology", "")).strip()
    if "ai_provisional" in methodology and payload.get("human_reviewed") is True:
        errors.append("Top-level 'human_reviewed' cannot be True for ai_provisional annotations.")

    splits = payload.get("splits")
    if not isinstance(splits, dict) or not splits:
        errors.append("'splits' must be a non-empty dictionary.")
        return errors

    seen_ids: Set[str] = set()
    split_keys_by_split: Dict[str, Set[str]] = {}

    for split_name, samples in splits.items():
        if split_name not in VALID_SPLITS:
            errors.append(f"Invalid split name '{split_name}'; expected one of {VALID_SPLITS}.")
            continue
        if not isinstance(samples, list):
            errors.append(f"Split '{split_name}' must be a list of samples.")
            continue

        keys_here: Set[str] = set()
        for idx, sample in enumerate(samples):
            if not isinstance(sample, dict):
                errors.append(f"{split_name}[{idx}] must be an object.")
                continue
            sample_id = str(sample.get("sample_id", "")).strip()
            split_key = str(sample.get("split_key", "")).strip()
            ann_source = str(sample.get("annotation_source", "")).strip()
            human_rev = sample.get("human_reviewed")

            if not sample_id:
                errors.append(f"{split_name}[{idx}] missing sample_id.")
            elif sample_id in seen_ids:
                errors.append(f"Duplicate sample_id '{sample_id}'.")
            else:
                seen_ids.add(sample_id)

            if not split_key:
                errors.append(f"{split_name}[{idx}] missing split_key.")
            else:
                keys_here.add(split_key)

            if not ann_source:
                errors.append(f"{split_name}[{idx}] missing annotation_source.")
            if not isinstance(human_rev, bool):
                errors.append(f"{split_name}[{idx}] 'human_reviewed' must be boolean.")
            elif ann_source == "ai_provisional" and human_rev is True:
                errors.append(
                    f"{split_name}[{idx}] ({sample_id}): ai_provisional cannot have human_reviewed=True."
                )
        split_keys_by_split[split_name] = keys_here

    split_names = list(split_keys_by_split.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = sorted(split_keys_by_split[s1] & split_keys_by_split[s2])
            if overlap:
                errors.append(
                    f"Split leakage detected between '{s1}' and '{s2}' on split_key(s): {overlap[:5]}"
                )
    return errors


def compute_lemma_overlap(dev_lemmas: Iterable[str], eval_lemmas: Iterable[str]) -> Dict[str, Any]:
    """Reports exact lemma overlap between development and evaluation sets."""
    dev_set = {str(x).strip() for x in dev_lemmas if str(x).strip()}
    eval_set = {str(x).strip() for x in eval_lemmas if str(x).strip()}
    overlap = sorted(dev_set & eval_set)
    return {
        "dev_unique_lemmas": len(dev_set),
        "eval_unique_lemmas": len(eval_set),
        "overlap_count": len(overlap),
        "overlapping_lemmas": overlap,
        "eval_overlap_ratio": (len(overlap) / len(eval_set)) if eval_set else 0.0,
    }
