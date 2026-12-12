"""F02.3 Hierarchical Knowledge Matching Benchmark Runner."""
import json
import os
import sqlite3
import sys
from typing import Any, Dict, List, Sequence, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.metrics.classification import precision_recall_f1, span_prf1
from evaluation.reporting import (
    collect_environment_info,
    get_git_revision,
    write_benchmark_report,
)
from src.models import DictionaryEntry, SubtitleSegment
from src.services.knowledge_service import KnowledgeService
from src.services.nlp_service import NlpService

DATASET_PATH = os.path.join(ROOT_DIR, "evaluation", "datasets", "nlp_knowledge_rakushu_v1.json")
OUT_JSON = os.path.join(ROOT_DIR, "reports", "benchmarks", "knowledge_matching_v1.json")
OUT_MD = os.path.join(ROOT_DIR, "reports", "benchmarks", "knowledge_matching_v1.md")


def _attach_readonly_lookup_index(ks: KnowledgeService) -> None:
    """In-memory index mirroring KnowledgeService.lookup SQL semantics on unindexed staging_entries."""
    conn = sqlite3.connect(ks.db_path)
    rows = conn.execute(
        "SELECT rowid, term, reading, pos, meaning_vi, gloss_en FROM staging_entries ORDER BY rowid"
    ).fetchall()
    conn.close()

    exact_terms = {r[1] for r in rows}
    first_by_term: Dict[str, DictionaryEntry] = {}
    first_by_reading: Dict[str, DictionaryEntry] = {}
    for _, term, reading, pos, mvi, gloss_en in rows:
        if mvi and str(mvi).strip():
            entry = DictionaryEntry(
                term=term, reading=reading, pos=pos,
                meaning=str(mvi).strip(), gloss_en=gloss_en or "",
            )
            first_by_term.setdefault(term, entry)
            first_by_reading.setdefault(reading, entry)

    def fast_lookup(word: str):
        if not word or word in ks.exclude_terms:
            return None
        if word in ks.in_memory_cache:
            return ks.in_memory_cache[word]
        entry = first_by_term.get(word) if word in exact_terms else first_by_reading.get(word)
        if entry is not None:
            ks.in_memory_cache[word] = entry
        return entry

    ks.lookup = fast_lookup


def _spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _predict_dict_baseline(ks: KnowledgeService, tokens) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int]]]:
    matched_spans: List[Tuple[int, int, str]] = []
    oov_spans: List[Tuple[int, int]] = []
    for tok in tokens:
        if tok.pos in ["PUNCTUATION", "PARTICLE", "AUX_VERB"]:
            continue
        entry = ks.lookup(tok.surface) or ks.lookup(tok.lemma)
        if entry:
            matched_spans.append((tok.start_position, tok.end_position, "WORD"))
        elif not ks.is_rejected_oov(tok.surface) and not ks.is_rejected_oov(tok.lemma):
            oov_spans.append((tok.start_position, tok.end_position))
    return matched_spans, oov_spans


def _evaluate_split(samples: Sequence[Dict[str, Any]], nlp: NlpService, ks: KnowledgeService, mode: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    all_pred_untyped: List[Tuple[int, int]] = []
    all_gold_untyped: List[Tuple[int, int]] = []
    all_pred_typed: List[Tuple[int, int, str]] = []
    all_gold_typed: List[Tuple[int, int, str]] = []
    all_pred_oov: List[Tuple[int, int]] = []
    all_gold_oov: List[Tuple[int, int]] = []

    type_aligned_total = 0
    type_aligned_correct = 0
    exact_sentence_matches = 0
    overlapping_errors = 0
    total_pred_units = 0
    failures: List[Dict[str, Any]] = []

    for s in samples:
        tokens = nlp.tokenize(SubtitleSegment(text=s["text"]))
        if mode == "hierarchical":
            units, oov_toks = ks.match_hierarchical(tokens, s["text"])
            pred_typed = [
                (tokens[u.start_token_idx].start_position, tokens[u.end_token_idx].end_position, u.unit_type)
                for u in units
            ]
            pred_oov = [(t.start_position, t.end_position) for t in oov_toks]
        else:
            pred_typed, pred_oov = _predict_dict_baseline(ks, tokens)

        gold_typed = [
            (item["start"], item["end"], item["unit_type"])
            for item in s["expected_knowledge"]
            if item["unit_type"] != "OOV"
        ]
        gold_oov = [
            (item["start"], item["end"])
            for item in s["expected_knowledge"]
            if item["unit_type"] == "OOV"
        ]

        all_pred_typed.extend(pred_typed)
        all_gold_typed.extend(gold_typed)
        all_pred_untyped.extend((a, b) for a, b, _ in pred_typed)
        all_gold_untyped.extend((a, b) for a, b, _ in gold_typed)
        all_pred_oov.extend(pred_oov)
        all_gold_oov.extend(gold_oov)

        gold_by_span = {(a, b): ut for a, b, ut in gold_typed}
        for a, b, ut in pred_typed:
            total_pred_units += 1
            if (a, b) in gold_by_span:
                type_aligned_total += 1
                if gold_by_span[(a, b)] == ut:
                    type_aligned_correct += 1
                else:
                    overlapping_errors += 1
            else:
                # Partial overlap with a multi-token gold span (e.g. shredded grammar/phrase)
                if any(_spans_overlap((a, b), (ga, gb)) and (a, b) != (ga, gb) for ga, gb, _ in gold_typed):
                    overlapping_errors += 1

        gold_full = sorted(gold_typed + [(a, b, "OOV") for a, b in gold_oov])
        pred_full = sorted(pred_typed + [(a, b, "OOV") for a, b in pred_oov])
        if gold_full == pred_full:
            exact_sentence_matches += 1
        elif len(failures) < 12:
            failures.append({
                "sample_id": s["sample_id"],
                "category": s["category"],
                "text": s["text"],
                "notes": s.get("notes", ""),
                "gold": [f"{s['text'][a:b]}[{ut}]" for a, b, ut in gold_full],
                "predicted": [f"{s['text'][a:b]}[{ut}]" for a, b, ut in pred_full],
            })

    span_res = span_prf1(all_pred_untyped, all_gold_untyped)
    typed_res = span_prf1(all_pred_typed, all_gold_typed)
    oov_res = span_prf1(all_pred_oov, all_gold_oov)
    unmatched_rate = round(typed_res["fn"] / len(all_gold_typed), 4) if all_gold_typed else 0.0
    overlap_err_rate = round(overlapping_errors / total_pred_units, 4) if total_pred_units else 0.0

    summary = {
        "sentence_count": len(samples),
        "span_untyped_prf1": {k: round(v, 4) if isinstance(v, float) else v for k, v in span_res.items()},
        "span_typed_prf1": {k: round(v, 4) if isinstance(v, float) else v for k, v in typed_res.items()},
        "knowledge_type_accuracy_aligned": (
            round(type_aligned_correct / type_aligned_total, 4) if type_aligned_total else 0.0
        ),
        "exact_match_rate": round(exact_sentence_matches / len(samples), 4) if samples else 0.0,
        "unmatched_knowledge_rate": unmatched_rate,
        "overlapping_match_error_rate": overlap_err_rate,
        "oov_detection_prf1": {k: round(v, 4) if isinstance(v, float) else v for k, v in oov_res.items()},
    }
    return summary, failures


def main() -> int:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    nlp = NlpService()
    ks = KnowledgeService(exclude_terms=set())
    _attach_readonly_lookup_index(ks)

    results: Dict[str, Any] = {}
    all_failures: List[Dict[str, Any]] = []
    for split_name, samples in data["splits"].items():
        hier_res, hier_fails = _evaluate_split(samples, nlp, ks, mode="hierarchical")
        dict_res, _ = _evaluate_split(samples, nlp, ks, mode="dictionary_only")
        results[split_name] = {
            "hierarchical_matcher": hier_res,
            "dictionary_only_baseline": dict_res,
        }
        if split_name in ("held_out", "regression"):
            for item in hier_fails:
                if len(all_failures) < 12:
                    all_failures.append({"split": split_name, "earliest_stage": "KNOWLEDGE_MATCHING", **item})

    report = {
        "code_revision": get_git_revision(),
        "dataset_version": data["version"],
        "dataset_size": {k: len(v) for k, v in data["splits"].items()},
        "annotation_status": {"source": data["annotation_methodology"], "human_reviewed": data["human_reviewed"]},
        "model_id": "HierarchicalKnowledgeMatcher + data/jmdict_1000_staging.db",
        "runtime_config": {
            "db_path": "data/jmdict_1000_staging.db",
            "exclude_terms": [],
            "max_span_tokens": 8,
            "priority_order": ["GRAMMAR", "PHRASE", "COMPOUND_WORD", "WORD"],
        },
        "environment": collect_environment_info(),
        "metric_definitions": {
            "span_typed_prf1": "Exact character-span AND unit_type (GRAMMAR/PHRASE/COMPOUND_WORD/WORD) P/R/F1.",
            "knowledge_type_accuracy_aligned": "Layer classification accuracy conditioned on aligned character spans.",
            "exact_match_rate": "Fraction of sentences whose predicted knowledge + OOV spans match gold 100%.",
            "unmatched_knowledge_rate": "Gold knowledge items missed by the matcher (FN / total gold knowledge items).",
            "overlapping_match_error_rate": "Predicted units partially overlapping or mis-layered against multi-token gold spans.",
            "oov_detection_prf1": "Character-span P/R/F1 of OOV tokens against gold OOV labels.",
        },
        "results": results,
        "failure_cases": all_failures,
        "known_limitations": [
            "Gold spans are AI-authored provisional annotations pending human linguistic verification.",
            "HierarchicalKnowledgeMatcher concatenates surface tokens only (no lemma-normalized inflection matching for grammar/phrases/compounds).",
            "Tokenization adjacent-NOUN merging can alter single-token boundaries before matching runs.",
        ],
        "reproduction_commands": [
            "python scripts/build_benchmark_datasets.py",
            "python evaluation/runners/run_knowledge_benchmark.py",
        ],
    }

    write_benchmark_report(report, OUT_JSON, OUT_MD, "F02.3 Hierarchical Knowledge Matching Benchmark (v1)")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
