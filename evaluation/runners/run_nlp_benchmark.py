"""F02.2 Japanese NLP Benchmark Runner: GiNZA vs Rakushu GiNZA vs Janome."""
import json
import os
import re
import sys
from typing import Any, Dict, List, Sequence

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.metrics.alignment import (
    JANOME_TO_RAKUSHU_POS,
    UD_TO_RAKUSHU_POS,
    align_tokens_by_offsets,
    dependency_uas_las,
    evaluate_token_predictions,
    sentence_boundary_f1,
)
from evaluation.reporting import (
    collect_environment_info,
    get_git_revision,
    write_benchmark_report,
)
from src.models import SubtitleSegment
from src.services.nlp_service import NlpService

UD_PATH = os.path.join(ROOT_DIR, "evaluation", "datasets", "nlp_ud_gsd_v1.json")
RAKUSHU_PATH = os.path.join(ROOT_DIR, "evaluation", "datasets", "nlp_knowledge_rakushu_v1.json")
OUT_JSON = os.path.join(ROOT_DIR, "reports", "benchmarks", "nlp_evaluation_v1.json")
OUT_MD = os.path.join(ROOT_DIR, "reports", "benchmarks", "nlp_evaluation_v1.md")


def _kata_fold(reading: str) -> str:
    """Folds katakana long-vowel mark for transparent pronunciation vs orthography comparison."""
    s = str(reading or "").strip()
    return re.sub(r"([オコソトノホモヨロゴゾドボポウクスツヌフムユルグズヅブプ])ー", r"\1ウ", s)


def _predict_ginza_raw(nlp: NlpService, text: str) -> List[Dict[str, Any]]:
    import ginza
    doc = nlp._get_ginza_doc(text)
    out: List[Dict[str, Any]] = []
    for t in doc:
        lemma = t.lemma_ if t.lemma_ != "*" else t.text
        out.append({
            "id": t.i + 1,
            "surface": t.text,
            "start": t.idx,
            "end": t.idx + len(t.text),
            "pos": UD_TO_RAKUSHU_POS.get(t.pos_, "OTHER"),
            "lemma": lemma,
            "reading": ginza.reading_form(t, True) or "",
            "head": 0 if str(t.dep_).upper() == "ROOT" else t.head.i + 1,
            "deprel": t.dep_,
        })
    return out


def _predict_rakushu_ginza(nlp: NlpService, text: str) -> List[Dict[str, Any]]:
    toks = nlp._tokenize_ginza(SubtitleSegment(text=text))
    return [
        {
            "id": i,
            "surface": t.surface,
            "start": t.start_position,
            "end": t.end_position,
            "pos": t.pos,
            "lemma": t.lemma,
            "reading": t.reading or "",
        }
        for i, t in enumerate(toks, start=1)
    ]


def _predict_janome_raw(text: str) -> List[Dict[str, Any]]:
    from janome.tokenizer import Tokenizer as JanomeTokenizer
    tok = _predict_janome_raw._tok
    if tok is None:
        tok = JanomeTokenizer()
        _predict_janome_raw._tok = tok
    out: List[Dict[str, Any]] = []
    pos = 0
    for idx, item in enumerate(tok.tokenize(text), start=1):
        surf = item.surface
        start = text.find(surf, pos)
        start = pos if start == -1 else start
        end = start + len(surf)
        pos = end
        main_pos = item.part_of_speech.split(",")[0]
        out.append({
            "id": idx,
            "surface": surf,
            "start": start,
            "end": end,
            "pos": JANOME_TO_RAKUSHU_POS.get(main_pos, "OTHER"),
            "lemma": item.base_form if item.base_form != "*" else surf,
            "reading": item.reading if item.reading != "*" else "",
        })
    return out


_predict_janome_raw._tok = None


def _predict_rakushu_janome(nlp: NlpService, text: str) -> List[Dict[str, Any]]:
    toks = nlp._tokenize_janome(SubtitleSegment(text=text))
    return [
        {
            "id": i,
            "surface": t.surface,
            "start": t.start_position,
            "end": t.end_position,
            "pos": t.pos,
            "lemma": t.lemma,
            "reading": t.reading or "",
        }
        for i, t in enumerate(toks, start=1)
    ]


def _eval_token_mode(samples: Sequence[Dict[str, Any]], predictor, include_dep: bool = False) -> Dict[str, Any]:
    total_pred = total_ref = total_aligned = 0
    pos_ok = lemma_ok = read_exact_ok = read_folded_ok = read_ref_pairs = read_ref_all = 0
    uas_ok = las_ok = 0

    for s in samples:
        ref = [
            {
                "id": t["id"],
                "surface": t["surface"],
                "start": t["start"],
                "end": t["end"],
                "pos": t["rakushu_pos"],
                "lemma": t["lemma"],
                "reading": t.get("reading", ""),
                "head": t["head"],
                "deprel": t["deprel"],
            }
            for t in s["tokens"]
        ]
        pred = predictor(s["text"])
        aligned = align_tokens_by_offsets(pred, ref)
        pairs = aligned["aligned_pairs"]

        total_pred += len(pred)
        total_ref += len(ref)
        total_aligned += len(pairs)

        pos_ok += sum(1 for p, r in pairs if p["pos"] == r["pos"])
        lemma_ok += sum(1 for p, r in pairs if p["lemma"] == r["lemma"])
        read_ref_all += sum(1 for r in ref if r.get("reading"))
        for p, r in pairs:
            if r.get("reading"):
                read_ref_pairs += 1
                if p.get("reading", "") == r["reading"]:
                    read_exact_ok += 1
                if _kata_fold(p.get("reading", "")) == _kata_fold(r["reading"]):
                    read_folded_ok += 1
        if include_dep:
            dep = dependency_uas_las(pred, ref)
            uas_ok += round(dep["uas"] * len(ref))
            las_ok += round(dep["las"] * len(ref))

    prec = (total_aligned / total_pred) if total_pred else 0.0
    rec = (total_aligned / total_ref) if total_ref else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "sentence_count": len(samples),
        "pred_tokens": total_pred,
        "ref_tokens": total_ref,
        "aligned_tokens": total_aligned,
        "token_boundary_precision": round(prec, 4),
        "token_boundary_recall": round(rec, 4),
        "token_boundary_f1": round(f1, 4),
        "pos_accuracy_aligned": round(pos_ok / total_aligned, 4) if total_aligned else 0.0,
        "pos_accuracy_end_to_end": round(pos_ok / total_ref, 4) if total_ref else 0.0,
        "lemma_accuracy_aligned": round(lemma_ok / total_aligned, 4) if total_aligned else 0.0,
        "lemma_accuracy_end_to_end": round(lemma_ok / total_ref, 4) if total_ref else 0.0,
        "reading_accuracy_aligned_exact": round(read_exact_ok / read_ref_pairs, 4) if read_ref_pairs else None,
        "reading_accuracy_aligned_folded": round(read_folded_ok / read_ref_pairs, 4) if read_ref_pairs else None,
        "uas": round(uas_ok / total_ref, 4) if include_dep and total_ref else None,
        "las": round(las_ok / total_ref, 4) if include_dep and total_ref else None,
    }


def main() -> int:
    with open(UD_PATH, "r", encoding="utf-8") as f:
        ud_data = json.load(f)
    with open(RAKUSHU_PATH, "r", encoding="utf-8") as f:
        rk_data = json.load(f)

    nlp = NlpService()
    ud_splits = ud_data["splits"]
    modes = {
        "ginza_raw": (lambda txt: _predict_ginza_raw(nlp, txt), True),
        "rakushu_ginza_merged": (lambda txt: _predict_rakushu_ginza(nlp, txt), False),
        "janome_raw": (_predict_janome_raw, False),
        "rakushu_janome_merged": (lambda txt: _predict_rakushu_janome(nlp, txt), False),
    }

    ud_results: Dict[str, Any] = {}
    for split_name in ("dev", "held_out"):
        samples = ud_splits[split_name]
        ud_results[split_name] = {
            mode_name: _eval_token_mode(samples, fn, include_dep=inc_dep)
            for mode_name, (fn, inc_dep) in modes.items()
        }

    # Sentence segmentation evaluation across all splits of nlp_knowledge_rakushu_v1
    seg_results: Dict[str, Any] = {}
    failure_cases: List[Dict[str, Any]] = []
    for split_name, samples in rk_data["splits"].items():
        tp_sum = fp_sum = fn_sum = 0
        for s in samples:
            pred_sents = nlp.split_sentences(s["text"])
            res = sentence_boundary_f1(pred_sents, s["sentences"], s["text"])
            tp_sum += res["tp"]
            fp_sum += res["fp"]
            fn_sum += res["fn"]
            if res["f1"] < 1.0 and len(failure_cases) < 6:
                failure_cases.append({
                    "sample_id": s["sample_id"],
                    "stage": "SEGMENTATION",
                    "text": s["text"],
                    "expected_sentences": s["sentences"],
                    "predicted_sentences": pred_sents,
                })
        prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
        rec = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        seg_results[split_name] = {
            "sample_count": len(samples),
            "tp": tp_sum,
            "fp": fp_sum,
            "fn": fn_sum,
            "sentence_boundary_precision": round(prec, 4),
            "sentence_boundary_recall": round(rec, 4),
            "sentence_boundary_f1": round(f1, 4),
        }

    # Collect representative tokenization/POS/merge failure cases on UD held_out
    for s in ud_splits["held_out"]:
        ref = [
            {"id": t["id"], "surface": t["surface"], "start": t["start"], "end": t["end"],
             "pos": t["rakushu_pos"], "lemma": t["lemma"], "reading": t.get("reading", "")}
            for t in s["tokens"]
        ]
        pred_raw = _predict_ginza_raw(nlp, s["text"])
        pred_rk = _predict_rakushu_ginza(nlp, s["text"])
        raw_ev = evaluate_token_predictions(pred_raw, ref)
        rk_ev = evaluate_token_predictions(pred_rk, ref)
        if rk_ev["boundary_f1"] < raw_ev["boundary_f1"] and len(failure_cases) < 12:
            failure_cases.append({
                "sample_id": s["sample_id"],
                "stage": "TOKENIZATION",
                "reason": "Adjacent NOUN merging collapses UD Short Unit Word boundaries",
                "text": s["text"],
                "raw_boundary_f1": round(raw_ev["boundary_f1"], 4),
                "rakushu_merged_boundary_f1": round(rk_ev["boundary_f1"], 4),
            })
        aligned = align_tokens_by_offsets(pred_raw, ref)["aligned_pairs"]
        pos_diffs = [
            {"surface": r["surface"], "ref_pos": r["pos"], "pred_pos": p["pos"], "upos": r.get("pos")}
            for p, r in aligned if p["pos"] != r["pos"]
        ]
        if pos_diffs and len(failure_cases) < 15:
            failure_cases.append({
                "sample_id": s["sample_id"],
                "stage": "POS_LEMMA",
                "text": s["text"],
                "pos_mismatches": pos_diffs[:3],
            })

    report = {
        "code_revision": get_git_revision(),
        "dataset_version": {
            "nlp_ud_gsd_v1": ud_data["version"],
            "nlp_knowledge_rakushu_v1": rk_data["version"],
        },
        "dataset_size": {
            "ud_gsd_dev": len(ud_splits["dev"]),
            "ud_gsd_held_out": len(ud_splits["held_out"]),
            "rakushu_sentence_splits": {k: len(v) for k, v in rk_data["splits"].items()},
        },
        "annotation_status": {
            "nlp_ud_gsd_v1": {"source": "external_ud_treebank", "human_reviewed": True, "license": ud_data["license"]},
            "nlp_knowledge_rakushu_v1": {"source": "ai_provisional", "human_reviewed": False},
        },
        "model_id": "spacy:ja_ginza-5.2.0 + Janome-0.5.0",
        "runtime_config": {
            "ud_eval_modes": ["ginza_raw", "rakushu_ginza_merged", "janome_raw", "rakushu_janome_merged"],
            "alignment": "character_offset_exact_span",
            "janome_dependency_parsing": "NOT_SUPPORTED_EXCLUDED",
        },
        "environment": collect_environment_info(),
        "metric_definitions": {
            "token_boundary_f1": "Exact (start_char, end_char) token span F1 against UD Japanese GSD.",
            "pos_accuracy_aligned": "Normalized Rakushu coarse POS accuracy conditioned on aligned character spans.",
            "pos_accuracy_end_to_end": "Tokens matching BOTH character span and coarse POS divided by total reference tokens.",
            "reading_accuracy_aligned_exact": "Exact katakana match vs UD UnidicInfo[4] pronunciation on aligned tokens.",
            "reading_accuracy_aligned_folded": "Katakana match after folding long vowel marks (e.g. ー -> ウ) to separate spelling convention from reading errors.",
            "uas_las": "Unlabeled/Labeled Attachment Score computed for GiNZA only via character-offset head alignment; null for Janome.",
            "sentence_boundary_f1": "Character-span F1 of NlpService.split_sentences on nlp_knowledge_rakushu_v1.",
        },
        "results": {
            "ud_gsd_tokenization_and_pos": ud_results,
            "rakushu_sentence_segmentation": seg_results,
        },
        "failure_cases": failure_cases,
        "known_limitations": [
            "ja_ginza uses UD GSD / Sudachi short-unit tokenization while NlpService deliberately merges adjacent NOUN tokens.",
            "Janome IPA-based dic segmentation differs systematically from UD GSD SUW on verb/aux boundaries and compound nouns.",
            "Janome does not provide dependency trees, so UAS/LAS is reported strictly for GiNZA.",
            "UD UnidicInfo[4] records phonological pronunciation rather than orthographic kana reading.",
        ],
        "reproduction_commands": [
            "python scripts/prepare_ud_gsd_subset.py",
            "python evaluation/runners/run_nlp_benchmark.py",
        ],
    }

    write_benchmark_report(report, OUT_JSON, OUT_MD, "F02 Japanese NLP Evaluation Report (v1)")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
