"""Character-offset token alignment and POS normalization for Japanese NLP evaluation."""
from typing import Any, Dict, List, Sequence, Tuple
from evaluation.metrics.classification import precision_recall_f1

# Mirrors NlpService.GINZA_POS_MAP + explicit handling of remaining UD UPOS tags.
UD_TO_RAKUSHU_POS: Dict[str, str] = {
    "NOUN": "NOUN",
    "PROPN": "NOUN",
    "VERB": "VERB",
    "ADJ": "ADJECTIVE",
    "ADP": "PARTICLE",
    "SCONJ": "PARTICLE",
    "AUX": "AUX_VERB",
    "PUNCT": "PUNCTUATION",
    "INTJ": "INTERJECTION",
    "ADV": "ADVERB",
    "CCONJ": "CONJUNCTION",
    "DET": "DETERMINER",
    "PRON": "OTHER",
    "NUM": "OTHER",
    "PART": "OTHER",
    "SYM": "OTHER",
    "X": "OTHER",
}

# Mirrors NlpService.JANOME_POS_MAP + fallback to OTHER.
JANOME_TO_RAKUSHU_POS: Dict[str, str] = {
    "名詞": "NOUN",
    "動詞": "VERB",
    "形容詞": "ADJECTIVE",
    "助詞": "PARTICLE",
    "助動詞": "AUX_VERB",
    "記号": "PUNCTUATION",
    "感動詞": "INTERJECTION",
    "副詞": "ADVERB",
    "接続詞": "CONJUNCTION",
    "連体詞": "OTHER",
    "接頭詞": "OTHER",
    "フィラー": "OTHER",
    "その他": "OTHER",
}


def align_tokens_by_offsets(
    pred_tokens: Sequence[Dict[str, Any]],
    ref_tokens: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aligns predicted and reference tokens strictly by character offset spans."""
    pred_by_span = {(int(t["start"]), int(t["end"])): t for t in pred_tokens}
    ref_by_span = {(int(t["start"]), int(t["end"])): t for t in ref_tokens}

    aligned_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    unmatched_pred: List[Dict[str, Any]] = []
    unmatched_ref: List[Dict[str, Any]] = []

    for span, p_tok in pred_by_span.items():
        if span in ref_by_span:
            aligned_pairs.append((p_tok, ref_by_span[span]))
        else:
            unmatched_pred.append(p_tok)

    for span, r_tok in ref_by_span.items():
        if span not in pred_by_span:
            unmatched_ref.append(r_tok)

    prf = precision_recall_f1(
        tp=len(aligned_pairs),
        fp=len(unmatched_pred),
        fn=len(unmatched_ref),
    )
    return {
        **prf,
        "aligned_pairs": aligned_pairs,
        "unmatched_pred": unmatched_pred,
        "unmatched_ref": unmatched_ref,
    }


def evaluate_token_predictions(
    pred_tokens: Sequence[Dict[str, Any]],
    ref_tokens: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluates boundary, POS, lemma, and reading metrics (aligned-only and end-to-end)."""
    alignment = align_tokens_by_offsets(pred_tokens, ref_tokens)
    pairs = alignment["aligned_pairs"]
    aligned_count = len(pairs)
    ref_count = len(ref_tokens)

    pos_correct = sum(1 for p, r in pairs if p.get("pos") == r.get("pos"))
    lemma_correct = sum(1 for p, r in pairs if p.get("lemma") == r.get("lemma"))

    reading_pairs = [(p, r) for p, r in pairs if r.get("reading")]
    reading_correct = sum(
        1 for p, r in reading_pairs
        if str(p.get("reading", "")).strip() == str(r.get("reading", "")).strip()
    )
    ref_with_reading = sum(1 for r in ref_tokens if r.get("reading"))

    return {
        "pred_token_count": len(pred_tokens),
        "ref_token_count": ref_count,
        "boundary_precision": alignment["precision"],
        "boundary_recall": alignment["recall"],
        "boundary_f1": alignment["f1"],
        "aligned_count": aligned_count,
        "pos_accuracy_aligned": (pos_correct / aligned_count) if aligned_count else 0.0,
        "pos_accuracy_end_to_end": (pos_correct / ref_count) if ref_count else 0.0,
        "lemma_accuracy_aligned": (lemma_correct / aligned_count) if aligned_count else 0.0,
        "lemma_accuracy_end_to_end": (lemma_correct / ref_count) if ref_count else 0.0,
        "reading_accuracy_aligned": (
            (reading_correct / len(reading_pairs)) if reading_pairs else None
        ),
        "reading_accuracy_end_to_end": (
            (reading_correct / ref_with_reading) if ref_with_reading else None
        ),
    }


def _sentence_spans(sentences: Sequence[str], source_text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for sent in sentences:
        clean = str(sent).strip()
        if not clean:
            continue
        idx = source_text.find(clean, cursor)
        if idx == -1:
            idx = cursor
        spans.append((idx, idx + len(clean)))
        cursor = idx + len(clean)
    return spans


def sentence_boundary_f1(
    pred_sentences: Sequence[str],
    ref_sentences: Sequence[str],
    source_text: str,
) -> Dict[str, float]:
    """Computes character-span precision, recall, and F1 for sentence segmentation."""
    pred_spans = set(_sentence_spans(pred_sentences, source_text))
    ref_spans = set(_sentence_spans(ref_sentences, source_text))
    tp = len(pred_spans & ref_spans)
    fp = len(pred_spans - ref_spans)
    fn = len(ref_spans - pred_spans)
    return precision_recall_f1(tp, fp, fn)


def dependency_uas_las(
    pred_tokens: Sequence[Dict[str, Any]],
    ref_tokens: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Computes UAS and LAS for GiNZA dependency parsing using character-offset head alignment."""
    alignment = align_tokens_by_offsets(pred_tokens, ref_tokens)
    pred_span_by_id = {t["id"]: (int(t["start"]), int(t["end"])) for t in pred_tokens}
    ref_span_by_id = {t["id"]: (int(t["start"]), int(t["end"])) for t in ref_tokens}

    total_ref = len(ref_tokens)
    if total_ref == 0:
        return {"uas": 0.0, "las": 0.0, "aligned_tokens": 0, "total_ref_tokens": 0}

    uas_ok = 0
    las_ok = 0
    for p_tok, r_tok in alignment["aligned_pairs"]:
        p_head = p_tok.get("head", 0)
        r_head = r_tok.get("head", 0)
        p_head_span = (0, 0) if p_head == 0 else pred_span_by_id.get(p_head)
        r_head_span = (0, 0) if r_head == 0 else ref_span_by_id.get(r_head)
        if p_head_span is not None and p_head_span == r_head_span:
            uas_ok += 1
            p_rel = str(p_tok.get("deprel", "")).split(":")[0].lower()
            r_rel = str(r_tok.get("deprel", "")).split(":")[0].lower()
            if p_rel == r_rel:
                las_ok += 1

    return {
        "uas": uas_ok / total_ref,
        "las": las_ok / total_ref,
        "aligned_tokens": len(alignment["aligned_pairs"]),
        "total_ref_tokens": total_ref,
    }
