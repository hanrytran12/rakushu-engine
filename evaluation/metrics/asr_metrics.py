"""ASR Character Error Rate, Japanese normalization, and Real-Time Factor metrics."""
import re
import unicodedata
from typing import Any, Dict

JAPANESE_PUNCT_RE = re.compile(r"[。、！？.,!?;:「」『』（）()\[\]{}・…〜~\-\s]+")


def normalize_japanese_asr_text(text: str, strip_punctuation: bool = True) -> str:
    """Applies NFKC folding and explicit whitespace/punctuation normalization."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    if strip_punctuation:
        normalized = JAPANESE_PUNCT_RE.sub("", normalized)
    else:
        normalized = re.sub(r"\s+", "", normalized)
    return normalized


def _levenshtein_counts(ref: str, hyp: str):
    n, m = len(ref), len(hyp)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dele = dp[i - 1][j]
                ins = dp[i][j - 1]
                candidates = [
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                ]
                dp[i][j] = min(candidates, key=lambda x: x[0])
    return dp[n][m]


def character_error_rate(reference: str, hypothesis: str) -> Dict[str, Any]:
    """Computes character-level edit distance and CER."""
    ref = str(reference or "")
    hyp = str(hypothesis or "")
    edits, subs, dels, ins = _levenshtein_counts(ref, hyp)
    ref_len = len(ref)
    cer = (edits / ref_len) if ref_len > 0 else (0.0 if len(hyp) == 0 else 1.0)
    return {
        "cer": round(cer, 4),
        "edits": edits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_chars": ref_len,
        "hyp_chars": len(hyp),
    }


def compute_asr_metrics(
    reference: str,
    hypothesis: str,
    audio_duration_sec: float,
    inference_sec: float,
) -> Dict[str, Any]:
    """Computes raw CER, normalized CER, and Real-Time Factor (RTF)."""
    raw = character_error_rate(reference, hypothesis)
    norm_ref = normalize_japanese_asr_text(reference, strip_punctuation=True)
    norm_hyp = normalize_japanese_asr_text(hypothesis, strip_punctuation=True)
    norm = character_error_rate(norm_ref, norm_hyp)
    rtf = (inference_sec / audio_duration_sec) if audio_duration_sec > 0 else None
    return {
        "raw_cer": raw["cer"],
        "normalized_cer": norm["cer"],
        "raw_details": raw,
        "normalized_details": norm,
        "audio_duration_sec": round(audio_duration_sec, 4),
        "inference_sec": round(inference_sec, 4),
        "rtf": round(rtf, 4) if rtf is not None else None,
    }
