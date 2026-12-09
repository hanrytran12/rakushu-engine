"""F06 ASR Quality and Inference Benchmark Runner (P1 — live multi-model runs DEFERRED)."""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.metrics.asr_metrics import compute_asr_metrics


def evaluate_asr_predictions(
    samples: Sequence[Dict[str, Any]],
    model_size: str = "tiny",
    compute_type: str = "int8",
    device: str = "cpu",
    beam_size: int = 5,
    vad_filter: bool = True,
    model_load_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregates CER and RTF across pre-computed or live ASR hypotheses."""
    per_sample: List[Dict[str, Any]] = []
    for item in samples:
        metrics = compute_asr_metrics(
            reference=item.get("reference_text", ""),
            hypothesis=item.get("hypothesis_text", ""),
            audio_duration_sec=float(item.get("audio_duration_sec", 0.0)),
            inference_sec=float(item.get("inference_sec", 0.0)),
        )
        per_sample.append({"sample_id": item.get("sample_id", ""), **metrics})

    count = len(per_sample)
    avg_raw_cer = sum(r["raw_cer"] for r in per_sample) / count if count else 0.0
    avg_norm_cer = sum(r["normalized_cer"] for r in per_sample) / count if count else 0.0
    total_audio = sum(r["audio_duration_sec"] for r in per_sample)
    total_infer = sum(r["inference_sec"] for r in per_sample)
    overall_rtf = (total_infer / total_audio) if total_audio > 0 else None

    return {
        "config": {
            "model_size": model_size,
            "compute_type": compute_type,
            "device": device,
            "beam_size": beam_size,
            "vad_filter": vad_filter,
        },
        "sample_count": count,
        "model_load_sec": round(model_load_sec, 4) if model_load_sec is not None else None,
        "avg_raw_cer": round(avg_raw_cer, 4),
        "avg_normalized_cer": round(avg_norm_cer, 4),
        "total_audio_duration_sec": round(total_audio, 4),
        "total_inference_sec": round(total_infer, 4),
        "overall_rtf": round(overall_rtf, 4) if overall_rtf is not None else None,
        "per_sample": per_sample,
    }


def run_live_asr_sample(
    audio_path: str,
    reference_text: str,
    model_size: str = "tiny",
    compute_type: str = "int8",
    device: str = "cpu",
    beam_size: int = 5,
    vad_filter: bool = True,
) -> Dict[str, Any]:
    """Measures cold-start model load, audio extraction, and warm ASR transcription separately."""
    from faster_whisper import WhisperModel
    from src.services.asr_service import AsrService

    asr = AsrService(model_size=model_size, auto_inspect=False)
    t_extract0 = time.perf_counter()
    wav_path = asr.extract_audio(audio_path)
    extract_sec = time.perf_counter() - t_extract0

    t_load0 = time.perf_counter()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    load_sec = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    segments, info = model.transcribe(
        wav_path, language="ja", beam_size=beam_size, vad_filter=vad_filter, word_timestamps=True
    )
    hypothesis = "".join(seg.text.strip() for seg in segments).strip()
    infer_sec = time.perf_counter() - t_inf0
    duration = float(getattr(info, "duration", 0.0) or asr._get_audio_duration(wav_path))

    return {
        "audio_path": audio_path,
        "extract_sec": round(extract_sec, 4),
        "model_load_sec": round(load_sec, 4),
        **evaluate_asr_predictions(
            [{
                "sample_id": os.path.basename(audio_path),
                "reference_text": reference_text,
                "hypothesis_text": hypothesis,
                "audio_duration_sec": duration,
                "inference_sec": infer_sec,
            }],
            model_size=model_size,
            compute_type=compute_type,
            device=device,
            beam_size=beam_size,
            vad_filter=vad_filter,
            model_load_sec=load_sec,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="F06 ASR Benchmark Runner (P1)")
    parser.add_argument("--status-only", action="store_true", help="Print deferred status without downloading models")
    args = parser.parse_args()
    print(json.dumps({
        "task": "F06",
        "status": "DEFERRED",
        "reason": "P1 optional ASR multi-model benchmark deferred to preserve P0 priority and avoid large Whisper/corpus downloads.",
    }, indent=2))
    return 0 if args.status_only or True else 0


if __name__ == "__main__":
    raise SystemExit(main())
