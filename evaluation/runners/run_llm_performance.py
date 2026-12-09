"""F07 LLM Inference Performance Benchmark Runner (P1 — live runs BLOCKED without Ollama)."""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Sequence

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.metrics.reliability import compute_throughput, latency_summary


def parse_ollama_response_metrics(payload: Dict[str, Any], http_elapsed_ms: float) -> Dict[str, Any]:
    """Parses Ollama /api/chat response timing fields without estimating non-streaming TTFT."""
    def _num(key: str):
        val = payload.get(key)
        if val is None:
            return None
        try:
            f = float(val)
            return None if f < 0 else f
        except (TypeError, ValueError):
            return None

    prompt_count = _num("prompt_eval_count")
    prompt_ns = _num("prompt_eval_duration")
    eval_count = _num("eval_count")
    eval_ns = _num("eval_duration")
    load_ns = _num("load_duration")
    total_ns = _num("total_duration")

    return {
        "http_elapsed_ms": round(float(http_elapsed_ms), 2),
        "ollama_total_ms": round(total_ns / 1_000_000, 2) if total_ns is not None else None,
        "model_load_ms": round(load_ns / 1_000_000, 2) if load_ns is not None else None,
        "prompt_eval_count": int(prompt_count) if prompt_count is not None else None,
        "prompt_eval_ms": round(prompt_ns / 1_000_000, 2) if prompt_ns is not None else None,
        "prompt_tokens_per_sec": (
            compute_throughput(int(prompt_count), int(prompt_ns))
            if prompt_count is not None and prompt_ns is not None else None
        ),
        "eval_count": int(eval_count) if eval_count is not None else None,
        "eval_ms": round(eval_ns / 1_000_000, 2) if eval_ns is not None else None,
        "generation_tokens_per_sec": (
            compute_throughput(int(eval_count), int(eval_ns))
            if eval_count is not None and eval_ns is not None else None
        ),
        "ttft_ms": None,  # Explicitly unavailable for non-streaming /api/chat calls
    }


def summarize_llm_performance_runs(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Separates cold-start and warm runs and summarizes latency and throughput."""
    cold = [r for r in records if r.get("run_type") == "cold"]
    warm = [r for r in records if r.get("run_type", "warm") != "cold"]

    def _agg(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {"count": 0}
        latencies = [float(r["http_elapsed_ms"]) for r in subset if r.get("http_elapsed_ms") is not None]
        gen_tps = [float(r["generation_tokens_per_sec"]) for r in subset if r.get("generation_tokens_per_sec") is not None]
        prompt_tps = [float(r["prompt_tokens_per_sec"]) for r in subset if r.get("prompt_tokens_per_sec") is not None]
        valid_json = sum(1 for r in subset if r.get("valid_json"))
        return {
            "count": len(subset),
            "latency_summary_ms": latency_summary(latencies),
            "avg_prompt_tokens_per_sec": round(sum(prompt_tps) / len(prompt_tps), 2) if prompt_tps else None,
            "avg_generation_tokens_per_sec": round(sum(gen_tps) / len(gen_tps), 2) if gen_tps else None,
            "json_validity_rate": round(valid_json / len(subset), 4),
        }

    return {
        "total_runs": len(records),
        "cold_start": _agg(cold),
        "warm_runs": _agg(warm),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="F07 LLM Performance Runner (P1)")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3:4b")
    args = parser.parse_args()
    print(json.dumps({
        "task": "F07",
        "status": "BLOCKED",
        "ollama_url": args.ollama_url,
        "model": args.model,
        "reason": "Local Ollama runtime is not installed/running on this host; live LLM performance measurements are blocked.",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
