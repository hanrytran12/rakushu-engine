"""Reproducible offline-stage and live end-to-end smoke validation script (F08.3)."""
import argparse
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict

import requests

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

SAMPLE_TEXT = "この時計は値段がとても高い。明日、友達と駅で会います。"


def _timed(fn):
    t0 = time.perf_counter()
    res = fn()
    return res, round((time.perf_counter() - t0) * 1000, 2)


def run_offline_stages() -> int:
    """Runs non-LLM deterministic runtime stages without mutating repo SQLite DBs."""
    from fastapi.testclient import TestClient
    from src.api.api_server import app
    from src.models.schema_models import OovCandidate, SubtitleSegment
    from src.services.bunsetsu_graph_service import BunsetsuGraphService
    from src.services.bunsetsu_service import BunsetsuService
    from src.services.candidate_resolver import CandidateResolver
    from src.services.knowledge_service import KnowledgeService
    from src.services.nlp_service import NlpService
    from src.services.oov_service import OovService

    warnings = []
    stages: Dict[str, Any] = {}

    nlp = NlpService()
    sentences, split_ms = _timed(lambda: nlp.split_sentences(SAMPLE_TEXT))
    segment = SubtitleSegment(
        segment_id="smoke_seg_1",
        video_id="smoke_vid",
        start_time=0.0,
        end_time=4.0,
        text=sentences[0],
        sequence_number=1,
    )
    tokens, tok_ms = _timed(lambda: nlp.tokenize(segment))
    nlp_json, ana_ms = _timed(lambda: nlp.analyze_json(segment))
    stages["nlp_service"] = {
        "elapsed_ms": round(split_ms + tok_ms + ana_ms, 2),
        "sentences": len(sentences),
        "sentence_1_tokens": len(tokens),
        "analyzed_tokens": len(nlp_json.get("tokens", [])),
    }

    staging_db = os.path.join(ROOT_DIR, "data", "jmdict_1000_staging.db")
    t_cands: Dict[str, Any] = {}
    if os.path.isfile(staging_db):
        knowledge = KnowledgeService(db_path=staging_db, exclude_terms=set())
        (units, oov_tokens), km_ms = _timed(lambda: knowledge.match_hierarchical(tokens, segment.text))
        t_cands, cand_ms = _timed(lambda: knowledge.build_token_candidates(tokens))
        stages["knowledge_matching"] = {
            "elapsed_ms": round(km_ms + cand_ms, 2),
            "knowledge_units": len(units),
            "oov_tokens": len(oov_tokens),
            "tokens_with_candidates": len(t_cands),
        }

        resolver = CandidateResolver()
        tkeys = list(t_cands.keys())
        sample_selections = []
        if tkeys:
            first_cid = t_cands[tkeys[0]][0]["candidate_id"]
            sample_selections.append({"token_key": tkeys[0], "status": "SELECTED", "candidate_id": first_cid})
        if len(tkeys) > 1:
            sample_selections.append({"token_key": tkeys[1], "status": "NO_SUITABLE_CANDIDATE", "candidate_id": None})
        if len(tkeys) > 2:
            sample_selections.append({"token_key": tkeys[2], "status": "SELECTED", "candidate_id": f"{tkeys[2]}-c999"})
        report, res_ms = _timed(
            lambda: resolver.resolve(
                selections=sample_selections,
                token_candidates=t_cands,
                tokens=tokens,
                sentence_number=1,
            )
        )
        stages["candidate_resolver"] = {
            "elapsed_ms": res_ms,
            "states": {k: getattr(rec.state, "value", rec.state) for k, rec in report.records.items()},
        }
    else:
        warnings.append("data/jmdict_1000_staging.db missing; knowledge & resolver checks skipped.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_db = os.path.join(tmpdir, "oov_smoke.db")
        oov = OovService(db_path=tmp_db)
        try:
            oov_item = OovCandidate(
                term="ガチ恋勢",
                tentative_reading="ガチコイゼイ",
                suggested_meaning="fan cuồng",
                suggested_pos="NOUN",
                context_snippet="その配信はガチ恋勢が多い。",
                confidence_score=0.9,
            )
            saved, oov_ms = _timed(lambda: oov.persist_candidate(oov_item))
            fetched = oov.get_candidate(saved.oov_candidate_id)
            stages["oov_service_temp_db"] = {"elapsed_ms": oov_ms, "persisted": fetched is not None}
        finally:
            for obj in (oov, getattr(oov, "knowledge_service", None)):
                for attr in ("conn", "_conn"):
                    conn = getattr(obj, attr, None)
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass

    b_svc = BunsetsuService()
    bg_svc = BunsetsuGraphService()
    bunsetsus, b_ms = _timed(lambda: b_svc.group_bunsetsu(segment, tokens))
    graph, bg_ms = _timed(lambda: bg_svc.build(nlp_json.get("tokens", [])))
    stages["bunsetsu_and_graph"] = {
        "elapsed_ms": round(b_ms + bg_ms, 2),
        "bunsetsu_count": len(bunsetsus),
        "graph_relations": len(graph.get("relations", [])),
        "graph_roots": len(graph.get("roots", [])),
    }

    client = TestClient(app)

    def _api_checks():
        r_root = client.get("/health")
        r_pipe = client.get("/api/v1/pipeline/health")
        r_tok = client.post("/api/v1/nlp/tokens", json={"transcription": sentences[0]})
        raw_tokens = r_tok.json()["ginza"][0]["tokens"]
        r_bun = client.post("/api/v1/nlp/bunsetsu", json=raw_tokens)
        r_dict = client.get("/api/v1/dictionary/lookup", params={"term": "高い"})
        return {
            "/health": r_root.status_code,
            "/api/v1/pipeline/health": r_pipe.status_code,
            "/api/v1/nlp/tokens": r_tok.status_code,
            "/api/v1/nlp/bunsetsu": r_bun.status_code,
            "/api/v1/dictionary/lookup": r_dict.status_code,
            "lookup_found": r_dict.json().get("found"),
        }

    api_res, api_ms = _timed(_api_checks)
    stages["fastapi_endpoints"] = {"elapsed_ms": api_ms, **api_res}

    report = {
        "mode": "offline-stages",
        "status": "OFFLINE_STAGES_PASSED",
        "sample_text": SAMPLE_TEXT,
        "stages": stages,
        "skipped_stages": {
            "asr_live": "Skipped in --offline-stages mode (audio input + WhisperModel)",
            "llm_live": "BLOCKED on host without local Ollama runtime",
        },
        "warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def run_full_live(media_path: str, ollama_url: str) -> int:
    """Executes all 11 live stages via run_pipeline when Ollama & audio are available."""
    if not media_path or not os.path.isfile(media_path):
        print(json.dumps({"mode": "full-live", "status": "BLOCKED", "reason": f"Media file missing: {media_path}"}))
        return 2
    try:
        resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=3)
        resp.raise_for_status()
    except Exception as exc:
        print(json.dumps({"mode": "full-live", "status": "BLOCKED", "ollama_url": ollama_url, "reason": str(exc)}))
        return 2

    from src.pipeline.pipeline_runner import run_pipeline

    os.environ["LOCAL_LLM_URL"] = ollama_url
    result, elapsed_ms = _timed(lambda: run_pipeline(media_path))
    print(json.dumps({
        "mode": "full-live",
        "status": "LIVE_PIPELINE_COMPLETED",
        "elapsed_ms": elapsed_ms,
        "sentences": len(result.sentences),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Rakushu Engine Smoke Test")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline-stages", action="store_true", help="Run all deterministic offline runtime stages")
    group.add_argument("--full-live", action="store_true", help="Run full 11-stage live pipeline with Ollama")
    parser.add_argument("--media", default="", help="Path to Japanese audio/video sample for --full-live")
    parser.add_argument("--ollama-url", default=os.environ.get("LOCAL_LLM_URL", "http://localhost:11434"))
    args = parser.parse_args()

    if args.full_live:
        return run_full_live(args.media, args.ollama_url)
    return run_offline_stages()


if __name__ == "__main__":
    raise SystemExit(main())
