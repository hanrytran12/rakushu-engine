"""Freezes code revision, database checksum, dataset checksums, and runtime configuration."""
import hashlib
import json
import os
import sqlite3
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.reporting import collect_environment_info, get_git_revision

OUT_PATH = os.path.join(ROOT_DIR, "evaluation", "configs", "frozen_v1.json")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    staging_db = os.path.join(ROOT_DIR, "data", "jmdict_1000_staging.db")
    dict_db = os.path.join(ROOT_DIR, "data", "dictionary.db")
    ginza_db = os.path.join(ROOT_DIR, "data", "ginza_reference.db")

    db_info = {}
    if os.path.exists(staging_db):
        conn = sqlite3.connect(staging_db)
        cur = conn.cursor()
        counts = {}
        for tbl in ("staging_entries", "grammar", "phrases", "compound_words", "oov_candidates"):
            counts[tbl] = cur.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
        conn.close()
        db_info["jmdict_1000_staging.db"] = {"sha256": _sha256(staging_db), "row_counts": counts}
    if os.path.exists(dict_db):
        db_info["dictionary.db"] = {"sha256": _sha256(dict_db)}
    if os.path.exists(ginza_db):
        db_info["ginza_reference.db"] = {"sha256": _sha256(ginza_db)}

    datasets_dir = os.path.join(ROOT_DIR, "evaluation", "datasets")
    dataset_checksums = {}
    if os.path.isdir(datasets_dir):
        for fname in sorted(os.listdir(datasets_dir)):
            if fname.endswith(".json"):
                dataset_checksums[fname] = _sha256(os.path.join(datasets_dir, fname))

    frozen = {
        "config_version": "frozen_v1",
        "code_revision": get_git_revision(),
        "environment": collect_environment_info(),
        "databases": db_info,
        "datasets": dataset_checksums,
        "knowledge_config": {
            "default_db": "data/jmdict_1000_staging.db",
            "benchmark_exclude_terms": [],
            "runtime_default_exclude_terms": ["ポッドキャスト", "若者言葉"],
            "candidate_limit": 5,
        },
        "llm_runtime_config": {
            "status": "NO_LOCAL_RUNTIME",
            "default_local_llm_url": "http://localhost:11434",
            "default_local_llm_model": "qwen3:4b",
            "temperature": 0.3,
            "num_ctx": 4096,
            "long_prompt_num_ctx": 8192,
            "long_prompt_threshold_chars": 8000,
            "chunk_max_sentences": 4,
            "chunk_prompt_payload_max_chars": 7000,
            "max_retries": 3,
            "candidate_repair_max_attempts": 1,
            "adaptive_max_split_depth": 4,
            "adaptive_max_batch_calls": 16,
        },
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(frozen, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
