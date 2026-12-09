# Design Document — Rakushu Engine NLP & LLM Validation Sprint (Approach 1)

## 1. Intent & Why
Strengthen Rakushu Engine (`d:\Clone\rakushu-ai-service`) as an empirically evaluated Japanese NLP and LLM processing engine for an AI Engineer portfolio and application (deadline 2026-12-15). This is an incremental audit, hardening, benchmarking, and documentation sprint — not a rewrite.

## 2. Approach Selected
**Approach 1: Offline-First Full Sprint + Reproducible Live-LLM Runners**.
- Execute and verify all deterministic and offline benchmarks with real code and real data now.
- Implement complete, reproducible 1-command Ollama live runners for LLM benchmarks (F03 B–E, F04.5 live, F05 live A–D, F07, F08.3 full smoke), explicitly reporting live-LLM runs as `BLOCKED` while no local Ollama runtime is installed.
- Keep F06 (ASR multi-model benchmark) `DEFERRED` to prioritize P0 work while providing tested CER/RTF metrics and runner infrastructure.

## 3. Scope, Constraints & Non-Goals
- **Verified Environment**: Windows 11, Python 3.11.9, ~16 GB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM). Installed: `fastapi`, `uvicorn`, `faster-whisper 1.2.1`, `ctranslate2 4.8.2`, `spacy 3.7.5`, `ginza 5.2.0` (`ja_ginza`), `Janome 0.5.0`, `SudachiPy 0.6.11`, `httpx`, `requests`, `pydantic`, `ffmpeg`.
- **No Local LLM Runtime**: Ollama is uninstalled and `http://127.0.0.1:11434` is unreachable. Never fabricate live-LLM metrics from mocks.
- **Knowledge DB**: Default runtime DB `data/jmdict_1000_staging.db` (`190,053` `staging_entries`, `1,410` `grammar`, `10,979` `phrases`, `10,596` `compound_words`; SHA-256 recorded in `evaluation/configs/frozen_v1.json`). Must remain immutable across tests and benchmarks.
- **Backward Compatibility**: Preserve all API routes, SSE event types and wire payloads (`src/utils/stream_utils.py::build_sentence_payload`), and existing public method signatures/return types. Keep Rakushu Engine scoped purely as the language-processing engine (never duplicate Rakushu API workflows).
- **Non-Goals**: VLM/multimodal, chatbot, vector RAG, autonomous agents, fine-tuning/LoRA, SRS, question banks, microservice rewrite, or modifying external Rakushu API repositories.
- **Git Rules**: Isolate work on branch `feat/nlp-llm-validation-sprint`. Never push, merge, or alter remote settings.

## 4. Subsystem Specifications

### F01 — Audit & Evaluation Foundation (`evaluation/`)
- `evaluation/schemas.py`: Validate dataset metadata (`dataset_id`, `version`, `source`, `license`, `annotation_methodology`, `human_reviewed`, `splits`, `known_limitations`), enforce disjoint `split_key` across `dev` / `regression` / `held_out`, reject `human_reviewed=True` for `ai_provisional` annotations, and compute lemma overlap.
- `evaluation/metrics/classification.py`: Precision/Recall/F1, span P/R/F1, classification accuracy, strict vs conditional WSD metrics (never dropping missing/invalid/unresolved/wrong-abstention cases from strict denominators).
- `evaluation/metrics/alignment.py`: Character-offset token alignment (never index-based), documented UD/GiNZA/Janome -> Rakushu coarse POS mapping, aligned vs end-to-end POS/lemma/reading accuracy, sentence boundary F1, GiNZA-only UAS/LAS.
- `evaluation/metrics/asr_metrics.py`: Explicit Japanese ASR normalization policy (NFKC, whitespace strip, documented punctuation removal) + Raw CER, Normalized CER, and RTF.
- `evaluation/metrics/reliability.py`: Strict sentence completion, missing/duplicate/identity preservation, JSON validity, recovery rates, call counts, P50/P95 latency, prompt/gen throughput.
- `evaluation/metrics/failure_taxonomy.py`: Categorize failures by earliest causal pipeline stage.
- `evaluation/reporting.py`: Emit JSON + Markdown reports enforcing all 12 F09.1 headers (`code_revision`, `dataset_version`, `dataset_size`, `annotation_status`, `model_id`, `runtime_config`, `environment`, `metric_definitions`, `results`, `failure_cases`, `known_limitations`, `reproduction_commands`).

### F02 — Japanese NLP & Knowledge Matching Benchmark
- **Dataset F02-A (`evaluation/datasets/nlp_ud_gsd_v1.json`)**: 60-sentence subset (20 `dev`, 40 `held_out`) from `UniversalDependencies/UD_Japanese-GSD` (`CC BY-SA 4.0`).
- **Dataset F02-B (`evaluation/datasets/nlp_knowledge_rakushu_v1.json`)**: 64 curated sentences covering all 14 linguistic categories (`dev` / `regression` / `held_out`), cross-checked against `data/jmdict_1000_staging.db`, labeled `ai_provisional`, `human_reviewed: false`.
- **Runners**:
  - `evaluation/runners/run_nlp_benchmark.py`: Compares `ginza_raw`, `rakushu_ginza`, `janome_raw`, `rakushu_janome` using character-offset alignment; reports GiNZA-only UAS/LAS on UD GSD.
  - `evaluation/runners/run_knowledge_benchmark.py`: Compares `HierarchicalKnowledgeMatcher` vs `Dictionary-Only` baseline on `jmdict_1000_staging.db` (`exclude_terms=set()`).

### F03 — Contextual WSD Benchmark
- **Dataset (`evaluation/datasets/wsd_benchmark_v1.json`)**: 64 ambiguous occurrences aligned to real `KnowledgeService.build_token_candidates` outputs on `jmdict_1000_staging.db`, split `dev` / `regression` / `held_out` with reported lemma overlap, including ~15–20% candidate-missing cases, repeated surfaces, POS/reading shifts, idioms, and genuinely ambiguous cases.
- **Ablation Configurations (`evaluation/runners/run_wsd_benchmark.py`)**:
  - `A`: Dictionary First Sense (executed offline).
  - `B`: LLM-only free-form Vietnamese meaning (live `BLOCKED`; exports grading rubric sheet; no naive string match).
  - `C`: LLM + Candidates without linguistic metadata (live `BLOCKED`, forced-choice prompt).
  - `D`: LLM + Candidates + Linguistic Context (`lemma`, `reading`, `token_pos`, `context_before`/`context_after`, live `BLOCKED`, forced-choice prompt).
  - `E`: Full Hardened Pipeline (F04 abstention prompt + `CandidateResolver` + bounded targeted repair, live `BLOCKED`).
- Candidate Coverage / Recall is always computed before selection evaluation.

### F04 — Candidate Abstention & Hallucination Mitigation
- **Models (`src/models/candidate_resolution.py`)**: `CandidateResolutionState` (`VALID`, `INVALID_CANDIDATE`, `NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, `UNRESOLVED`), `TokenResolutionRecord`, `SentenceResolutionReport`.
- **Resolver (`src/services/candidate_resolver.py`)**: Strict sentence/key/surface/candidate_id/token_id ownership validation; conflicting duplicate `token_key` rejection; abstention support (including single-candidate explicit abstention while preserving `test_15` auto-resolve on omission); occurrence-safe `legacy_meanings` (never emit `surface` alias when repeated occurrences disagree or are non-`VALID`); server-owned meanings only.
- **Prompt & Repair (`src/services/llm_service.py`)**: Abstention-capable JSON prompt; `resolve_token_selections_detailed(...)`; bounded `repair_token_selections(...)` gated by `LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS` (default `1`, never retries `NO_SUITABLE_CANDIDATE`/`AMBIGUOUS`, preserves prior `VALID` records); remove silent first-dictionary fallback on sentence translation failure.
- **Pipeline Parity (`src/pipeline/candidate_resolution_helper.py`, `pipeline_runner.py`, `pipeline_streamer.py`)**: Unified candidate resolution and occurrence-safe meaning application (with `execute_with_heartbeat` in streamer); preserve SSE wire payload unchanged; separate missing-sense from OOV without auto-persisting LLM guesses to dictionary DB.

### F05 — Adaptive Translation Reliability Hardening & Benchmark
- Fix `_translate_chunk_adaptive` early return after `collapse_groups` so missing non-collapse sentences still recover.
- Add configurable bounds `LLM_ADAPTIVE_MAX_SPLIT_DEPTH` (default `4`) and `LLM_ADAPTIVE_MAX_BATCH_CALLS` (default `16`) per chunk, plus `last_chunk_metrics` telemetry.
- Dataset (`evaluation/datasets/translation_reliability_v1.json`) and runner (`evaluation/runners/run_translation_reliability.py`) exercising 10 deterministic fault-injection scenarios (`FAULT_INJECTION`) separately from live A–D (`BLOCKED`).

### F06 & F07 (P1)
- `evaluation/runners/run_asr_benchmark.py` (metrics tested; live Whisper run `DEFERRED`).
- `evaluation/runners/run_llm_performance.py` (Ollama metadata metrics tested on mock responses; live run `BLOCKED`).

### F08 & F09
- Isolate DB-mutating & live-model tests in `tests/test-*.py`, add fast unit/regression suites (`tests/test_evaluation_metrics.py`, `tests/test_dataset_integrity.py`, `tests/test_candidate_resolution.py`, `tests/test_translation_fault_injection.py`, `tests/test_pipeline_parity.py`), `scripts/run_fast_tests.py`, `scripts/run_live_smoke_test.py`, `requirements.txt`, `.env.example`, `.github/workflows/ci.yml`.
- Generate `reports/benchmarks/*.{json,md}`, `reports/validation/human-review-queue.md`, update `README.md`, create `docs/engineering-notes.md`, `docs/portfolio-evidence.md`, and `docs/nlp-llm-validation-report.md` (sections A–J + Merge Readiness).
