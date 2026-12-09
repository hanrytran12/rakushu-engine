# Rakushu Engine — NLP & LLM Validation Sprint Completion Report

- **Repository / Branch**: `rakushu-engine` (`feat/nlp-llm-validation-sprint`, base `main` @ `2f9b6f0`)
- **Report Date**: `2026-12-10`
- **Frozen Config Snapshot**: [`evaluation/configs/frozen_v1.json`](../evaluation/configs/frozen_v1.json)
- **Baseline Staging DB SHA-256**: `1d500ba459be13c869b1c6d4a62dc70286b8bf777a8e807e030d52c008d4c1f4` (unchanged end-to-end)
- **Merge Readiness**: **`CONDITIONALLY_READY_FOR_MERGE`**

---

## A. Executive Summary

### 1. Initial Repository State
At sprint kickoff, Rakushu Engine exposed a working FastAPI + Faster-Whisper + GiNZA/Janome + SQLite + Ollama-compatible JSON pipeline (`src/api/`, `src/pipeline/`, `src/services/`), accompanied by 9 ad-hoc `tests/test-*.py` scripts containing no formal benchmark datasets, no character-offset NLP metrics, no WSD ground truth or abstention model, mixed mock/live tests that mutated `data/jmdict_1000_staging.db` in one case (`test_06_internal_dictionary_api`), and a missing local Ollama runtime on the validation laptop.

### 2. Confirmed Audit Issues
1. **Forced-choice candidate prompt & silent fallback (`src/services/llm_service.py`)**: LLM prompts forced candidate selection even when no dictionary candidate matched context, and sentence-level fallback silently returned `cands[0]["meaning"]` if selection lookup failed.
2. **Collapse early-return bug (`_translate_chunk_adaptive`)**: When repeated-translation collapse recovery left a sentence unresolved, an early `return parsed` stranded sibling non-collapsed missing sentences in the same batch without retry or split recovery.
3. **Unbounded recovery / latency defaults**: `_translate_chunk_adaptive` had no explicit max split-depth or batch-call cap; `LLM_TIMEOUT` defaults to `3600.0` s; `pipeline_streamer.py` hardcodes `timeout=500` s on backend OOV sync; `_ginza_doc_cache` has no eviction.
4. **Pipeline runner vs streamer inconsistency**: `pipeline_streamer.py` calls `analyze_json`, persists to `pipeline_output_store`, and syncs OOVs to `BACKEND_API_URL`, whereas `pipeline_runner.py` returns `PipelineResult` directly; `BunsetsuService` loads a duplicate `spacy.load("ja_ginza")` instance; `LlmOovValidator` is unused in both main pipelines.
5. **Upstream NLP & SQLite dictionary cascades**: `NlpService` adjacent-NOUN merging improves compound grouping (`新宿駅`) but reduces UD GSD Short-Unit-Word boundary F1 and triggers compound false-OOVs (`いつもお世話`, `佐藤さん`). GiNZA tags `浅く` in `"腕の傷が浅くて安心した。"` as `VERB`, dropping all 9 `浅い` adjective candidates. `staging_entries` (`190,053` rows) lacks indexes on `(term, reading)` and contains untranslated English glosses (`狭い -> narrow`, `読む -> recite`) and single narrow glosses (`古い -> mòn mỏi`, `暗い -> tối tăm`).

### 3. Implemented Improvements
- **Evaluation Infrastructure (`F01`, `F02`)**: Built reusable `evaluation/` schemas, metrics (`classification`, `alignment`, `asr_metrics`, `reliability`, `failure_taxonomy`), provenance-tracked datasets (`nlp_ud_gsd_v1`, `nlp_knowledge_rakushu_v1`, `wsd_benchmark_v1`, `translation_reliability_v1`), frozen config snapshots, and reproducible CLI runners generating validated JSON + Markdown reports.
- **Candidate Resolution, Abstention & Parity (`F04`)**: Added `CandidateResolutionState` (`VALID`, `INVALID_CANDIDATE`, `NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, `UNRESOLVED`), `CandidateResolver`, shared runner/streamer helper `candidate_resolution_helper.py`, repeated-surface bleed prevention (`build_legacy_meanings`), abstention-aware prompts, and bounded 1-shot candidate repair (`LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS=1`) without altering FastAPI paths or SSE `sentence_processed` wire payloads.
- **Adaptive Recovery Hardening & Fault Injection (`F05`)**: Fixed `_translate_chunk_adaptive` collapse early exit, enforced `LLM_ADAPTIVE_MAX_SPLIT_DEPTH=4` and `LLM_ADAPTIVE_MAX_BATCH_CALLS=16`, and added a 10-scenario deterministic fault-injection suite.
- **Reproducibility & Test Hygiene (`F08`)**: Isolated live Whisper/Ollama tests behind `RAKUSHU_RUN_LIVE_TESTS=1`, isolated `test_06_internal_dictionary_api` from `data/*.db`, added `scripts/run_fast_tests.py`, `scripts/run_live_smoke_test.py`, `requirements.txt`, `.env.example`, and `.github/workflows/ci.yml`.

### 4. Evaluation Scope & Honest Execution Boundary
Because the user confirmed Ollama is uninstalled on the validation host (`http://localhost:11434` connection refused), **all deterministic/offline P0 benchmarks, fault injections, adversarial validation simulations, API/service smoke stages, and unit regression suites executed locally**, while **all live Ollama LLM experiments (`F03 B–E`, `F04.5` live delta, `F05` live `A–D`, `F07`, and `--full-live` 11-stage smoke) remain `BLOCKED`**, **multi-model ASR (`F06`) is `DEFERRED`**, and **remote GitHub Actions CI is `NOT_RUN`**.

### 5. Major Findings
- **GiNZA vs Janome (`n=40` held-out UD GSD)**: Raw GiNZA outperforms Janome across tokenization (`0.9625` vs `0.9219`), aligned POS (`0.9857` vs `0.8049`), and end-to-end POS (`0.9360` vs `0.7315`), while Rakushu's adjacent-NOUN merge drops GiNZA token boundary F1 to `0.8933`.
- **Hierarchical Matcher vs Dictionary-Only (`n=34` held-out AI-provisional)**: Hierarchical longest-match improves typed span F1 (`0.8367` vs `0.8097`), doubles sentence exact match (`0.2647` vs `0.1176`), and cuts overlap errors (`0.0846` vs `0.1429`).
- **WSD Coverage vs Naive Baseline (`n=64`, `0` dev/held-out lemma overlap)**: Top-5 dictionary coverage is `1.0000` on answerable occurrences, yet first-sense heuristic `Config A` scores only `0.5833` held-out end-to-end WSD accuracy with `1.0000` missing-sense false acceptance (`8/8` wrong accepts).
- **Deterministic `F04` & `F05` Mechanics**: `CandidateResolver` guarantees `accepted_invalid_candidate_rate = 0.0`, drives simulated missing-sense false acceptance `1.0000 -> 0.0000`, and recovers `7/10` repairable faults (`17.07 ms` avg overhead). Fixed adaptive recovery raises 10-scenario fault-injection sentence completion from `0.4333` (`B`) / `0.6333` (`C`) to `0.8917` (`D`) at `116` vs `30`/`39` mock LLM calls.

### 6. Remaining Limitations
Live Ollama model quality/throughput evaluation, multi-model ASR WER/CER profiling, and human linguistic review of `31` queued benchmark/dictionary/translation items remain open blockers before final production release certification.

---

## B. Feature Completion Matrix (`F01`–`F09`)

| ID | Priority | Status | Implementation Summary | Relevant Source Files | Tests Executed | Actual Verification Evidence | Remaining Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **F01** | P0 | **`VERIFIED`** | Full repo audit, evaluation framework (`schemas`, `metrics`, `reporting`), split leakage checks, test isolation, `frozen_v1.json`. | `evaluation/schemas.py`, `evaluation/reporting.py`, `evaluation/metrics/*.py`, `evaluation/configs/frozen_v1.json` | `tests/test_evaluation_metrics.py` (7), `tests/test_dataset_integrity.py` (6), `tests/test_benchmark_runners.py` (5) | All 18 evaluation framework & report tests pass; `run_fast_tests.py` zero failures; `jmdict_1000_staging.db` SHA-256 immutable. | Rakushu-authored datasets use AI-provisional labels (`human_reviewed=false`). |
| **F02** | P0 | **`VERIFIED`** | Prepared UD GSD subset (`60` sents) + Rakushu corpus (`64` sents), character-offset alignment, normalized POS map, GiNZA vs Janome + UAS/LAS, Hierarchical vs Dict-Only benchmark. | `scripts/prepare_ud_gsd_subset.py`, `scripts/build_benchmark_datasets.py`, `evaluation/metrics/alignment.py`, `evaluation/runners/run_nlp_benchmark.py`, `run_knowledge_benchmark.py` | `tests/test_evaluation_metrics.py`, `tests/test-hierarchical-matching.py` (5), `tests/test_benchmark_runners.py` | Generated & validated `reports/benchmarks/nlp_evaluation_v1.json` and `knowledge_matching_v1.json` with exact dev/reg/held-out results. | Surface-only hierarchical matching misses inflected grammar; adjacent-NOUN merge trades SUW boundary F1 for compounds. |
| **F03** | P0 | **`PARTIAL`** | Built `wsd_benchmark_v1` (`64` occurrences, `0` dev/held-out lemma overlap), measured candidate coverage (`1.0000`) & offline `Config A` baseline (`A_dictionary_first_sense`), implemented live runners for `B`–`E`. | `evaluation/datasets/wsd_benchmark_v1.json`, `evaluation/runners/run_wsd_benchmark.py` | `tests/test_dataset_integrity.py`, `tests/test_benchmark_runners.py` | `reports/benchmarks/wsd_ablation_v1.json` proves `1.0000` coverage & `0.5833` held-out Config A end-to-end WSD accuracy. | **Live LLM `Configs B–E` are `BLOCKED`** (no Ollama runtime on host). |
| **F04** | P0 | **`PARTIAL`** | Implemented `CandidateResolutionState`, `CandidateResolver`, runner/streamer parity, surface-bleed guard, abstention prompts, `repair_token_selections`, and 21-scenario adversarial simulation (`run_candidate_validation.py`). | `src/models/candidate_resolution.py`, `src/services/candidate_resolver.py`, `src/pipeline/candidate_resolution_helper.py`, `src/services/llm_service.py`, `pipeline_runner.py`, `pipeline_streamer.py`, `evaluation/runners/run_candidate_validation.py` | `tests/test_candidate_resolution.py` (9), `tests/test_pipeline_parity.py` (1), `tests/test-pipeline.py` (12/14 pass, 2 live skipped) | 10 unit/parity tests pass; deterministic simulation passes (`accepted_invalid=0.0`, `false_acceptance: 1.0->0.0`, repair rate `0.70`). | **Live pre/post F04 LLM calibration delta is `BLOCKED`** without Ollama. |
| **F05** | P0 | **`PARTIAL`** | Prepared `translation_reliability_v1` (`6` transcripts), fixed collapse-recovery early return, enforced `LLM_ADAPTIVE_MAX_SPLIT_DEPTH=4` & `LLM_ADAPTIVE_MAX_BATCH_CALLS=16`, executed 10-scenario fault injection across `B`/`C`/`D`. | `src/services/llm_service.py`, `evaluation/datasets/translation_reliability_v1.json`, `evaluation/metrics/reliability.py`, `evaluation/runners/run_translation_reliability.py` | `tests/test_translation_fault_injection.py` (10), `tests/test_benchmark_runners.py` | All 10 fault-injection unit tests pass; `translation_reliability_v1.json` quantifies B (`0.4333`), C (`0.6333`), D (`0.8917`) completion vs call cost. | **Live `Configs A–D` are `BLOCKED`** (no Ollama); semantic `chrF`/`SacreBLEU` unmeasured pending human VI references. |
| **F06** | P1 | **`DEFERRED`** | Implemented CER/RTF metrics (`character_error_rate`, `normalize_japanese_asr_text`, `compute_asr_metrics`) and `run_asr_benchmark.py` (`evaluate_asr_predictions`, `run_live_asr_sample`), unit-tested without downloading Whisper/corpora. | `evaluation/metrics/asr_metrics.py`, `evaluation/runners/run_asr_benchmark.py`, `src/services/asr_service.py` | `tests/test_evaluation_metrics.py`, `tests/test_benchmark_runners.py` | CER/RTF math verified on synthetic hypotheses; CLI `--status-only` returns explicit `DEFERRED` JSON; no empty P1 report emitted. | **Multi-model ASR execution deferred** to prioritize P0 reliability & avoid large corpus/model downloads. |
| **F07** | P1 | **`BLOCKED`** | Implemented Ollama response metric parser (`parse_ollama_response_metrics`, `ttft_ms=None`) & cold/warm summarizer (`summarize_llm_performance_runs`), unit-tested against synthetic payloads. | `evaluation/runners/run_llm_performance.py`, `evaluation/metrics/reliability.py` | `tests/test_benchmark_runners.py` | Parser & cold/warm aggregator unit tests pass; runner returns explicit `BLOCKED` status; no empty P1 report emitted. | **Live Ollama inference throughput/latency runs blocked** because Ollama is not installed/running. |
| **F08** | P0 | **`PARTIAL`** | Separated fast deterministic tests from live tests (`RAKUSHU_RUN_LIVE_TESTS=0`), fixed API/DB isolation, added `requirements.txt`, `.env.example`, `.github/workflows/ci.yml`, and `scripts/run_live_smoke_test.py`. | `scripts/run_fast_tests.py`, `scripts/run_live_smoke_test.py`, `requirements.txt`, `.env.example`, `.github/workflows/ci.yml`, `tests/*.py` | Full `scripts/run_fast_tests.py` (`15` files, `139` run, `134` passed, `5` skipped, `0` failed, `0` errors) + `run_live_smoke_test.py --offline-stages` | Fast suite & offline smoke stages (NLP, Knowledge, Resolver, OOV temp DB, Bunsetsu+Graph, 5 FastAPI `200 OK` endpoints) pass cleanly. | **Full 11-stage live pipeline smoke (`--full-live`) `BLOCKED`** without Ollama; **remote CI `NOT_RUN`** until authorized push. |
| **F09** | P0 | **`VERIFIED`** | Generated all 5 P0 JSON/MD benchmark reports, created `human-review-queue.md` (`31` items, `0` reviewed), updated `README.md` (fixed dead links), authored `engineering-notes.md` (26 concepts), `portfolio-evidence.md`, and this report. | `reports/benchmarks/*_v1.{json,md}`, `reports/validation/human-review-queue.md`, `README.md`, `docs/engineering-notes.md`, `docs/portfolio-evidence.md`, `docs/nlp-llm-validation-report.md` | `tests/test_benchmark_runners.py` | All 5 P0 reports pass `validate_report_dict` (12 headers); no fabricated metrics or empty P1 reports. | `human-review-queue.md` still requires human linguist sign-off (`0/31` reviewed). |

---

## C. NLP Evaluation (`F02`)

### Datasets & Annotation Status
- **`nlp_ud_gsd_v1`** (`60` sentences: `dev=20` [`440` tokens], `held_out=40` [`812` tokens]): Derived from Universal Dependencies `UD_Japanese-GSD` (`CC BY-SA 4.0`, **`human_reviewed=true`**).
- **`nlp_knowledge_rakushu_v1`** (`64` sentences across `14` Japanese linguistic categories: `dev=20`, `regression=10`, `held_out=34`): AI-authored provisional spans cross-checked against `data/jmdict_1000_staging.db` (**`human_reviewed=false`**).

### Tokenization, POS, Lemma, Reading & Dependency Parsing (`nlp_ud_gsd_v1` — Held-Out `n=40`)

| System / Mode | Token Precision | Token Recall | Token Boundary F1 | Aligned POS Acc | End-to-End POS Acc | Aligned Lemma Acc | Exact Reading Acc | Folded Reading Acc (`ー`->`ウ`) | UAS | LAS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ginza_raw` | `0.9759` | `0.9495` | **`0.9625`** | **`0.9857`** | **`0.9360`** | `0.8288` | `0.8011` | `0.8412` | **`0.8571`** | **`0.8411`** |
| `rakushu_ginza_merged` | `0.9341` | `0.8559` | `0.8933` | `0.9468` | `0.8103` | `0.8259` | `0.8138` | `0.8491` | `null` | `null` |
| `janome_raw` | `0.9354` | `0.9089` | `0.9219` | `0.8049` | `0.7315` | **`0.8347`** | `0.7654` | `0.8000` | `null` | `null` |
| `rakushu_janome_merged` | `0.8889` | `0.7586` | `0.8186` | `0.8295` | `0.6293` | `0.8133` | **`0.8190`** | **`0.8519`** | `null` | `null` |

*Dev split (`n=20`) consistency check*: `ginza_raw` F1 `0.9340` (aligned POS `0.9950`, UAS `0.8205`, LAS `0.8068`), `rakushu_ginza_merged` F1 `0.8495`, `janome_raw` F1 `0.9078`, `rakushu_janome_merged` F1 `0.7537`. Janome dependency parsing (`UAS`/`LAS`) is reported as `null` (unsupported).

### Sentence Segmentation (`NlpService.split_sentences` on `nlp_knowledge_rakushu_v1`)
- **Dev (`n=20`)**: Precision `1.0000`, Recall `1.0000`, F1 `1.0000` (`tp=22`).
- **Regression (`n=10`)**: Precision `1.0000`, Recall `1.0000`, F1 `1.0000` (`tp=12`).
- **Held-Out (`n=34`)**: Precision `0.9474`, Recall `0.9730`, F1 **`0.9600`** (`tp=36, fp=2, fn=1`).

### Hierarchical Knowledge Matching vs Dictionary-Only (`nlp_knowledge_rakushu_v1` — AI-Provisional)

| Split | Strategy | Untyped Span F1 | Typed Span F1 | Aligned Type Acc | Exact Match Rate | Unmatched Knowledge Rate | Overlap Error Rate | OOV F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` (`20`) | **Hierarchical Matcher** | `0.8613` | `0.8613` | `1.0000` | `0.4500` | `0.0781` | `0.0548` | `0.0000` |
| `dev` (`20`) | Dictionary-Only | `0.7887` | `0.7746` | `0.9818` | `0.2000` | `0.1406` | `0.1667` | `0.0000` |
| `regression` (`10`) | **Hierarchical Matcher** | `0.7812` | `0.7188` | `0.9565` | `0.3000` | `0.3030` | `0.1935` | `0.2857` |
| `regression` (`10`) | Dictionary-Only | `0.8125` | `0.7812` | `0.9583` | `0.3000` | `0.2424` | `0.1935` | `0.2857` |
| **`held_out` (`34`)** | **Hierarchical Matcher** | **`0.8606`** | **`0.8367`** | **`0.9804`** | **`0.2647`** | **`0.1322`** | **`0.0846`** | `0.0000` |
| `held_out` (`34`) | Dictionary-Only | `0.8259` | `0.8097` | `0.9787` | `0.1176` | `0.1736` | `0.1429` | `0.0000` |

### Representative Failures (Earliest Causal Stage)
- **`SEGMENTATION`** (`rakushu_nlp_034`): `"すみません、駅はどこですか。"` split at greeting comma into `["すみません。", "駅はどこですか。"]`.
- **`TOKENIZATION`** (`ud_gsd_held_out_04` & `rakushu_nlp_023`): Adjacent-NOUN merging reduces `ud_gsd_held_out_04` token F1 (`0.8800 -> 0.6957`) and merges `いつも` + `お` + `世話` into `いつもお世話` (`OOV`), directly lowering regression matcher F1 vs dictionary-only (`0.7188` vs `0.7812`).
- **`POS_LEMMA` -> `CANDIDATE_GEN` Cascade** (`audit_asaku_verb`): In `"腕の傷が浅くて安心した。"`, GiNZA tags `浅く` as `VERB`, causing `_candidate_pos_matches` to discard all `9` `浅い` adjective entries cleanly before the LLM ever sees them.
- **`KNOWLEDGE_MATCHING`** (`rakushu_nlp_022`): `"約束を破るわけにはいきませんでした。"` fails surface-only grammar matching and splits across `約束を破る[PHRASE]`, `わけにはいきません[PHRASE]`, and `でした[GRAMMAR]`.

---

## D. Word Sense Disambiguation & Candidate Validation (`F03` & `F04`)

### WSD Dataset & Candidate Coverage (`wsd_benchmark_v1`, AI-Provisional)
- **Split sizes**: `dev=20` (`16` answerable, `3` missing-sense, `1` ambiguous), `regression=8` (`6` answerable, `1` missing, `1` ambiguous), `held_out=36` (`32` answerable, `4` missing-sense).
- **Lemma leakage check**: `dev_unique_lemmas=13`, `held_out_unique_lemmas=29`, **`overlap_count=0` (`eval_overlap_ratio=0.0`)**.
- **Top-5 Candidate Coverage (Answerable `n=54`)**: **`1.0000`** (`16/16` dev, `6/6` reg, `32/32` held-out).

### WSD Ablation Results (`wsd_ablation_v1.json`)

| Configuration | Execution Mode | Eval Subset | Strict Answerable Acc | Conditional Acc (Gold Present) | End-to-End WSD Acc | Raw / Accepted Invalid Rate | Abstention Rate | Missing-Sense False Accept Rate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_dictionary_first_sense` | Offline Deterministic | `dev` (`20`) | `0.3750` | `0.3750` | `0.3500` | `0.0000` / `0.0000` | `0.0000` | `1.0000` (`3/3`) |
| `A_dictionary_first_sense` | Offline Deterministic | `regression` (`8`) | `0.5000` | `0.5000` | `0.5000` | `0.0000` / `0.0000` | `0.0000` | `1.0000` (`1/1`) |
| `A_dictionary_first_sense` | Offline Deterministic | **`held_out` (`36`)** | **`0.6563`** | **`0.6563`** | **`0.5833`** | `0.0000` / `0.0000` | `0.0000` | **`1.0000`** (`4/4`) |
| `A_dictionary_first_sense` | Offline Deterministic | **Overall (`64`)** | **`0.5556`** | **`0.5556`** | **`0.5000`** | `0.0000` / `0.0000` | `0.0000` | **`1.0000`** (`8/8`) |
| `B`–`E` (Live LLM Ablations) | Live Ollama | All | — | — | — | — | — | **`BLOCKED`** (no Ollama) |

### F04.5 Candidate Validation & Abstention (`candidate_validation_v1.json`, `21` Adversarial Synthetic Scenarios)

> **Important**: Results below are **`DETERMINISTIC_SIMULATION`** verifying `CandidateResolver` and `LlmEnrichmentService.repair_token_selections` control flow; live LLM `F04.5` comparison is **`BLOCKED`**.

| Metric | Pre-F04 Simulated Baseline | Post-F04 Hardened Simulated | Delta / Notes |
| :--- | ---: | ---: | :--- |
| Strict Answerable Accuracy (`n=15`) | `0.5333` | **`0.8000`** | `+0.2667` via targeted repair |
| End-to-End Accuracy (`n=21`) | `0.3810` | **`0.8571`** | Incorporates correct abstention on missing/ambiguous |
| Raw Invalid Candidate Rate | `0.2381` | `0.2857` | Raw synthetic fault rate injected |
| **Accepted Invalid Candidate Rate** | **`0.0000`** | **`0.0000`** | Invariant enforced (`CandidateResolver`) |
| Abstention Rate / Accuracy Among Accepted | `0.0000` / `0.5714` | `0.2857` / **`1.0000`** | Zero wrong acceptances in simulation |
| Missing-Sense False Acceptance Rate | `1.0000` (`0/4` detected) | **`0.0000`** (`4/4` TP, F1=`1.0000`) | Pre-F04 forced pick vs F04 `NO_SUITABLE_CANDIDATE` |
| False Abstention Rate / Unresolved Rate | `0.1333` / `0.3333` | `0.0000` / `0.1429` | Persistent exhaust stays `INVALID_CANDIDATE` (`3/21`) |
| Repair Recovery / Avg Overhead | `0` calls | **`0.7000`** (`7/10` calls), `17.07 ms` | Preserves valid keys; bounded `max_attempts=1` |

---

## E. Translation Reliability (`F05`)

- **Corpus (`translation_reliability_v1.json`)**: `6` self-created Japanese transcripts (`dev=3`, `held_out=3`) spanning `short` (4 sents, 57–59 chars), `medium` (12 sents, 278–285 chars), and `long` (32 sents, 880–1,159 chars), flagged `ai_provisional_reliability_only`, `human_reviewed=false`.
- **Deterministic Fault-Injection (`10` Scenarios x `12` Sentences Each — NOT Live Quality)**:

| Scenario | `B_fixed_chunking` Comp (Calls / JSON) | `C_fixed_bounded_retry` Comp (Calls / RecOK) | `D_adaptive_recovery` Comp (Calls / RecAtt / RecOK / JSON) |
| :--- | ---: | ---: | ---: |
| `01_missing_sentences` | `0.2500` (3 / `1.00`) | `0.2500` (3 / `0.00`) | **`1.0000`** (12 / `0.75` / `1.00` / `1.00`) |
| `02_duplicate_sentence_ids` | `0.2500` (3 / `1.00`) | `0.2500` (3 / `0.00`) | **`1.0000`** (12 / `0.75` / `1.00` / `1.00`) |
| `03_invalid_json` | `0.0000` (3 / `0.00`) | **`1.0000`** (6 / `1.00`) | **`1.0000`** (6 / `1.00` / `1.00` / `0.50`) |
| `04_truncated_output` | `0.2500` (3 / `1.00`) | `0.2500` (3 / `0.00`) | **`1.0000`** (12 / `0.75` / `1.00` / `1.00`) |
| `05_wrong_ordering` | `1.0000` (3 / `1.00`) | `1.0000` (3 / `0.00`) | `1.0000` (3 / `0.00` / `0.00` / `1.00`) |
| `06_timeout_transient` | `0.0000` (3 / `0.00`) | **`1.0000`** (6 / `1.00`) | **`1.0000`** (6 / `1.00` / `1.00` / `0.50`) |
| `07_partial_persistent_failure` | `0.9167` (3 / `1.00`) | `0.9167` (3 / `0.00`) | `0.9167` (4 / `0.0833` / `0.00` / `0.75`) |
| `08_repeated_translation_collapse_plus_missing` | `0.7500` (3 / `1.00`) | `0.7500` (3 / `0.00`) | **`1.0000`** (15 / `1.00` / `1.00` / `1.00`) |
| `09_incomplete_self_review` | `0.9167` (3 / `1.00`) | `0.9167` (3 / `0.00`) | **`1.0000`** (4 / `0.0833` / `1.00` / `1.00`) |
| `10_retry_and_budget_exhaustion` | `0.0000` (3 / `0.00`) | `0.0000` (6 / `0.00`) | `0.0000` (42 / `1.00` / `0.00` / `0.00`) |
| **10-Scenario Average / Total Calls** | **`0.4333`** (`30` calls) | **`0.6333`** (`39` calls) | **`0.8917`** (`116` calls) |

- **Live `Configs A–D`**: **`BLOCKED`** (no Ollama runtime).
- **Translation Quality (`chrF`/`SacreBLEU`)**: Unmeasured; awaiting human Vietnamese references queued in `reports/validation/human-review-queue.md`.

---

## F. ASR (`F06`) & Inference Performance (`F07`)

- **F06 Multi-Model ASR Quality & Inference Benchmark**: **`DEFERRED`** (`P1`, prioritized below P0 reliability, avoids large speech corpus / Whisper downloads). Only offline CER/RTF unit tests executed (`evaluate_asr_predictions`, `compute_asr_metrics`, CLI `--status-only` -> `DEFERRED`); **no live CER, RTF, or cold-load timings were collected**.
- **F07 LLM Inference Performance Benchmark**: **`BLOCKED`** (local Ollama runtime absent). Only metric parsing and aggregation logic were unit-tested (`parse_ollama_response_metrics`, `summarize_llm_performance_runs`, explicitly enforcing `ttft_ms=None`); **no live prompt/generation tok/s, VRAM, or latency percentiles were collected**.

---

## G. Runtime & Test Verification

### Verified Commands & Results
1. **Fast Deterministic Test Suite**:
   - Command: `python scripts/run_fast_tests.py`
   - Result: **`files=15 run=139 passed=134 skipped=5 failed=0 errors=0 elapsed=16.21s`**
   - Skipped Tests (`5`, all live Whisper/Ollama tests gated under `RAKUSHU_RUN_LIVE_TESTS=0`):
     1. `tests/test-media-inspector.py::TestMediaInspector.test_05_full_inspection_on_japanese_sample`
     2. `tests/test-pipeline-api.py::TestPipelineApi.test_04_process_media_path`
     3. `tests/test-pipeline-api.py::TestPipelineApi.test_05_upload_valid_video_file`
     4. `tests/test-pipeline.py::TestPipeline.test_04_sentence_level_translation`
     5. `tests/test-pipeline.py::TestPipeline.test_13_end_to_end_pipeline`
2. **Offline Runtime & FastAPI Integration Smoke Test**:
   - Command: `python scripts/run_live_smoke_test.py --offline-stages`
   - Status: **`OFFLINE_STAGES_PASSED`** (`warnings=[]`)
   - Measured stage timings on `"この時計は値段がとても高い。明日、友達と駅で会います。"`:
     - `nlp_service`: `164.82 ms` (`2` sents, `8` tokens)
     - `knowledge_matching`: `1361.56 ms` (`5` units, `0` OOV, `5` tokens with candidates)
     - `candidate_resolver`: `0.4 ms` (verified `VALID`, `NO_SUITABLE_CANDIDATE`, `INVALID_CANDIDATE`, `UNRESOLVED` in one sentence)
     - `oov_service_temp_db`: `4.96 ms` (`persisted=true` in isolated temp DB)
     - `bunsetsu_and_graph`: `23.79 ms` (`5` bunsetsu, `4` relations, `1` root)
     - `fastapi_endpoints`: `233.94 ms` (`/health: 200`, `/api/v1/pipeline/health: 200`, `/api/v1/nlp/tokens: 200`, `/api/v1/nlp/bunsetsu: 200`, `/api/v1/dictionary/lookup: 200`, `lookup_found: true`)
   - Skipped stages inside `--offline-stages`: `asr_live` (not invoked), `llm_live` (`BLOCKED`).
3. **Full 11-Stage Live Pipeline Smoke (`--full-live`)**: **`BLOCKED`** (requires local Ollama runtime + audio sample).
4. **Remote CI (`.github/workflows/ci.yml`)**: **`NOT_RUN`** (created workflow cleanly without push/remote changes per sprint instructions).
5. **Verified Host Environment & DB Integrity**:
   - Windows 11 (`Windows-10-10.0.26300-SP0`), Python `3.11.9`, ~16 GB RAM, RTX 3050 Laptop GPU (`4096 MiB` VRAM), `ffmpeg` present.
   - `jmdict_1000_staging.db` SHA-256: `1d500ba459be13c869b1c6d4a62dc70286b8bf777a8e807e030d52c008d4c1f4` (`dictionary.db`: `20a2aa8e60024cbf521f64f75ded98705c647fcd6d137e2b1e0e730e60006485`, `ginza_reference.db`: `22cb427913e15c5c9fa8e8e23fe29ffddb03923c5f01a80a6a75c50a2400646`).

---

## H. Human Review Status

- **External Human-Reviewed Ground Truth**: `nlp_ud_gsd_v1` (`60` UD Japanese-GSD sentences, CC BY-SA 4.0, `human_reviewed=true`).
- **AI-Provisional Corpora (`human_reviewed=false`)**: `nlp_knowledge_rakushu_v1` (`64` sents), `wsd_benchmark_v1` (`64` occurrences), `translation_reliability_v1` (`6` transcripts / `96` sentences).
- **Human Review Queue (`reports/validation/human-review-queue.md`)**: **`31` pending items** (`2` ambiguous WSD, `8` candidate-missing, `4` dictionary gloss defects, `6` VI translation transcripts, `6` grammar/phrase labels, `5` automated evaluation disagreements).
- **Completed Human Reviews**: **`0`**. All provisional benchmark metrics remain subject to revision once a linguist completes review.

---

## I. Portfolio Readiness

- **Safe, Verified Claims & Numbers**: Offline GiNZA vs Janome UD GSD metrics (`0.9625` token F1, `0.9857` aligned POS, `0.8571` UAS / `0.8411` LAS), Hierarchical vs Dictionary-Only comparison (`0.8367` vs `0.8097`), zero-leakage WSD coverage (`1.0000`) & Config A weakness (`0.5833` held-out end-to-end, `1.0000` missing-sense false acceptance), deterministic F04 validator guarantees (`0.0` accepted invalid IDs, `1.00 -> 0.00` missing-sense false accept simulation), and F05 10-scenario fault-injection recovery (`0.4333` -> `0.8917`).
- **Prohibited Claims (Do Not Include Without Live / Human Runs)**: Fine-tuning/model training, live Qwen WSD gains, live token/s throughput, Whisper CER/RTF benchmarks, human-verified Vietnamese translation BLEU/chrF, or unqualified "zero hallucination" claims.
- See [`docs/portfolio-evidence.md`](portfolio-evidence.md) for ready-to-use CV bullets and technical interview Q&A pointers.

---

## J. Merge Readiness

- **Verdict**: **`CONDITIONALLY_READY_FOR_MERGE`** (ready to merge offline hardening, evaluation harness, and documentation into `main` once repository owner authorizes, with live runtime benchmarking explicitly deferred/blocked).
- **Remaining Blockers for Full End-to-End Certification**:
  1. Provision Ollama + `qwen3:4b` (or equivalent local model) and execute live `run_wsd_benchmark.py --mode live`, `run_translation_reliability.py --mode live`, `run_llm_performance.py`, and `run_live_smoke_test.py --full-live`.
  2. Complete human review of the `31` queued items in `reports/validation/human-review-queue.md` and add Vietnamese reference translations if automated MT scoring (`chrF`/`SacreBLEU`) is desired.
  3. Optionally run `F06` multi-model ASR evaluation on a licensed Japanese speech subset when ready.
  4. Verify `.github/workflows/ci.yml` remotely after authorized branch push.
