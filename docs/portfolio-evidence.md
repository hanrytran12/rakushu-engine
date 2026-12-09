# Rakushu Engine — AI Engineering Portfolio Evidence (F09.6)

---

## 1. Concise Project Description

**Rakushu Engine** is the computational Japanese NLP and LLM processing component powering the **Rakushu** Japanese-learning platform. It ingests Japanese audio/video, performs speech recognition (`faster-whisper`), Japanese morphological/dependency analysis (`GiNZA`/`spaCy` with `Janome` fallback), multi-layer SQLite linguistic knowledge matching, dictionary-constrained Word Sense Disambiguation (WSD) with server-side candidate validation and abstention, OOV candidate discovery, and Bunsetsu phrase construction over FastAPI synchronous and progressive SSE endpoints. Application business state, learner SRS scheduling, subscriptions, and curator review workflows reside strictly in the separate **Rakushu API**.

### Key Architectural Distinctions (Honest Positioning)

| What Rakushu Engine Actually Is | What It Is NOT |
| :--- | :--- |
| **Pretrained inference + deterministic pipeline engineering** (`faster-whisper`, `ja_ginza`, Ollama `qwen3:4b`) | **NOT** model training, fine-tuning, LoRA/QLoRA, or custom foundation model development |
| **Dictionary-grounded relational candidate selection** (`data/jmdict_1000_staging.db` via SQLite) | **NOT** dense vector database RAG or open-corpus embedding retrieval |
| **Deterministic pipeline orchestration** (`run_pipeline`, `stream_pipeline` with bounded recovery) | **NOT** an autonomous multi-agent system or custom tool-using agent harness |
| **Candidate ID & ownership validation** (`accepted_invalid_candidate_rate = 0.0` in resolver) | **NOT** semantic correctness proof for free-text translations or valid-ID mis-selections |
| **UD GSD human-reviewed gold + AI-provisional domain datasets** (`human_reviewed=false`) | **NOT** a fully human-annotated Vietnamese translation / WSD corpus |

---

## 2. Verified Technology Stack

- **Language & API**: Python `3.11.9`, `fastapi==0.141.1`, `uvicorn==0.53.0`, `pydantic==2.13.5`, `requests==2.34.2`, `httpx==0.28.1`
- **Japanese NLP**: `spacy==3.7.5`, `ginza==5.2.0`, `ja-ginza==5.2.0`, `SudachiPy==0.6.11`, `SudachiDict-core==20260723`, `Janome==0.5.0`
- **Speech & Media**: `faster-whisper==1.2.1`, `ctranslate2==4.8.2` (CPU INT8), `pydub==0.25.1`, `yt-dlp==2026.8.19`, `ffmpeg`
- **Local LLM Client**: Ollama-compatible `/api/chat` JSON client (`LOCAL_LLM_MODEL=qwen3:4b`, `think=False`, `temperature=0.3`), plus optional `openai==3.8.0` ASR fallback
- **Knowledge Storage**: SQLite (`data/jmdict_1000_staging.db`: `190,053` staging entries, `1,410` grammar rules, `10,979` phrases, `10,596` compound words, `230` OOV candidates; `dictionary.db`; `ginza_reference.db`)

---

## 3. Actual AI Engineering Capabilities

1. **Multi-metric Japanese NLP Evaluation Harness (`evaluation/`)**: Character-offset span alignment, normalized POS tag mapping across incompatible analyzers (`UD_TO_RAKUSHU_POS`, `JANOME_TO_RAKUSHU_POS`), dependency parsing UAS/LAS for GiNZA only, aligned vs end-to-end denominators, and zero-leakage split integrity checks (`validate_dataset_payload`, dev/held-out lemma overlap reporting).
2. **Dictionary-Constrained Candidate Validation & Abstention (`F04`)**:Occurrence-keyed candidate tracking (`token_key`, `token_id`), explicit resolution states (`VALID`, `INVALID_CANDIDATE`, `NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, `UNRESOLVED`), cross-occurrence surface bleed prevention (`build_legacy_meanings`), bounded 1-shot targeted candidate repair preserving valid selections, and missing-sense isolation away from dictionary tables.
3. **Bounded Adaptive Translation Recovery (`F05`)**: Payload-aware chunk planning (`LLM_CHUNK_MAX_SENTENCES=4`, `LLM_CHUNK_PROMPT_PAYLOAD_MAX_CHARS=7000`), repeated-translation collapse detection with partial-recovery preservation (fixed collapse early-return bug), and hard recursion/call caps (`LLM_ADAPTIVE_MAX_SPLIT_DEPTH=4`, `LLM_ADAPTIVE_MAX_BATCH_CALLS=16`).
4. **Reproducible Testing & Parity**: Separated fast deterministic test suite (`scripts/run_fast_tests.py`, `15` test modules, live Whisper/Ollama gated by `RAKUSHU_RUN_LIVE_TESTS=0`), pipeline runner vs SSE streamer validation parity (`candidate_resolution_helper.py`), and offline multi-stage API/service smoke script (`scripts/run_live_smoke_test.py --offline-stages`).

---

## 4. Implemented Algorithms & Methods

- **Longest-Match Hierarchical Matching (`src/services/hierarchical_matcher.py`)**: 4-layer window scan `min(n, 8) -> 2` over precedence `GRAMMAR -> PHRASE -> COMPOUND_WORD -> WORD/OOV`.
- **Character-Offset Token Span Alignment (`evaluation/metrics/alignment.py`)**: `(start_char, end_char)` matching avoiding array-index comparison bugs when tokenizers disagree.
- **Strict Candidate Ownership & Surface Bleed Guard (`src/services/candidate_resolver.py`)**: Set-membership validation on `(token_key, candidate_id)` with `token_id` verification and conditional surface-key emission.
- **Repeated-Translation Collapse Detection & Adaptive Split (`src/services/llm_service.py`)**: Normalized duplicate-translation grouping (`_find_translation_collapse_groups`), isolated per-sentence retry, missing-subset retry, and binary split recovery under explicit depth/call budgets.
- **Japanese CER & NFKC Normalization (`evaluation/metrics/asr_metrics.py`)**: Levenshtein edit decomposition `(subs, dels, ins)` computing both raw and punctuation-normalized CER plus RTF.

---

## 5. Verified Benchmark Results (`v1`)

> Results below strictly tag annotation provenance and execution mode. Live Ollama experiments (`F03 B–E`, `F04.5` live, `F05` live, `F07`) are `BLOCKED` due to missing local Ollama runtime; `F06` multi-model ASR is `DEFERRED`.

### A. Human-Reviewed External Benchmark (`nlp_ud_gsd_v1`, CC BY-SA 4.0, Held-Out `n=40`)

| Configuration | Token F1 | Aligned POS Acc | End-to-End POS Acc | UAS / LAS |
| :--- | ---: | ---: | ---: | ---: |
| `ginza_raw` (SUW) | `0.9625` | `0.9857` | `0.9360` | `0.8571` / `0.8411` |
| `rakushu_ginza_merged` | `0.8933` | `0.9468` | `0.8103` | N/A |
| `janome_raw` | `0.9219` | `0.8049` | `0.7315` | Not supported |
| `rakushu_janome_merged` | `0.8186` | `0.8295` | `0.6293` | Not supported |

### B. Hierarchical Knowledge Matching (`nlp_knowledge_rakushu_v1`, AI-Provisional, Held-Out `n=34`)

- **Hierarchical Matcher**: Untyped F1 `0.8606`, Typed F1 `0.8367`, Aligned Type Acc `0.9804`, Exact Match Rate `0.2647`, Overlap Error Rate `0.0846`.
- **Dictionary-Only Baseline**: Untyped F1 `0.8259`, Typed F1 `0.8097`, Aligned Type Acc `0.9787`, Exact Match Rate `0.1176`, Overlap Error Rate `0.1429`.

### C. Contextual WSD (`wsd_benchmark_v1`, AI-Provisional, `n=64`, `0` Dev/Held-Out Lemma Overlap)

- **Top-5 Candidate Coverage (Answerable `n=54`)**: `1.0000`.
- **Baseline `A_dictionary_first_sense`**: Strict answerable acc `0.5556` overall (`0.6563` held-out `n=32`); End-to-End WSD acc `0.5000` overall (`0.5833` held-out `n=36`); Missing-sense `false_acceptance_rate` = `1.0000` (`0/8` abstained).
- **Live LLM Configs `B`–`E`**: `BLOCKED` (no local Ollama runtime).

### D. Deterministic Adversarial Candidate Validation (`F04.5`, `21` Synthetic Scenarios — NOT Live Inference)

- **Accepted Invalid Candidate Rate**: `0.0000` (pre- and post-F04 invariant).
- **Missing-Sense False Acceptance Rate**: `1.0000` (simulated pre-F04 forced guess) -> **`0.0000`** (post-F04 explicit abstention); Missing-Sense F1: `0.0000` -> `1.0000` (`4/4`).
- **Strict Answerable Acc / Bounded Repair**: `0.5333` -> `0.8000`; bounded repair succeeded on `7/10` recoverable scenarios (`17.07 ms` avg validator+repair overhead).

### E. Fault-Injection Translation Reliability (`F05`, `10` Deterministic Scenarios x `12` Sentences — NOT Live Quality)

- `B_fixed_chunking`: avg completion **`0.4333`** across `30` mock LLM calls.
- `C_fixed_bounded_retry`: avg completion **`0.6333`** across `39` mock LLM calls.
- `D_adaptive_recovery`: avg completion **`0.8917`** across `116` mock LLM calls (recovers `7/10` scenarios to `1.0000`, preserves `11/12` valid sentences under persistent #4 failure, terminates cleanly on total outage under `LLM_ADAPTIVE_MAX_BATCH_CALLS=16`).

---

## 6. Source-Code Links

- Candidate Resolution Models & Validator: [candidate_resolution.py](src/models/candidate_resolution.py), [candidate_resolver.py](src/services/candidate_resolver.py), [candidate_resolution_helper.py](src/pipeline/candidate_resolution_helper.py)
- LLM Chunking & Adaptive Recovery: [llm_service.py](src/services/llm_service.py)
- NLP, Knowledge & Hierarchical Matching: [nlp_service.py](src/services/nlp_service.py), [knowledge_service.py](src/services/knowledge_service.py), [hierarchical_matcher.py](src/services/hierarchical_matcher.py)
- Evaluation Metrics & Runners: [classification.py](evaluation/metrics/classification.py), [alignment.py](evaluation/metrics/alignment.py), [asr_metrics.py](evaluation/metrics/asr_metrics.py), [reliability.py](evaluation/metrics/reliability.py), [run_nlp_benchmark.py](evaluation/runners/run_nlp_benchmark.py), [run_wsd_benchmark.py](evaluation/runners/run_wsd_benchmark.py), [run_candidate_validation.py](evaluation/runners/run_candidate_validation.py), [run_translation_reliability.py](evaluation/runners/run_translation_reliability.py)

---

## 7. Experimental Configurations

- **Frozen Snapshot**: [`evaluation/configs/frozen_v1.json`](evaluation/configs/frozen_v1.json)
- **Immutable Baseline DB SHA-256**: `data/jmdict_1000_staging.db` = `1d500ba459be13c869b1c6d4a62dc70286b8bf777a8e807e030d52c008d4c1f4`
- **Split Separation**: `nlp_ud_gsd_v1` (`20` dev / `40` held-out), `nlp_knowledge_rakushu_v1` (`20` dev / `10` reg / `34` held-out), `wsd_benchmark_v1` (`20` dev [`13` unique lemmas] / `8` reg / `36` held-out [`29` unique lemmas], **`0.0` dev-vs-held-out lemma overlap**).

---

## 8. Negative Findings (Honest Reporting)

1. **Adjacent-NOUN merging degrades UD Short-Unit-Word boundaries**: Merging adjacent nouns lowers GiNZA Token Boundary F1 from `0.9625` to `0.8933` (`-0.0692`) on UD GSD held-out and triggers compound false-OOVs like `いつもお世話` and `佐藤さん`.
2. **POS tagging errors cascade into candidate dropout**: GiNZA tags `浅く` in `"腕の傷が浅くて安心した。"` as `VERB` (`lemma=浅い`), causing `KnowledgeService._candidate_pos_matches` to discard all `9` adjective entries for `浅い`.
3. **Dictionary gloss defects & missing SQL indexes**: `staging_entries` (`190,053` rows) lacks indexes on `term`/`reading` (~1.2 s cold candidate lookup in smoke check) and contains untranslated English (`狭い -> narrow`, `読む -> recite`) or overly narrow single glosses (`古い -> mòn mỏi`, `暗い -> tối tăm`).
4. **Surface-only hierarchical matching misses inflections**: `わけにはいきませんでした` splits awkwardly into overlapping phrase/grammar spans because multi-token lookup joins surface strings rather than normalized predicates.
5. **First-sense dictionary heuristic fails heavily on contextual WSD**: Only `0.5833` end-to-end held-out accuracy and `1.0000` false acceptance on missing-sense occurrences.
6. **Collapse early-return bug discovered & fixed in `llm_service.py`**: Prior `_translate_chunk_adaptive` returned early if any collapsed sentence stayed unresolved, stranding non-collapsed missing sentences in the same batch.
7. **Live LLM experiments remain blocked**: Uninstalled local Ollama runtime prevented measuring real `qwen3:4b` WSD gains, live chunking throughput, and F06 multi-model ASR CER/RTF.

---

## 9. Known Limitations

- `31` Rakushu-specific WSD, knowledge, dictionary, and translation reference items remain `PENDING_HUMAN_REVIEW`.
- No human-verified Vietnamese reference translations exist yet for `translation_reliability_v1`, so `chrF`/`SacreBLEU` are unmeasured.
- Default `LLM_TIMEOUT=3600.0`s is unsuited for interactive latency SLAs; `_ginza_doc_cache` is unbounded; `BunsetsuService` loads a duplicate `ja_ginza` pipeline; `LlmOovValidator` is not integrated into automatic runner/streamer execution.

---

## 10. Safe Suggested CV Bullet Points

- *Built a reproducible evaluation framework (`evaluation/`) with character-offset token alignment, strict vs. conditional WSD metrics, and zero-leakage lemma splits across 60 UD Japanese-GSD sentences and 64 dictionary-aligned WSD occurrences; measured GiNZA raw Token F1 `0.9625` (POS `0.9857` aligned, UAS `0.8571`) vs. noun-merged `0.8933`, and hierarchical matcher Typed F1 `0.8367` vs. dictionary-only `0.8097`.*
- *Engineered server-side candidate validation and abstention (`CandidateResolver`) over occurrence-keyed SQLite candidates (`VALID`, `INVALID_CANDIDATE`, `NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, `UNRESOLVED`), enforcing zero invalid candidate ID acceptance (`0.0`), cross-occurrence surface-bleed prevention, and 1-shot bounded repair (`0.70` repair recovery and `1.00 -> 0.00` missing-sense false acceptance drop in 21-scenario deterministic simulation).*
- *Hardened adaptive chunk translation recovery in `LlmEnrichmentService` with explicit split-depth (`4`) and call-budget (`16`) bounds and fixed collapse-retry early-exit bugs, raising 10-scenario fault-injection sentence completion from `0.4333` (`30` calls) and `0.6333` (`39` calls) to `0.8917` (`116` calls).*

---

## 11. Claims That MUST NOT Appear on the CV (Prohibited Without Further Evidence)

- **DO NOT** claim LLM fine-tuning, LoRA/QLoRA, custom Japanese NLP model training, or ASR fine-tuning.
- **DO NOT** claim *"zero hallucinations"* or *"eliminated LLM hallucinations"* (`CandidateResolver` enforces `0%` invalid candidate IDs, NOT `0%` wrong valid sense selection or free-text mistranslation).
- **DO NOT** claim live Qwen/Ollama WSD accuracy improvements (`F03 B–E`), live token-per-second throughput (`F07`), or Whisper CER/RTF (`F06`) until live runtime benchmarks actually execute.
- **DO NOT** present fault-injection completion (`0.8917`) or synthetic F04 validation simulation (`0.8571`) as live LLM translation quality or human-verified benchmarks.
- **DO NOT** describe Rakushu Engine as a multi-agent system, vector-DB RAG platform, or autonomous AI agent.

---

## 12. Likely Technical Interview Questions & Grounded Answers

1. **Why formulate lexical meaning selection as `token_key` + `candidate_id` disambiguation instead of asking the LLM for free-form Vietnamese glosses?**
   - Separates curated dictionary knowledge ownership (SQLite) from contextual reasoning, prevents invented learner definitions, lets `CandidateResolver` deterministically verify IDs and prevent cross-occurrence surface bleed (`build_legacy_meanings`), and makes missing senses measurable via `NO_SUITABLE_CANDIDATE`.
2. **How did character-offset evaluation change your view of `NlpService`?**
   - Aligning by `(start_char, end_char)` instead of array index exposed that `NlpService`'s adjacent-NOUN merging drops UD GSD held-out boundary F1 from `0.9625` to `0.8933` and causes compound OOVs (`いつもお世話`), giving objective criteria for deciding where compound merging helps learners vs hurts lookup.
3. **Why report strict `end_to_end_wsd_accuracy` alongside `conditional_accuracy_given_gold_present`?**
   - Conditional metrics exclude failed candidate generations and hide unresolved outputs. Strict denominators count every missing, invalid, unresolved, and wrongly abstained sample so engineering bottlenecks in candidate recall (`浅く->VERB`, `limit=5` truncation) cannot be masked.
4. **What does `_translate_chunk_adaptive` trade off in your F05 fault-injection benchmark?**
   - Higher completion under partial/collapse faults (`0.8917` vs `0.4333` single-pass fixed chunking) comes at ~3.87x total LLM calls (`116` vs `30` across 10 fault scenarios), making explicit split-depth (`4`) and batch-call (`16`) budgets mandatory to bound tail latency during sustained outages.
5. **Why can `parse_ollama_response_metrics` NOT report Time-To-First-Token (`ttft_ms`)?**
   - `_call_llm` runs non-streaming (`stream: False`), where `/api/chat` returns aggregate `load_duration`, `prompt_eval_duration`, and `eval_duration` only after full generation completes; estimating TTFT from prefill duration would conflate server queuing/sampling overhead, so `ttft_ms` is forced to `None`.
