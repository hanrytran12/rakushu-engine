# Rakushu Engine

## Japanese Language Processing Engine

Rakushu Engine is the language-processing engine behind the Rakushu Japanese-learning platform. It transforms Japanese video and audio into structured linguistic and learning data through media ingestion, ASR, Japanese NLP, knowledge matching, contextual LLM processing, OOV learning, and Bunsetsu analysis.

> **Positioning:** Rakushu Engine is a processing engine, not a standalone AI product. The main Rakushu API owns platform business workflows; Rakushu Engine owns computational language-processing workloads.

---

## 1. Project Overview

### 1.1 Project Name

| Item | Description |
| --- | --- |
| **Short name** | **Rakushu Engine** |
| **Full name** | **Rakushu — Japanese Language Processing Engine** |
| **Primary purpose** | Japanese video/audio language processing |
| **Backend** | Python |
| **API framework** | FastAPI |
| **Processing style** | Synchronous pipeline orchestration with progressive SSE events |
| **LLM runtime** | Local Ollama-compatible runtime |
| **Knowledge storage** | Local/offline linguistic knowledge sources |

### 1.2 Short Description

Rakushu Engine provides the computational language-processing layer for Rakushu.

It receives Japanese video or audio from a YouTube URL or uploaded media file, converts speech into text, segments the text into sentences, analyzes Japanese linguistic structure, resolves known dictionary knowledge, uses an LLM for contextual translation and candidate selection, discovers OOV vocabulary, and builds Bunsetsu-based learning structures.

The output is exposed through FastAPI endpoints and progressive Server-Sent Events (SSE) so downstream Rakushu services can consume both intermediate processing results and the final structured output.

---

## 2. Core Solutions

The current engine is organized around three major processing capabilities.

### Core Feature 01 — Media Ingestion & Japanese ASR

Rakushu Engine accepts Japanese video/audio as the starting point of the processing pipeline.

Key capabilities include:

- YouTube URL ingestion
- Uploaded video processing
- YouTube video ID extraction and propagation
- Media inspection and validation
- Audio/video processing through FFmpeg-compatible tooling
- Japanese speech recognition with Whisper / faster-whisper
- Subtitle segment generation
- Source metadata propagation through the pipeline
- Progressive processing status through SSE

The result of this stage is a timestamped Japanese transcription that becomes the input to downstream linguistic processing.

### Core Feature 02 — Japanese Linguistic Intelligence & Knowledge Matching

The engine converts raw Japanese transcription into structured linguistic knowledge.

Key capabilities include:

- Sentence segmentation
- Japanese tokenization
- POS and lemma analysis
- Reading and dependency metadata
- Bunsetsu-oriented analysis
- Grammar matching
- Phrase matching
- Compound-word matching
- Word / dictionary lookup
- Hierarchical knowledge matching
- Server-owned dictionary candidate generation
- OOV detection

Knowledge matching follows a server-controlled model:

```text
Japanese Token
      |
      +----> Grammar
      |
      +----> Phrase
      |
      +----> Compound Word
      |
      +----> Word / Dictionary
                  |
                  v
          Candidate Set
```

The engine does not allow the LLM to invent arbitrary dictionary meanings. Candidate meanings originate from engine-owned linguistic knowledge and are validated before being propagated downstream.

### Core Feature 03 — Contextual LLM Translation & OOV Learning

The engine uses a local LLM as a contextual processing component rather than as the source of truth for dictionary knowledge.

Key capabilities include:

- Japanese → Vietnamese contextual translation
- Local sentence context construction
- Chunked translation for long content
- Candidate selection using occurrence-level `token_key`
- Server-side validation of LLM selections
- Structured OOV learning
- Missing-sentence detection
- Targeted retry of missing sentences
- Adaptive chunk splitting
- Partial-result recovery

The LLM processing model is:

```text
Server Knowledge
      |
      v
Candidate Set
      |
      v
LLM Candidate Selection
      |
      v
Engine Resolver / Validation
      |
      v
Validated Meaning
```

This keeps the LLM responsible for contextual interpretation while keeping linguistic knowledge ownership inside the engine.

---

## 3. Applied Methods & Technologies

Rakushu Engine combines conventional language processing with LLM-assisted processing.

| Method / Technology | Application |
| --- | --- |
| **NLP** | Japanese sentence segmentation, tokenization, POS, lemma, reading and dependency analysis |
| **ASR** | Japanese speech-to-text transcription from video/audio |
| **LLM** | Contextual translation, candidate selection and structured OOV learning |
| **Knowledge Matching** | Resolving grammar, phrase, compound-word and dictionary knowledge |
| **OOV Detection** | Identifying language items not sufficiently covered by known knowledge |
| **Occurrence-level Selection** | Binding LLM candidate selection to the exact token occurrence |
| **Server-side Validation** | Rejecting invalid or hallucinated LLM selections |
| **Chunked Processing** | Bounded LLM requests for long videos |
| **Adaptive Recovery** | Retrying missing sentences and recursively splitting failed chunks |
| **Bunsetsu Analysis** | Building Japanese phrase structures for learning interfaces |
| **SSE** | Streaming intermediate pipeline results progressively |

### Relationship with SRS

SRS (Spaced Repetition System) is a learning-domain capability owned by the broader Rakushu platform rather than by the processing engine itself.

Rakushu Engine contributes the linguistic structures, translations, meanings, OOV candidates, and Bunsetsu data that can be consumed by SRS-oriented learning workflows.

---

# 4. Implementation

## 4.1 Processing Architecture

Rakushu Engine separates HTTP transport, pipeline orchestration, processing services, shared models, and infrastructure helpers.

```text
src/
├── api/       # FastAPI transport and routers
├── pipeline/  # End-to-end pipeline orchestration and streaming
├── services/  # ASR, NLP, LLM, Knowledge, OOV, Bunsetsu and integrations
├── models/    # Shared language and pipeline data contracts
└── utils/     # Shared infrastructure helpers
```

Dependency direction:

```text
API
 |
 v
Pipeline
 |
 v
Services
 |
 v
Models
```

Models are kept independent from API transport and pipeline orchestration.

### Layer responsibilities

#### API Layer — `src/api/`

Responsible for:

- FastAPI application configuration
- HTTP endpoints
- Request/response contracts
- File upload handling
- Streaming responses
- Dictionary endpoints
- NLP output endpoints
- Health checks

The API layer exposes processing capabilities but does not own the processing algorithms.

#### Pipeline Layer — `src/pipeline/`

Responsible for:

- End-to-end stage orchestration
- YouTube and upload input handling
- Stage sequencing
- Heartbeat-aware long-running operations
- Chunk planning
- Sentence processing
- Progressive SSE events
- Partial-result handling
- Final pipeline status

The pipeline is the execution coordinator of the engine.

#### Service Layer — `src/services/`

Responsible for individual processing capabilities:

- ASR
- NLP
- Knowledge matching
- LLM enrichment
- OOV handling
- Bunsetsu construction
- YouTube/media processing
- Pipeline output persistence
- Backend synchronization

#### Model Layer — `src/models/`

Contains shared processing contracts such as:

- Subtitle segments
- Sentence subtitles
- Tokens
- Dictionary entries
- OOV candidates
- Bunsetsu phrases
- Grammar/phrase/compound entries
- Matched knowledge units
- Pipeline result structures

#### Utility Layer — `src/utils/`

Contains reusable infrastructure helpers such as:

- SSE formatting
- Logging
- Shared pipeline helpers
- Common runtime utilities

---

## 4.2 End-to-End Pipeline

The main processing flow is:

```text
Video / Audio
     |
     v
[Media Ingestion]
     |
     v
[Whisper ASR]
     |
     v
[Sentence Segmentation]
     |
     v
[Japanese NLP]
     |
     v
[Knowledge Matching]
     |
     v
[Candidate Generation]
     |
     v
[LLM Chunk Translation]
     |
     v
[Candidate Validation]
     |
     +------> [OOV Learning]
     |
     v
[Bunsetsu Analysis]
     |
     v
[Structured Learning Output]
```

### Stage 0 — Media Source

For YouTube input, the engine extracts the canonical video ID and retrieves media metadata.

The video ID is propagated into the resulting pipeline data and SSE payloads so downstream systems can correlate processing results with the original source.

For uploaded media, the engine assigns an upload-scoped video ID.

### Stage 1 — ASR

Whisper / faster-whisper converts Japanese speech into timestamped text.

The ASR stage produces a subtitle/media segment containing:

- Video ID
- Source metadata
- Start time
- End time
- Japanese transcription

### Stage 2 — Japanese NLP

The engine segments transcription into sentences and analyzes each sentence.

NLP data can include:

- Surface form
- Lemma
- POS
- Reading
- Dependency information
- Token identity
- Bunsetsu-related information

GiNZA is used for Japanese linguistic analysis, with Janome available as a fallback tokenizer where applicable.

### Stage 3 — Knowledge Matching

Each sentence is analyzed against engine-owned linguistic knowledge.

The matching hierarchy includes:

```text
Token / Token Sequence
       |
       +--> Grammar
       +--> Phrase
       +--> Compound Word
       +--> Word / Dictionary
       |
       v
Matched Knowledge + Candidate Meanings
```

Candidate selection is occurrence-aware. A token occurrence receives its own `token_key`, allowing the engine to distinguish repeated surface forms appearing in different positions.

### Stage 4 — LLM Translation

Long content is divided into bounded translation chunks.

The current design uses both:

- Maximum character limits
- Maximum sentence-count limits

Conceptually:

```text
Translation Job
      |
      v
Chunk Planner
      |
      +---- Chunk 1
      +---- Chunk 2
      +---- Chunk 3
             |
             v
       LLM Batch Request
             |
             v
          Validate
             |
       +-----+------+
       |            |
    Complete      Missing
       |            |
       v            v
    Continue    Retry Missing
                    |
                    v
               Adaptive Split
                    |
                    v
                  Retry
```

This prevents one incomplete LLM response from invalidating an entire long-video translation job.

### Stage 5 — Candidate Validation

LLM output is treated as untrusted structured data.

For token selections, the engine verifies:

- `token_key` exists
- `candidate_id` belongs to the requested token occurrence
- Candidate meaning exists in the server-provided candidate set
- Token surface does not conflict with the actual occurrence
- Sentence number matches when supplied

Invalid selections are rejected rather than silently accepted.

### Stage 6 — OOV Learning

Unknown vocabulary can be converted into structured OOV candidates.

OOV data can contain:

- Term
- Part of speech
- Suggested meaning
- Confidence score
- Source sentence/context

Candidates can then be synchronized with the broader Rakushu backend for downstream linguistic knowledge enrichment.

### Stage 7 — Bunsetsu Analysis

The engine groups Japanese tokens into Bunsetsu-oriented learning structures.

A Bunsetsu phrase is represented around:

- Jiritsugo
- Fuzokugo
- Contextual meaning
- Source sentence information

These structures are intended for downstream subtitle and learning interfaces.

---

# 5. API

Rakushu Engine exposes a lightweight FastAPI interface.

## 5.1 Pipeline API

Public pipeline endpoints:

```text
POST /api/v1/pipeline/stream-url
POST /api/v1/pipeline/stream-upload
```

The engine also retains compatibility aliases for older pipeline routes.

### YouTube URL processing

```text
Client
  |
  v
POST /api/v1/pipeline/stream-url
  |
  v
YouTube Download
  |
  v
ASR
  |
  v
NLP + Knowledge
  |
  v
LLM Translation
  |
  v
Bunsetsu
  |
  v
SSE Events
```

### Upload processing

```text
Client
  |
  v
POST /api/v1/pipeline/stream-upload
  |
  v
Temporary Media
  |
  v
ASR
  |
  v
NLP + Knowledge
  |
  v
LLM Translation
  |
  v
Bunsetsu
  |
  v
SSE Events
```

## 5.2 NLP API

```text
GET /api/v1/nlp/videos/{video_id}/tokens
GET /api/v1/nlp/videos/{video_id}/bunsetsu
```

These endpoints expose stored structured NLP output for a processed video.

## 5.3 Dictionary API

```text
GET /api/v1/dictionary/lookup
```

The dictionary endpoint provides lookup access to engine-managed linguistic knowledge.

## 5.4 Internal Synchronization API

```text
POST /api/v1/internal/dictionary/sync
POST /api/v1/internal/oov/sync-status
```

These endpoints support synchronization between the processing engine and the broader Rakushu platform.

## 5.5 Health API

```text
GET /api/v1/pipeline/health
```

Provides a lightweight service health check.

---

# 6. Progressive SSE Processing

The pipeline is designed to expose intermediate results instead of waiting for the entire video to finish.

Conceptually:

```text
Client
  |
  v
FastAPI StreamingResponse
  |
  v
Pipeline Streamer
  |
  +--> upload_ready / youtube_ready
  |
  +--> progress
  |
  +--> asr_completed
  |
  +--> sentences_identified
  |
  +--> sentence_processed
  |
  +--> chunk_completed
  |
  +--> pipeline_completed
```

### Chunk-level progress

Each completed translation chunk can report:

- Chunk number
- Start/end sentence
- Batch expected count
- Batch returned count
- Batch processing time
- Fallback failures
- Sentence translations

This allows downstream clients to display completed learning content progressively.

---

# 7. Domain & Data Models

Core language and pipeline concepts include:

- `SubtitleSegment`
- `SentenceSubtitle`
- `TokenModel`
- `DictionaryEntry`
- `OovCandidate`
- `BunsetsuPhrase`
- `PipelineResult`
- `GrammarEntry`
- `PhraseEntry`
- `CompoundWordEntry`
- `MatchedKnowledgeUnit`

These models provide explicit contracts between processing stages rather than passing raw infrastructure objects between services.

### Linguistic knowledge model

```text
Linguistic Knowledge
       |
       +--> Grammar
       +--> Phrase
       +--> Compound Word
       +--> Dictionary Entry
       |
       +--> OOV Candidate
                |
                v
          Backend / Curator
```

The engine therefore acts as the computational producer of structured linguistic data, while the broader Rakushu platform can own persistence, curation, learner state, and business workflows.

---

# 8. Technology Stack

| Technology | Role |
| --- | --- |
| **Python** | Core implementation language |
| **FastAPI** | HTTP API and streaming transport |
| **Whisper / faster-whisper** | Japanese speech recognition |
| **GiNZA / spaCy** | Japanese NLP and linguistic analysis |
| **Janome** | Fallback Japanese tokenizer |
| **Ollama-compatible local LLM** | Contextual translation and structured language enrichment |
| **Qwen** | Default local LLM model configuration |
| **FFmpeg** | Media/audio processing |
| **SQLite / local knowledge sources** | Offline/local linguistic knowledge |
| **SSE** | Progressive pipeline updates |

---

# 9. Deployment Role

Rakushu Engine is designed to run as an independently deployable processing component alongside the main Rakushu API.

```text
                Rakushu Platform
                       |
              +--------+--------+
              |                 |
              v                 v
        Rakushu API       Rakushu Engine
        Business Layer    Processing Layer
              |                 |
              |          +------+------+
              |          |             |
              |          v             v
              |       Local LLM   Knowledge Store
              |          |
              +----------+
                    |
                    v
             Learning Data
```

### Responsibility boundary

**Rakushu API owns:**

- Platform business workflows
- Learner/application state
- Subscription and entitlement workflows
- Curator workflows
- Platform-level persistence and integration

**Rakushu Engine owns:**

- Media processing
- ASR
- Japanese NLP
- Linguistic knowledge matching
- LLM translation and candidate selection
- OOV discovery
- Bunsetsu construction
- Pipeline execution and recovery
- Processing output synchronization

This separation keeps computational language processing independent from the main application domain.

---

# 10. Engineering Principles

- **YAGNI** — implement only capabilities required by the processing engine.
- **KISS** — keep pipeline stages explicit and understandable.
- **DRY** — reuse stable processing and validation logic.
- **Validation first** — never trust structured LLM output without server-side validation.
- **Knowledge ownership** — dictionary meanings originate from engine-owned knowledge sources.
- **Occurrence-level identity** — repeated tokens are distinguished by their actual occurrence.
- **Partial recovery** — recover successful work instead of restarting an entire translation job.
- **Bounded LLM calls** — constrain long-content requests with chunk size and sentence-count limits.
- **Progressive processing** — expose useful intermediate results through SSE.
- **Clear responsibility** — API, pipeline, services, and models have distinct roles.
- **Explicit contracts** — processing stages communicate through structured models.

---

# 11. Candidate Validation, Abstention & Adaptive Recovery

### 11.1 Occurrence-Level Candidate Resolution (`F04`)

Contextual sense selection operates as dictionary-constrained Word Sense Disambiguation (`src/services/candidate_resolver.py`, `src/models/candidate_resolution.py`) across both non-streaming (`src/pipeline/pipeline_runner.py`) and streaming (`src/pipeline/pipeline_streamer.py`) pipelines via `src/pipeline/candidate_resolution_helper.py`:

- **Explicit resolution states**: `VALID`, `INVALID_CANDIDATE`, `NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, `UNRESOLVED`.
- **Server-owned validation**: Enforces occurrence `token_key` & `token_id` ownership, candidate-set membership, sentence scope, surface consistency, duplicate rejection, and meaning resolution strictly from the SQLite candidate set (never free-form LLM glosses).
- **Repeated-surface bleed protection**: `CandidateResolver.build_legacy_meanings` omits the surface alias whenever any occurrence of a surface in the same sentence is non-`VALID` or disagrees in resolved meaning.
- **Abstention & bounded repair**: Prompts allow explicit `NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, and `UNRESOLVED` outputs instead of forced guesses. Unresolved or recoverable invalid occurrences trigger at most `LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS=1` targeted repair call while preserving already validated selections and never mutating dictionary tables or existing SSE `sentence_processed` wire payloads.

### 11.2 Adaptive Chunking & Fault Recovery (`F05`)

`LlmEnrichmentService` (`src/services/llm_service.py`) bounds chunk translation with:

- **Pre-inference planner**: `LLM_CHUNK_MAX_SENTENCES=4` and `LLM_CHUNK_PROMPT_PAYLOAD_MAX_CHARS=7000`, with dynamic Ollama context sizing (`LLM_NUM_CTX=4096`, `LLM_LONG_PROMPT_NUM_CTX=8192` above `LLM_LONG_PROMPT_THRESHOLD_CHARS=8000`).
- **Adaptive recovery bounds**: `LLM_ADAPTIVE_MAX_SPLIT_DEPTH=4` and `LLM_ADAPTIVE_MAX_BATCH_CALLS=16` via `_translate_chunk_adaptive`. Non-collapsed missing sentences continue recovering even after repeated-translation collapse detection, and partial successes are retained without silent replacement by first dictionary senses.

---

# 12. Supported Model Configurations

| Component | Default Configuration | Alternatives / Fallback | Hardware Verified |
| :--- | :--- | :--- | :--- |
| **ASR** | `faster-whisper==1.2.1` (`tiny`, CPU `int8`, `beam_size=5`, `vad_filter=True`) | Configurable model size, optional OpenAI Whisper fallback | Windows 11, i5-11400H, ~16 GB RAM (`ctranslate2==4.8.2`) |
| **Japanese NLP** | `spacy==3.7.5`, `ginza==5.2.0`, `ja-ginza==5.2.0`, `SudachiPy==0.6.11` | `Janome==0.5.0` fallback tokenizer (no dependency parse) | Executed locally |
| **Local LLM** | Ollama `/api/chat` (`LOCAL_LLM_MODEL=qwen3:4b`, `temperature=0.3`, `think=False`, JSON mode) | Any Ollama-compatible JSON-capable local model | Config frozen; live runtime **not present** on validation host (all live LLM benchmarks reported as `BLOCKED`) |

---

# 13. Evaluation Methodology & Empirical Benchmarks (`v1`)

Benchmarks live under `evaluation/` with provenance-tracked splits (`dev`, `regression`, `held_out`), frozen configuration (`evaluation/configs/frozen_v1.json`), strict denominators (accounting for missing/invalid/abstained cases without silent dropping), and machine-readable outputs under `reports/benchmarks/`.

> **Annotation & Execution Integrity:** Universal Dependencies `nlp_ud_gsd_v1` uses human-reviewed CC BY-SA 4.0 gold annotations (`dev=20`, `held_out=40`). All Rakushu-specific datasets (`nlp_knowledge_rakushu_v1`, `wsd_benchmark_v1`, `translation_reliability_v1`) use AI-provisional labels (`human_reviewed=false`) queued in `reports/validation/human-review-queue.md`. Live LLM configurations and multi-model ASR benchmarks are explicitly marked `BLOCKED` / `DEFERRED` where runtime dependencies are absent.

### 13.1 Tokenization, POS, Lemma, Reading & Dependency Parsing (`F02`, Held-Out `n=40` UD GSD Sentences)

| System / Mode | Token F1 | Aligned POS Acc | End-to-End POS Acc | Aligned Lemma Acc | Exact / Folded Reading Acc | UAS / LAS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ginza_raw` (SUW) | **0.9625** | **0.9857** | **0.9360** | 0.8288 | 0.8011 / 0.8412 | 0.8571 / 0.8411 |
| `rakushu_ginza_merged` | 0.8933 | 0.9468 | 0.8103 | 0.8259 | 0.8138 / 0.8491 | N/A |
| `janome_raw` | 0.9219 | 0.8049 | 0.7315 | **0.8347** | 0.7654 / 0.8000 | N/A (unsupported) |
| `rakushu_janome_merged` | 0.8186 | 0.8295 | 0.6293 | 0.8133 | **0.8190** / **0.8519** | N/A (unsupported) |

- Sentence segmentation (`NlpService.split_sentences` on `nlp_knowledge_rakushu_v1`): Dev F1 = `1.0000` (`n=20`), Regression F1 = `1.0000` (`n=10`), Held-Out F1 = `0.9600` (`n=34`, precision `0.9474`, recall `0.9730`; failure on greeting-comma split `すみません、駅はどこですか。`).

### 13.2 Hierarchical Knowledge Matching (`F02.3`, Held-Out `n=34`, AI-Provisional Ground Truth)

| Strategy | Untyped Span F1 | Typed Span F1 | Aligned Type Acc | Exact Match Rate | Unmatched Knowledge Rate | Overlap Error Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hierarchical Matcher** | **0.8606** | **0.8367** | **0.9804** | **0.2647** | **0.1322** | **0.0846** |
| **Dictionary-Only Baseline** | 0.8259 | 0.8097 | 0.9787 | 0.1176 | 0.1736 | 0.1429 |

### 13.3 Contextual WSD & F04 Candidate Validation

- **WSD Dataset (`wsd_benchmark_v1`, `n=64`, zero dev/held-out lemma overlap `0/29`)**:
  - Top-5 DB Candidate Coverage on answerable samples: **`1.0000`** (`16/16` dev, `6/6` regression, `32/32` held-out).
  - **Baseline `A_dictionary_first_sense`**: Overall strict answerable accuracy = `0.5556`, end-to-end accuracy = `0.5000`, missing-sense false acceptance rate = `1.0000` (`0/8` abstentions); Held-Out (`n=36`) strict answerable accuracy = `0.6563`, end-to-end accuracy = `0.5833`.
  - **Live LLM Ablations (`B`–`E`) & F04.5 Live Comparison**: `BLOCKED` (no local Ollama runtime installed on test host).
- **F04.5 Deterministic Adversarial Simulation (`n=21` synthetic scenarios, clearly separated from live inference)**:
  - `accepted_invalid_candidate_rate`: `0.0000` (invariant preserved pre- and post-F04).
  - `false_acceptance_rate` on missing-sense cases: reduced from `1.0000` (pre-F04) to `0.0000` (post-F04); missing-sense detection F1: `0.0000` -> `1.0000` (`4/4` TP); strict answerable accuracy: `0.5333` -> `0.8000`; bounded repair success rate: `0.7000` (`7/10` attempts, `17.07 ms` avg validator+repair overhead).

### 13.4 Translation Reliability Fault-Injection (`F05`, `10` Deterministic Scenarios, `12` Sentences Each)

> Fault injection verifies control-flow recovery mechanics and **must not** be interpreted as Vietnamese semantic translation quality (`chrF`/`SacreBLEU` remain unmeasured pending human VI reference translations).

| Configuration | Execution Mode | Avg Completion Rate | Total LLM Calls (10 Scenarios) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `B_fixed_chunking` | Deterministic Fault-Injection | `0.4333` | 30 | Fails on missing, duplicate, JSON error, timeout, collapse |
| `C_fixed_bounded_retry` | Deterministic Fault-Injection | `0.6333` | 39 | Recovers whole-batch invalid JSON & transient timeout |
| `D_adaptive_recovery` | Deterministic Fault-Injection | **`0.8917`** | 116 | Recovers 7/10 scenarios (`1.0000`), preserves `11/12` on persistent failure, caps outage via `LLM_ADAPTIVE_MAX_BATCH_CALLS` |
| Live `A`–`D` | Live Ollama | — | — | `BLOCKED` (no local Ollama runtime) |

---

# 14. Runtime Requirements, Configuration & Reproduction

### Prerequisites

- **Python**: `3.11.9` (pinned dependencies in `requirements.txt`)
- **System binary**: `ffmpeg` on `PATH` for audio extraction (`pydub` / `AsrService`)
- **Dictionaries**: SQLite databases under `data/` (`jmdict_1000_staging.db`, `dictionary.db`, `ginza_reference.db`)
- **Live LLM (optional for live endpoints/benchmarks)**: Local Ollama service (`LOCAL_LLM_URL`, default model `qwen3:4b`)

### Setup & Configuration

```bash
pip install -r requirements.txt
cp .env.example .env
```

### Verification & Benchmark Commands

```bash
# Fast deterministic test suite (excludes live Whisper/Ollama tests via RAKUSHU_RUN_LIVE_TESTS=0)
python scripts/run_fast_tests.py

# Deterministic offline runtime stages + FastAPI TestClient smoke verification
python scripts/run_live_smoke_test.py --offline-stages

# Full live 11-stage smoke test (requires local audio sample + running Ollama)
python scripts/run_live_smoke_test.py --full-live --media samples/japanese_podcast_10s.mp4

# Reproducible v1 benchmarks
python evaluation/runners/run_nlp_benchmark.py
python evaluation/runners/run_knowledge_benchmark.py
python evaluation/runners/run_wsd_benchmark.py --mode offline
python evaluation/runners/run_candidate_validation.py
python evaluation/runners/run_translation_reliability.py --mode fault-injection
```

---

# 15. Known Limitations

- **No local Ollama telemetry yet**: Live LLM ablations (`F03 B–E`), live pre/post F04 deltas, live translation reliability (`F05`), live latency/throughput (`F07`), and `F06` multi-model ASR benchmarks are `BLOCKED` or `DEFERRED`.
- **AI-provisional internal ground truth**: Only UD `nlp_ud_gsd_v1` has human-reviewed annotations; Rakushu knowledge, WSD, and Vietnamese reference labels await human review in `reports/validation/human-review-queue.md`.
- **Upstream NLP & dictionary gaps**: Adjacent-NOUN merging lowers UD Short-Unit-Word boundary F1 (`0.9625` -> `0.8933`), surface-only hierarchical matching misses conjugated multi-token grammar/phrases, occasional GiNZA POS tags (e.g., `浅く` -> `VERB`) drop dictionary candidates, and `staging_entries` lacks indexes on `(term, reading)` while still containing occasional untranslated English glosses.
- **Pipeline path & validation parity**: `pipeline_streamer.py` persists NLP JSON and pushes OOV candidates to `BACKEND_API_URL`, whereas `pipeline_runner.py` returns `PipelineResult` directly without pushing; `LlmOovValidator` is not wired into the automatic post-LLM loop; `BunsetsuService` loads a separate GiNZA model instance.

---

# 16. Repository Structure

```text
rakushu-engine/
├── src/
│   ├── api/
│   ├── models/
│   ├── pipeline/
│   ├── services/
│   └── utils/
├── evaluation/
│   ├── configs/
│   ├── datasets/
│   ├── metrics/
│   └── runners/
├── reports/
│   ├── benchmarks/
│   └── validation/
├── tests/
├── docs/
├── scripts/
├── samples/
├── data/
├── .github/workflows/
├── requirements.txt
├── .env.example
└── README.md
```

The repository also contains development tooling and workspace-specific engineering resources separated from runtime processing code.

---

# 17. Documentation

Architecture, validation reports, and engineering evidence are maintained under `docs/` and `reports/`:

- `docs/system-architecture.md` — Layered pipeline and responsibility boundaries
- `docs/code-standards.md` — Coding conventions and modular file guidelines
- `docs/nlp-llm-validation-report.md` — Full sprint completion matrix (`F01`–`F09`), empirical findings, and merge readiness
- `docs/engineering-notes.md` — Technical notes linking 26 ASR/NLP/WSD/LLM concepts directly to Rakushu source code
- `docs/portfolio-evidence.md` — Verified capabilities, negative findings, safe CV claims, and interview defense guide
- `reports/validation/human-review-queue.md` — Prioritized linguistic annotations awaiting human verification

---

# 18. Contributors

| Contributor | Responsibility |
| --- | --- |
| **Trần Hoàng Hòa** | Backend / System Development |
| **Trần Hoàng Huy** | Engine / NLP / LLM / System Development |

---

## Architecture at a Glance

```text
                         RAKUSHU
                            |
              +-------------+-------------+
              |                           |
              v                           v
        Rakushu API                Rakushu Engine
        Business Layer             Processing Layer
                                      |
                    +-----------------+-----------------+
                    |                 |                 |
                   ASR              NLP/Knowledge      LLM
                    |                 |                 |
                    +-----------------+-----------------+
                                      |
                                      v
                               OOV / Bunsetsu
                                      |
                                      v
                            Structured Learning Data
                                      |
                                      v
                             Rakushu Learning Platform
```

<p align="center">
  <b>Rakushu Engine</b><br>
  Japanese Language Processing Engine
</p>
