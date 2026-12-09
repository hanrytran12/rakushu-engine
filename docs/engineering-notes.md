# Rakushu Engine — Engineering & Applied AI Notes (F09.5)

This document links 26 core ASR, Japanese NLP, WSD, and LLM-systems concepts directly to their actual implementation, invariants, and empirical measurements in **Rakushu Engine**.

---

## 1. Speech Processing & ASR

### 1.1 Automatic Speech Recognition (`src/services/asr_service.py`)
- **Implementation**: `AsrService` wraps audio extraction (`extract_audio` -> normalized 16 kHz mono WAV via `ffmpeg`/`pydub`), Japanese transcription (`transcribe`), pause-based punctuation segmentation (splitting at inter-word gaps `>= 0.65s`), optional OpenAI fallback, and deterministic domain post-fixes (`話しします` -> `話します`, `ポッドケスト` -> `ポッドキャスト`).
- **Engineering audit finding**: Hardcoded string fixes mask acoustic confusions on the repository's short sample clip and should be separated from benchmarked raw hypotheses (`evaluate_asr_predictions`).

### 1.2 Whisper and Faster-Whisper Inference (`faster-whisper==1.2.1`)
- **Implementation**: `AsrService` instantiates `WhisperModel` from `faster-whisper` and reuses loaded models through module-level cache `_MODEL_CACHE` (default `model_size="tiny"`).
- **Trade-off**: CTranslate2 replaces the raw PyTorch execution graph with fused attention/FFN kernels and weight quantization, lowering cold-start RAM pressure while keeping output tokens equivalent up to numeric precision.

### 1.3 INT8 Inference (`ctranslate2==4.8.2`)
- **Implementation**: `WhisperModel(self.model_size, device="cpu", compute_type="int8")`.
- **Why here**: The target validation laptop has ~16 GB system RAM and a 4 GB VRAM GPU (`RTX 3050 Laptop`). Running INT8 on CPU avoids VRAM contention when local Ollama models run concurrently or when deploying CPU-only containers, at the cost of small quantization drift that must be measured rather than assumed lossless.

### 1.4 Voice Activity Detection (`vad_filter=True`)
- **Implementation**: `AsrService.transcribe` passes `vad_filter=True` to suppress silent spans before decoding.
- **Benefit & risk**: VAD reduces wasted decoder compute and curbs Whisper repetition loops during music/silence gaps, but overly aggressive silence thresholds can clip trailing Japanese particles (`ね`, `よ`, `か`) or quiet aizuchi.

### 1.5 Beam Search (`beam_size=5`)
- **Implementation**: `model.transcribe(..., language="ja", beam_size=5, vad_filter=True, word_timestamps=True)`.
- **Trade-off**: Beam width 5 explores multiple top hypotheses per decoding step vs greedy (`beam_size=1`), improving recognition of homophonous Japanese kanji-kana sequences at proportionally higher CPU decode latency.

### 1.6 Character Error Rate (`evaluation/metrics/asr_metrics.py`)
- **Implementation**: `character_error_rate` computes character-level Levenshtein `(substitutions + deletions + insertions) / ref_chars`. `compute_asr_metrics` reports BOTH `raw_cer` and `normalized_cer` (using `normalize_japanese_asr_text`: NFKC width folding + explicit punctuation stripping `JAPANESE_PUNCT_RE`).
- **Why CER instead of WER for Japanese**: Japanese does not separate words with whitespace. A Word Error Rate depends heavily on which tokenizer segmented the reference and hypothesis; CER is tokenizer-independent and reproducible.

### 1.7 Real-Time Factor (`evaluation/runners/run_asr_benchmark.py`)
- **Definition**: $\text{RTF} = \frac{\text{inference\_sec}}{\text{audio\_duration\_sec}}$ ($\text{RTF} < 1.0$ means faster than real-time playback).
- **Stage separation**: `run_live_asr_sample` measures `extract_sec`, cold `model_load_sec`, and warm decoding `inference_sec` separately so cold weights loading does not disguise streaming decode cost. Multi-model ASR comparison (`F06`) is currently `DEFERRED`; CER/RTF aggregation utilities are unit-tested (`tests/test_benchmark_runners.py`).

---

## 2. Japanese Morphological & Syntactic Analysis

### 2.1 Japanese Morphological Analysis (`src/services/nlp_service.py`)
- **Implementation**: `NlpService` loads a primary `ja_ginza` (`ginza==5.2.0`, `ja-ginza==5.2.0`, `SudachiPy==0.6.11`) `spacy` pipeline and provides `Janome==0.5.0` as fallback (`_JANOME_TOKENIZER`). `analyze_json` serializes GiNZA attributes while caching docs in `_ginza_doc_cache`.
- **Audit finding**: `_ginza_doc_cache` is an unbounded Python dict across process lifetime and should use bounded LRU eviction in long-lived workers.

### 2.2 Japanese Tokenization (`_tokenize_ginza`, `_tokenize_janome`)
- **Behavior**: Both `_tokenize_ginza` and `_tokenize_janome` intentionally merge adjacent `NOUN` tokens (e.g., compound nouns) into a single `TokenModel`.
- **Empirical finding (`F02`)**: On `nlp_ud_gsd_v1` held-out (`n=40`, human-reviewed UD Japanese-GSD Short Unit Words), **raw GiNZA** achieves Token Boundary F1 **`0.9625`** (Precision `0.9759`, Recall `0.9495`), whereas **Rakushu noun-merged GiNZA** drops to F1 **`0.8933`** (Janome raw: `0.9219`, Rakushu noun-merged Janome: `0.8186`). While noun merging captures compounds like `新宿駅` or `大量虐殺`, it also merges `いつも` + `お` + `世話` into `いつもお世話` (`OOV`) and `佐藤` + `さん` into `佐藤さん` (`OOV`) in `nlp_knowledge_rakushu_v1`.

### 2.3 POS Tagging (`GINZA_POS_MAP`, `JANOME_POS_MAP`, `evaluation/metrics/alignment.py`)
- **Alignment rule**: `align_tokens_by_offsets` aligns predicted and reference tokens strictly by `(start_char, end_char)` spans rather than array index so tokenization drift never shifts downstream POS scores.
- **Tagset divergence & accuracy**: `NlpService.GINZA_POS_MAP` maps UD `PRON`, `NUM`, `SYM` to `OTHER`, whereas `JANOME_POS_MAP` groups `名詞-代名詞` and `名詞-数` under `名詞 -> NOUN`. Held-out UD GSD (`n=40`):
  - GiNZA raw: `pos_accuracy_aligned = 0.9857`, `pos_accuracy_end_to_end = 0.9360`.
  - Janome raw: `pos_accuracy_aligned = 0.8049`, `pos_accuracy_end_to_end = 0.7315`.
- **Failure cascade confirmed**: On `"腕の傷が浅くて安心した。"`, GiNZA tags `浅く` as `VERB` (`lemma=浅い`), causing `KnowledgeService._candidate_pos_matches` to discard all 9 `浅い` adjective dictionary entries.

### 2.4 Lemmatization & Reading Normalization
- **Lemmatization**: Recovers dictionary base forms (`食べた -> 食べる`, `広かった -> 広い`). On UD held-out, aligned lemma accuracy is `0.8288` (GiNZA raw) and `0.8347` (Janome raw), with differences driven mainly by auxiliary/copula canonicalization (`だ` vs `です`) and katakana variants.
- **Reading convention**: `UD_Japanese-GSD` `UnidicInfo[4]` stores **phonological pronunciation** (e.g., `ヘンコー`), whereas `ginza.reading_form(t, True)` returns **orthographic kana** (`ヘンコウ`). `run_nlp_benchmark.py` reports both exact reading (`0.8011` held-out GiNZA raw) and long-vowel folded accuracy (`0.8412`).

### 2.5 Dependency Parsing
- **Implementation**: GiNZA predicts per-token Universal Dependencies syntactic heads (`head`, `dep`) across sentences. `NlpService.analyze_json` exports `head_absolute` and clause heads consumed by `/api/v1/nlp/bunsetsu`.
- **Empirical metric**: Held-out UD GSD character-span aligned scores for GiNZA raw are **`UAS = 0.8571`**, **`LAS = 0.8411`**. Because Janome does not predict syntactic dependencies, `evaluation/runners/run_nlp_benchmark.py` keeps Janome UAS/LAS `null` rather than fabricating unsupported comparisons.

### 2.6 Bunsetsu (`src/services/bunsetsu_service.py`, `src/services/bunsetsu_graph_service.py`)
- **Concept**: A *bunsetsu* (文節) is a minimal Japanese syntactic chunk consisting of one content word (*jiritsugo*) plus zero or more attached functional particles/auxiliaries (*fuzokugo*).
- **Implementation**: `BunsetsuService.group_bunsetsu` groups tokens using `bunsetsu_bi_label` (`B`/`I`) and maps resolved `token_meanings`; `BunsetsuGraphService.build` constructs inter-bunsetsu `relations` and sentence `roots` from `head_absolute` and `bunsetsu_position_type`.
- **Audit finding**: `BunsetsuService` loads a separate `spacy.load("ja_ginza")` pipeline independent of `NlpService._GINZA_NLP` (doubling model memory) and retains legacy `PHRASE_TRANSLATIONS` specific to `japanese_podcast_10s.mp4`.

---

## 3. Knowledge Matching & Dictionary-Constrained WSD

### 3.1 Hierarchical Knowledge Matching (`src/services/hierarchical_matcher.py`, `src/services/knowledge_service.py`)
- **Architecture**: Greedy multi-token longest-match sliding window (`min(n, 8)` down to `2` tokens) scanning local SQLite tables in fixed precedence: **`GRAMMAR` -> `PHRASE` -> `COMPOUND_WORD`**, followed by single-token `COMPOUND_WORD`, then `WORD`/`OOV` (filtering non-lexical punctuation, particles, and auxiliary verbs via `_is_nonlexical_token`).
- **Benchmark (`F02.3`, held-out `n=34`, AI-provisional ground truth)**: Hierarchical matching reaches Typed Span F1 **`0.8367`** (vs Dictionary-Only baseline **`0.8097`**) and halves overlap errors (`0.0846` vs `0.1429`).
- **Known limitation**: Window matching joins raw surface forms (`"".join(...)`), so conjugated/polite forms like `わけにはいきませんでした` miss citation-form grammar entries or fragment into overlapping phrases (`約束を破る[PHRASE]` + `わけにはいきません[PHRASE]`).

### 3.2 Word Sense Disambiguation (`token_key`, `candidate_id`, `wsd_benchmark_v1`)
- **Formulation**: Instead of free-form glossing or post-hoc string alignment, Rakushu Engine assigns each content token an occurrence-unique `token_key` (`t1`, `t2`, ...) and a UUID `token_id`, then asks the LLM to select a server-owned `candidate_id` (`t1-c1`, ...) for that occurrence.
- **Empirical baseline (`Config A: A_dictionary_first_sense`)**: Selecting the first row returned from SQLite achieves only **`0.5556`** strict answerable accuracy overall (`0.6563` held-out `n=32`), **`0.5000`** overall end-to-end WSD accuracy (`0.5833` held-out), and **`1.0000`** false-acceptance rate on missing senses (`8/8` wrong accepts).

### 3.3 Candidate Generation Coverage (`KnowledgeService.build_token_candidates`)
- **Bottleneck principle**: Upstream recall strictly bounds downstream WSD ceiling — an LLM cannot choose a true sense that never entered its candidate list.
- **Implementation facts**: `lookup_candidates` queries `data/jmdict_1000_staging.db` (`staging_entries`, 190,053 rows, unordered `rowid` limit `5`, **no SQL indexes on `term`/`reading`**, which caused ~1.2 s cold candidate lookup in smoke checks). Meanwhile `wsd_benchmark_v1` achieves `1.0000` top-5 coverage on all `54` answerable occurrences alongside `8` deliberate `NO_SUITABLE_CANDIDATE` occurrences (`電話を掛ける`, `メモを取る`, `風邪を引く`, ` expressions like 表情が暗い`).

### 3.4 Knowledge-Grounded Generation vs Vector RAG
- **Distinction**: Rakushu Engine performs **deterministic relational knowledge grounding** (lookup over curated SQLite `staging_entries`, `grammar`, `phrases`, `compound_words`), NOT dense embedding similarity search or free-text chunk retrieval.
- **Invariants & data defects**: Final learner meanings are looked up by `candidate_id` from the server-owned candidate list, never trusted from unconstrained LLM text. Auditing `staging_entries` also exposed upstream lexical defects queued for human curation (untranslated English first gloss `狭い -> "narrow; hẹp"`, `読む -> "... recite ..."`, narrow gloss `古い -> "mòn mỏi"`).

### 3.5 Structured Output Validation (`src/services/candidate_resolver.py`)
- **`CandidateResolver.resolve`** enforces six hard checks per sentence:
  1. `sentence_number` scope match (rejects cross-sentence leakage).
  2. `token_key` existence & uniqueness (`duplicate_key_count` incremented on repeated keys).
  3. Token ownership (`candidate["token_id"] == token.token_id`).
  4. Strict `(token_key, candidate_id)` membership in server-supplied candidates.
  5. Surface sanity (`selected_token == token.surface` when provided by the model).
  6. **Repeated-surface bleed protection (`build_legacy_meanings`)**: Omits the backward-compatible surface key `legacy[surface]` whenever multiple occurrences of the same surface (e.g., two `高い` tokens) have conflicting senses or any occurrence is non-`VALID`.

### 3.6 Candidate Abstention & Resolution States (`src/models/candidate_resolution.py`)
- **`CandidateResolutionState`**: `VALID`, `INVALID_CANDIDATE`, `NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, `UNRESOLVED`.
- **Pre-F04 flaw vs F04 fix**: Earlier prompts in `src/services/llm_service.py` pressured the model to force-pick a candidate when uncertain, and sentence-level fallback silently substituted `cands[0]["meaning"]`. F04 updated batch and single-sentence prompts to allow explicit abstention (`NO_SUITABLE_CANDIDATE`, `AMBIGUOUS`, `UNRESOLVED`), removed silent first-candidate fallback, and quarantined `NO_SUITABLE_CANDIDATE` entries inside `SentenceResolutionReport.missing_sense_records` instead of polluting `oov_candidates` or dictionary tables.

### 3.7 Hallucination Mitigation — Exact Boundaries
- **What `CandidateResolver` guarantees**: **`accepted_invalid_candidate_rate = 0.0`**. Fabricated `candidate_id`s, cross-token ID theft, and malformed outputs cannot enter accepted `VALID` meanings or legacy `meaning_vi` maps.
- **What it does NOT guarantee**: Deterministic validation cannot detect *semantic mis-selection among valid candidate IDs* (picking `t1-c1: "treo"` instead of abstaining or picking a subtle sense) or inaccuracies in unconstrained Vietnamese full-sentence translations (`translation_vi`). Only semantic benchmarks + human verification can measure those.

---

## 4. Chunking, Recovery & Evaluation Methodology

### 4.1 Adaptive Chunking (`src/services/llm_service.py`)
- **`build_translation_chunks`** groups consecutive sentences within character/sentence bounds, then `translate_chunk` calls `_split_chunk_items_by_budget` enforcing `LLM_CHUNK_MAX_SENTENCES=4` and `LLM_CHUNK_PROMPT_PAYLOAD_MAX_CHARS=7000` over compact JSON items (`_compact_chunk_prompt_items` strips `gloss_en`/`token`/`lemma` metadata before serialization).
- **`_call_llm`** switches Ollama context window dynamically (`LLM_NUM_CTX=4096`, `LLM_LONG_PROMPT_NUM_CTX=8192` when prompt length `> LLM_LONG_PROMPT_THRESHOLD_CHARS=8000`) with `think=False`, `stream=False`, `format="json"`, `temperature=0.3`. Notice default `LLM_TIMEOUT=3600.0`s is dangerously permissive in production and `pipeline_streamer.py` hardcodes `timeout=500` on backend OOV sync.

### 4.2 Targeted Retries (`repair_token_selections`, `_translate_chunk_batch`)
- **Bounded budget design**:
  - `LLM_CANDIDATE_REPAIR_MAX_ATTEMPTS=1` caps F04 invalid/missing-key repair to at most one targeted call on recoverable tokens only (`recoverable_token_keys`), explicitly preserving already `VALID`, `NO_SUITABLE_CANDIDATE`, and `AMBIGUOUS` decisions (`src/pipeline/candidate_resolution_helper.py`).
  - `_new_adaptive_budget()` caps chunk recovery at **`LLM_ADAPTIVE_MAX_SPLIT_DEPTH=4`** and **`LLM_ADAPTIVE_MAX_BATCH_CALLS=16`**, preventing exponential LLM retry explosions on outages (`10_retry_and_budget_exhaustion`).

### 4.3 Partial-Result Recovery (`_translate_chunk_adaptive`)
- **Collapse & missing-sentence recovery**: `_find_translation_collapse_groups` detects identical normalized `translation_vi` outputs across distinct Japanese source sentences and retries collapsed sentences individually (`collapse_retries`).
- **Task 4 correctness fix**: Previously, `_translate_chunk_adaptive` returned `parsed` immediately if any collapsed sentence failed individual recovery, stranding other merely missing sentences in the same batch without retry or split. Tracking `collapse_rejected` separately fixed that early return so missing sibling sentences still recover (`08_repeated_translation_collapse_plus_missing` jumped from `0.7500` to `1.0000` in fault injection).
- **Resilience vs live quality**: Fault injection across 10 deterministic scenarios yielded mean sentence completion **`0.8917`** (`D_adaptive_recovery`, `116` calls) vs **`0.6333`** (`C_fixed_bounded_retry`, `39` calls) vs **`0.4333`** (`B_fixed_chunking`, `30` calls), while preserving `11/12` valid sentences under persistent partial failure (`07_partial_persistent_failure`). Live Ollama inference remains `BLOCKED` and must not be conflated with synthetic fault injection.

### 4.4 Accuracy vs Coverage (`evaluation/metrics/classification.py`)
- Introducing abstention creates a direct trade-off between **accuracy among accepted selections** and **valid selection coverage**:
  - Increasing abstention improves `accuracy_among_accepted` on ambiguous/under-covered tokens (`1.0000` vs `0.5714` in `F04.5` adversarial simulation) and drives missing-sense `false_acceptance_rate` from `1.0000` -> `0.0000`.
  - Overly timid models hurt `false_abstention_rate` and shrink `valid_selection_coverage`. Reporting both together prevents hiding low coverage behind high conditional precision.

### 4.5 Strict vs Conditional Metrics (`strict_and_conditional_wsd_metrics`, `evaluate_token_predictions`)
- **Denominator rule**:
  - `pos_accuracy_aligned` (denominator = aligned tokens only) overstates system quality when tokenization breaks; `pos_accuracy_end_to_end` (denominator = all gold tokens) captures both segmentation and tagging errors (`0.9857` aligned vs `0.9360` end-to-end on GiNZA raw; `0.9468` vs `0.8103` on merged GiNZA).
  - Similarly, `strict_answerable_accuracy` and `end_to_end_wsd_accuracy` retain every invalid, unresolved, missing-output, and mis-abstained sample in the denominator, while `conditional_accuracy_given_gold_present` measures model skill *conditioned* on candidate generation succeeding.

### 4.6 Inference Latency & Throughput (`evaluation/runners/run_llm_performance.py`)
- **`parse_ollama_response_metrics`** extracts nanosecond counters from non-streaming Ollama `/api/chat` responses:
  - Cold-start overhead: `model_load_ms = load_duration / 1e6` (`summarize_llm_performance_runs` segregates `run_type == "cold"` vs `"warm"`).
  - **Prompt vs generation throughput**: `prompt_tokens_per_sec` (prefill speed on `prompt_eval_count / prompt_eval_duration`) vs `generation_tokens_per_sec` (decode speed on `eval_count / eval_duration`).
  - **Strict TTFT integrity**: `_call_llm` runs with `stream=False`, so **`ttft_ms` is explicitly locked to `None`** (`run_llm_performance.py` line 50, verified by `tests/test_benchmark_runners.py`) — never approximated from `prompt_eval_duration`.
