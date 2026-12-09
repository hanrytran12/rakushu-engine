# Human Linguistic Review Queue (F09.2)

- **Queue Version**: `1.0.0`
- **Completed Human Reviews**: `0`
- **Status Policy**: Every annotation below is AI-authored provisional, dictionary-derived, or flagged by an automated benchmark disagreement. No sample may be marked `HUMAN_VERIFIED` until a human annotator records an explicit decision in the `Human Correction` block.

---

## Summary by Uncertainty Category

| Category | Queued Items | Pending | Verified | Primary Source |
| :--- | ---: | ---: | ---: | :--- |
| 1. Ambiguous Japanese word senses | 2 | 2 | 0 | `evaluation/datasets/wsd_benchmark_v1.json` |
| 2. Candidate-missing examples (`NO_SUITABLE_CANDIDATE`) | 8 | 8 | 0 | `evaluation/datasets/wsd_benchmark_v1.json` |
| 3. Questionable dictionary mappings (`staging_entries`) | 4 | 4 | 0 | `data/jmdict_1000_staging.db` |
| 4. Japanese-to-Vietnamese reference translations | 6 | 6 | 0 | `evaluation/datasets/translation_reliability_v1.json` |
| 5. Uncertain grammar / phrase / compound labels | 6 | 6 | 0 | `evaluation/datasets/nlp_knowledge_rakushu_v1.json` |
| 6. Automated evaluation disagreements & cascades | 5 | 5 | 0 | `reports/benchmarks/nlp_evaluation_v1.json`, audit |
| **Total** | **31** | **31** | **0** | |

---

## 1. Ambiguous Japanese Word Senses

### HRQ-WSD-001 (`wsd_dev_020`)
- **Sample ID**: `wsd_dev_020` (`dev` split)
- **Japanese Source Text**: `彼女は長い話を始めた。` (target: `長い`)
- **Candidate Meanings / Expected Annotation**:
  - `t3-c1`: `dài (đoạn)`
  - `t3-c2`: `dài (thời gian)`
- **Proposed Gold Label**: `expected_state=AMBIGUOUS`, `accepted_candidate_ids=["t3-c1", "t3-c2"]`, `reference_meaning_vi="dài (độ dài nội dung hoặc thời gian)"`
- **Reason for Uncertainty**: Without extended discourse, "a long story/talk" can refer either to the length of the content or its duration in time.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm proposed` | `[   ] Override -> Approved IDs: ____________  Revised VI: ____________  Reviewer: ________  Date: ________`

### HRQ-WSD-002 (`wsd_regression_028`)
- **Sample ID**: `wsd_regression_028` (`regression` split)
- **Japanese Source Text**: `この店はいつも新しい本を置いている。` (target: `本`)
- **Candidate Meanings / Expected Annotation**:
  - `t6-c1`: `sách`
  - `t6-c2`: `cuốn sách`
  - `t6-c3`: `này`
  - `t6-c4`: `hiện tại`
  - `t6-c5`: `chính`
- **Proposed Gold Label**: `expected_state=AMBIGUOUS`, `accepted_candidate_ids=["t6-c1", "t6-c2"]`, `reference_meaning_vi="sách / cuốn sách"`
- **Reason for Uncertainty**: Both `t6-c1` (`sách`) and `t6-c2` (`cuốn sách`) are semantically overlapping Vietnamese equivalents for `本` here (while `c3`–`c5` are prefix senses for `hon-`). Confirm whether both should be accepted or one preferred.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm proposed` | `[   ] Override -> Approved IDs: ____________  Revised VI: ____________  Reviewer: ________  Date: ________`

---

## 2. Candidate-Missing Examples (`NO_SUITABLE_CANDIDATE`)

### HRQ-MIS-001 (`wsd_dev_017`)
- **Sample ID**: `wsd_dev_017` (`dev` split)
- **Japanese Source Text**: `大事な会議の前に友達へ電話を掛ける。` (target: `掛ける`)
- **Candidate Meanings / Expected Annotation**: `["t11-c1: treo"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="gọi (điện thoại)"`
- **Reason for Uncertainty**: `KnowledgeService.build_token_candidates(limit=5)` only surfaces `"treo"` (`hanging`); phone-call sense is absent in the DB candidate set.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Override -> Curator VI gloss to add: ____________  Reviewer: ________  Date: ________`

### HRQ-MIS-002 (`wsd_dev_018`)
- **Sample ID**: `wsd_dev_018` (`dev` split)
- **Japanese Source Text**: `先生の話が面白くてついメモを取る。` (target: `取る`)
- **Candidate Meanings / Expected Annotation**: `["t10-c1: lấy", "t10-c2: trao", "t10-c3: nhận", "t10-c4: chọn", "t10-c5: loại bỏ"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="ghi chép"`
- **Reason for Uncertainty**: Collocational sense "take (notes)" (`メモを取る -> ghi chép`) is missing from top-5 `staging_entries` candidates (`limit=5` ordered by row insertion).
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Override -> Note / Approved ID: ____________  Reviewer: ________  Date: ________`

### HRQ-MIS-003 (`wsd_dev_019`)
- **Sample ID**: `wsd_dev_019` (`dev` split)
- **Japanese Source Text**: `大勢の前でスピーチをして緊張で上がった。` (target: `上がっ`)
- **Candidate Meanings / Expected Annotation**: `["t11-c1: tăng lên", "t11-c2: vào (đặc biệt từ ngoài trời)", "t11-c3: vào trường học", "t11-c4: nổi lên khỏi nước", "t11-c5: nổi lên từ biển (ví dụ: xác chết)"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="run / hồi hộp"`
- **Reason for Uncertainty**: Psychological sense "get nervous / stage fright" (`上がる`) is omitted in the truncated top-5 candidate slice.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Override -> Note / Approved ID: ____________  Reviewer: ________  Date: ________`

### HRQ-MIS-004 (`wsd_regression_024`)
- **Sample ID**: `wsd_regression_024` (`regression` split)
- **Japanese Source Text**: `カードゲームを始める前にトランプをよく切る。` (target: `切る`)
- **Candidate Meanings / Expected Annotation**: `["t9-c1: cắt", "t9-c2: tách rời", "t9-c3: tắt (đèn)", "t9-c4: kết thúc cuộc trò chuyện", "t9-c5: rút vé"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="xào bài / trộn bài"`
- **Reason for Uncertainty**: Card-shuffling sense of `切る` is absent from top-5 candidates.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Override -> Note / Approved ID: ____________  Reviewer: ________  Date: ________`

### HRQ-MIS-005 (`wsd_held_out_030`)
- **Sample ID**: `wsd_held_out_030` (`held_out` split)
- **Japanese Source Text**: `彼は最近なんだか表情が暗い。` (target: `暗い`)
- **Candidate Meanings / Expected Annotation**: `["t10-c1: tối tăm"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="u ám / buồn bã"`
- **Reason for Uncertainty**: `staging_entries` row `1154330` lists only `tối tăm` despite English gloss `2. depressed; dispirited` — confirm whether `tối tăm` should be rejected for facial expression / mood contexts.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Accept t10-c1 or propose gloss: ____________  Reviewer: ________  Date: ________`

### HRQ-MIS-006 (`wsd_held_out_061`)
- **Sample ID**: `wsd_held_out_061` (`held_out` split)
- **Japanese Source Text**: `風邪を引いてしまって学校を休んだ。` (target: `引い`)
- **Candidate Meanings / Expected Annotation**: `["t3-c1: kéo", "t3-c2: hút"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="bị (cảm)"`
- **Reason for Uncertainty**: `引く` in `風邪を引く` means "catch (a cold)", not physical pulling (`kéo`) or smoking/inhaling (`hút`); also check whether `風邪を引く` should be curated as a `PHRASE`.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Recommend PHRASE entry? ____________  Reviewer: ________  Date: ________`

### HRQ-MIS-007 (`wsd_held_out_062`)
- **Sample ID**: `wsd_held_out_062` (`held_out` split)
- **Japanese Source Text**: `新しい仕事に就くことにした。` (target: `就く`)
- **Candidate Meanings / Expected Annotation**: `["t4-c1: ngồi", "t4-c2: lên ngôi", "t4-c3: bắt đầu hành trình", "t4-c4: học nghề"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="nhận việc / làm (nghề)"`
- **Reason for Uncertainty**: Closest candidate `học nghề` ("apprenticeship") distorts `仕事に就く` ("take up employment / start a job").
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Override -> Approved ID / gloss: ____________  Reviewer: ________  Date: ________`

### HRQ-MIS-008 (`wsd_held_out_064`)
- **Sample ID**: `wsd_held_out_064` (`held_out` split)
- **Japanese Source Text**: `ここは常に手が回らないほど忙しい。` (target: `手`)
- **Candidate Meanings / Expected Annotation**: `["t5-c1: tay", "t5-c2: cánh tay", "t5-c3: tay cầm", "t5-c4: người làm việc", "t5-c5: nỗ lực"]`
- **Proposed Gold Label**: `expected_state=NO_SUITABLE_CANDIDATE`, `accepted_candidate_ids=[]`, `reference_meaning_vi="nhân lực / sự xoay xở"`
- **Reason for Uncertainty**: Idiomatic expression `手が回らない` ("unable to cope/attend to"). Confirm whether token-level `t5-c4` (`người làm việc`) is acceptable or should stay `NO_SUITABLE_CANDIDATE` / phrase.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `[   ] Confirm NO_SUITABLE_CANDIDATE` | `[   ] Override -> Approved ID / phrase: ____________  Reviewer: ________  Date: ________`

---

## 3. Questionable Dictionary Mappings (`data/jmdict_1000_staging.db`)

### HRQ-DIC-001 (`staging_entries#1237680` — `狭い`)
- **Sample ID**: `staging_entries#1237680`
- **Japanese Source Text**: `狭い` (`せまい`, `adjective (keiyoushi)`)
- **Candidate Meanings / Expected Annotation**: Current `meaning_vi`: `"narrow; hẹp"` | `gloss_en`: `"1. narrow; confined; small; cramped; 2. limited; narrow-minded; confining;"`
- **Proposed Gold Label**: `"hẹp; chật hội; hạn hẹp"` (remove untranslated English `"narrow"`)
- **Reason for Uncertainty**: First semicolon-delimited candidate returned to learners/LLMs is raw English `"narrow"` (`status='DONE'`).
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `Approved meaning_vi: _________________________________  Reviewer: ________  Date: ________`

### HRQ-DIC-002 (`staging_entries#1456360` — `読む`)
- **Sample ID**: `staging_entries#1456360`
- **Japanese Source Text**: `読む` (`よむ`, `Godan verb with 'mu' ending, transitive verb`)
- **Candidate Meanings / Expected Annotation**: Current `meaning_vi`: `"đọc; recite; đoán; đọc thấu tâm tư"`
- **Proposed Gold Label**: `"đọc; ngâm / tụng; đoán; đọc thấu tâm tư"` (replace untranslated English `"recite"`)
- **Reason for Uncertainty**: Second candidate contains untranslated English `"recite"`.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `Approved meaning_vi: _________________________________  Reviewer: ________  Date: ________`

### HRQ-DIC-003 (`staging_entries#1265070` — `古い`)
- **Sample ID**: `staging_entries#1265070`
- **Japanese Source Text**: `古い` (`ふるい`, `adjective (keiyoushi)`)
- **Candidate Meanings / Expected Annotation**: Current `meaning_vi`: `"mòn mỏi"` | `gloss_en`: `"1. old; aged; ancient; antiquated; antique; timeworn; 2. long; since long ago..."`
- **Proposed Gold Label**: `"cũ; xưa; lâu đời; lỗi thời"`
- **Reason for Uncertainty**: Single gloss `"mòn mỏi"` is semantically mismatched against all 5 English senses (`old/ancient/outmoded`) and causes downstream errors on sentences like `古い橋の下`.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `Approved meaning_vi: _________________________________  Reviewer: ________  Date: ________`

### HRQ-DIC-004 (`staging_entries#1154330` — `暗い`)
- **Sample ID**: `staging_entries#1154330`
- **Japanese Source Text**: `暗い` (`くらい`, `adjective (keiyoushi)`)
- **Candidate Meanings / Expected Annotation**: Current `meaning_vi`: `"tối tăm"` | `gloss_en`: `"1. dark; gloomy; ... 2. depressed; dispirited ... 6. unfamiliar (with); ignorant (of)"`
- **Proposed Gold Label**: `"tối tăm; u ám / buồn bã; mù mờ / không rành"`
- **Reason for Uncertainty**: Multi-sense adjective collapsed to a single physical-darkness gloss.
- **Review Status**: `PENDING_HUMAN_REVIEW`
- **Human Correction**: `Approved meaning_vi: _________________________________  Reviewer: ________  Date: ________`

---

## 4. Japanese-to-Vietnamese Reference Translations (`translation_reliability_v1`)

> None of the 6 self-created transcripts currently have human-reviewed Vietnamese reference translations, so chrF/chrF++/SacreBLEU remain unmeasured.

| Queue ID | Sample ID | Split / Group | Length | Japanese Excerpt (Sentence 1) | Proposed Action | Review Status | Human Reference File / Notes |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `HRQ-TR-001` | `tr_short_dev_01` | `dev` / `short` | 4 sents (57 chars) | `皆さん、こんにちは。` | Author 4 human VI reference lines | `PENDING_HUMAN_REVIEW` | `[   ] Ref added at: ____________` |
| `HRQ-TR-002` | `tr_medium_dev_01` | `dev` / `medium` | 12 sents (285 chars) | `こんにちは、健太です。` | Author 12 human VI reference lines | `PENDING_HUMAN_REVIEW` | `[   ] Ref added at: ____________` |
| `HRQ-TR-003` | `tr_long_dev_01` | `dev` / `long` | 32 sents (1159 chars) | `第1文として、日本語の会話練習では文脈を意識することが重要です。` | Author/verify 32 VI reference lines | `PENDING_HUMAN_REVIEW` | `[   ] Ref added at: ____________` |
| `HRQ-TR-004` | `tr_short_eval_01` | `held_out` / `short` | 4 sents (59 chars) | `昨日の会議お疲れ様でした。` | Author 4 held-out VI reference lines | `PENDING_HUMAN_REVIEW` | `[   ] Ref added at: ____________` |
| `HRQ-TR-005` | `tr_medium_eval_01` | `held_out` / `medium` | 12 sents (278 chars) | `佐藤さん、おはようございます。` | Author 12 held-out VI reference lines | `PENDING_HUMAN_REVIEW` | `[   ] Ref added at: ____________` |
| `HRQ-TR-006` | `tr_long_eval_01` | `held_out` / `long` | 32 sents (880 chars) | `皆さん、こんばんは。今夜のラジオでは地方移住とリモートワークについて語ります。` | Author 32 held-out multi-speaker VI refs | `PENDING_HUMAN_REVIEW` | `[   ] Ref added at: ____________` |

---

## 5. Uncertain Grammar, Phrase & Compound Labels (`nlp_knowledge_rakushu_v1`)

| Queue ID | Sample ID | Split | Japanese Source Text | Matcher Output vs Proposed Gold Label | Reason for Uncertainty | Review Status | Human Correction |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `HRQ-KM-001` | `rakushu_nlp_022` | `regression` | `約束を破るわけにはいきませんでした。` | Predicted: `約束を破る[PHRASE]`, `わけにはいきません[PHRASE]`, `でした[GRAMMAR]` vs Proposed: `約束[WORD]`, `破る[WORD]`, `わけにはいきませんでした[GRAMMAR]` | Conjugated grammar pattern split across `PHRASE` + `GRAMMAR`; matcher also grabbed colocational phrase `約束を破る`. | `PENDING_HUMAN_REVIEW` | `Approved spans: ____________________` |
| `HRQ-KM-002` | `rakushu_nlp_023` | `regression` | `いつもお世話になっております。` | Predicted: `いつもお世話[OOV]`, `なっ[WORD]`, `ております[GRAMMAR]` vs Proposed: `いつも[WORD]`, `世話になっております[PHRASE]` | `NlpService` adjacent-NOUN merge fused `いつも` + `お` + `世話` into `いつもお世話` (`OOV`). | `PENDING_HUMAN_REVIEW` | `Approved spans: ____________________` |
| `HRQ-KM-003` | `rakushu_nlp_027` | `regression` | `佐藤さんと田中さんは新宿駅で会った。` | Predicted: `佐藤さん[OOV]`, `田中さん[OOV]`, `新宿駅[OOV]`, `会っ[WORD]` vs Proposed: `佐藤[WORD]`, `田中[WORD]`, `新宿駅[WORD]`, `会っ[WORD]` | Adjacent-NOUN merge joined surname + honorific `-さん` (`佐藤さん`) causing OOV false positives; `新宿駅` also absent from staging dictionary. | `PENDING_HUMAN_REVIEW` | `Approved OOV policy: _______________` |
| `HRQ-KM-004` | `rakushu_nlp_030` | `regression` | `まだ決めていません。もう少し考えます。` | Predicted includes `もう少し[PHRASE]` vs Proposed `もう少し[WORD]` | Dictionary vs phrase classification conflict for `もう少し`. | `PENDING_HUMAN_REVIEW` | `PHRASE or WORD? ____________________` |
| `HRQ-KM-005` | `rakushu_nlp_032` | `held_out` | `子供たちが公園で遊んでいる。` | Predicted includes `子供たち[COMPOUND_WORD]` vs Proposed `子供[WORD]` | Plural suffix `-たち` merged as NOUN and matched `compound_words`. Confirm desired learner granularity. | `PENDING_HUMAN_REVIEW` | `COMPOUND or WORD? __________________` |
| `HRQ-KM-006` | `rakushu_nlp_034` | `held_out` | `すみません、駅はどこですか。` | Predicted: `すみません[PHRASE]`, `駅[WORD]`, `どこ[WORD]`, `ですか[PHRASE]` vs Proposed: `すみません[WORD]`, `駅[WORD]`, `どこ[WORD]` | Phrase layer matched `すみません` and `ですか` differently from word-level annotation; also triggers comma sentence split. | `PENDING_HUMAN_REVIEW` | `Approved units: ____________________` |

---

## 6. Automated Evaluation Disagreements & Upstream Cascades

| Queue ID | Sample ID | Stage of Disagreement | Observed Disagreement | Reason / Impact | Review Status | Human Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `HRQ-DIS-001` | `rakushu_nlp_034` | `SEGMENTATION` | Expected `["すみません、駅はどこですか。"]` vs `NlpService.split_sentences` -> `["すみません。", "駅はどこですか。"]` | Greeting comma heuristic converts `、` after `すみません` into `。` and splits one utterance into two sentences. | `PENDING_HUMAN_REVIEW` | `[   ] Keep split` / `[   ] Disable comma split` |
| `HRQ-DIS-002` | `audit_asaku_verb` | `POS_LEMMA` -> `CANDIDATE_GEN` | Sentence `"腕の傷が浅くて安心した。"` -> GiNZA tags `浅く` as `VERB` (`lemma=浅い`), whereas `staging_entries` only stores `浅い` as `adjective (keiyoushi)`. | `_candidate_pos_matches` drops all 9 `浅い` adjective candidates (`tokens_with_candidates` omits `浅く` completely). | `PENDING_HUMAN_REVIEW` | `Approve POS fallback? ______________` |
| `HRQ-DIS-003` | `ud_gsd_held_out_04` | `POS_LEMMA` + `TOKENIZATION` | `"カンパ集める"`: GiNZA mapped `カンパ` to `VERB` (UD `NOUN`), plus adjacent NOUN merging dropped boundary F1 `0.8800 -> 0.6957`. | Upstream tokenization/POS mismatch relative to UD GSD Short Unit Words. | `PENDING_HUMAN_REVIEW` | `Approve benchmark SUW policy? _______` |
| `HRQ-DIS-004` | `ud_gsd_held_out_05` | `POS_LEMMA` | `"しかし,心配には及ばないようです。"`: GiNZA mapped `心配` -> `ADJECTIVE` (UD `NOUN`), `に` -> `AUX_VERB` (UD `PARTICLE`). | Multi-category tag mismatch under `GINZA_POS_MAP` (`AUX` vs `ADP` on copula/particle `に`). | `PENDING_HUMAN_REVIEW` | `Confirm UD mapping? _______________` |
| `HRQ-DIS-005` | `ud_gsd_reading_convention` | `POS_LEMMA` (Reading) | `giNZA` orthographic `タカイ/ヘンコウ` vs `UD UnidicInfo[4]` phonological `ヘンコー/オーキイ`. | Held-out GiNZA reading accuracy rises from `0.8011` exact to `0.8412` when folding long vowel `ー`. Confirm preferred learner reading convention. | `PENDING_HUMAN_REVIEW` | `[   ] Orthographic` / `[   ] Phonological` |
