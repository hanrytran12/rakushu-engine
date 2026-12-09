"""Builds versioned NLP/Knowledge (F02), WSD (F03), and Translation (F05) datasets."""
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.schemas import compute_lemma_overlap, validate_dataset_payload
from src.models import SubtitleSegment
from src.services.knowledge_service import KnowledgeService
from src.services.nlp_service import NlpService

DATASETS_DIR = os.path.join(ROOT_DIR, "evaluation", "datasets")


def _span_item(text: str, surface: str, unit_type: str, occurrence: int = 1) -> Dict[str, Any]:
    start = -1
    cursor = 0
    for _ in range(occurrence):
        start = text.find(surface, cursor)
        if start == -1:
            raise ValueError(f"Surface {surface!r} (occ={occurrence}) not found in {text!r}")
        cursor = start + len(surface)
    return {"surface": surface, "unit_type": unit_type, "start": start, "end": start + len(surface)}


def build_nlp_knowledge_dataset() -> Dict[str, Any]:
    # 64 curated samples across all 14 linguistic categories + multi-sentence & matching edge cases.
    # Gold spans intentionally include inflected grammar/phrase/compound forms, overlapping candidates,
    # repeated tokens, proper nouns, and OOV terms so real matcher strengths & gaps are measured.
    specs: List[Tuple[str, str, str, List[str], List[Tuple[str, str, int]], str]] = [
        # --- DEV (20) ---
        ("dev", "simple", "今日は晴れです。", ["今日は晴れです。"], [("今日", "WORD", 1), ("晴れ", "WORD", 1)], "Basic copula sentence"),
        ("dev", "simple", "猫が庭で寝ています。", ["猫が庭で寝ています。"], [("猫", "WORD", 1), ("庭", "WORD", 1), ("寝て", "WORD", 1)], "Simple verb te-iru"),
        ("dev", "conversational", "皆さん、こんにちは。今日は暑いですね。", ["皆さん、こんにちは。", "今日は暑いですね。"], [("皆さん", "WORD", 1), ("こんにちは", "WORD", 1), ("今日", "WORD", 1), ("暑い", "WORD", 1)], "Greeting split + conversational sentence"),
        ("dev", "polite", "明日、東京へ参ります。", ["明日、東京へ参ります。"], [("明日", "WORD", 1), ("東京", "WORD", 1), ("参ります", "WORD", 1)], "Humble polite verb + proper noun"),
        ("dev", "verb_conjugation", "昨日、友達に手紙を書きました。", ["昨日、友達に手紙を書きました。"], [("昨日", "WORD", 1), ("友達", "WORD", 1), ("手紙", "WORD", 1), ("書き", "WORD", 1)], "Past masu verb conjugation"),
        ("dev", "adj_conjugation", "この部屋はあまり広くなかったです。", ["この部屋はあまり広くなかったです。"], [("部屋", "WORD", 1), ("あまり", "WORD", 1), ("広く", "WORD", 1)], "Negative past i-adjective"),
        ("dev", "compound_word", "空を仰ぎ見る。", ["空を仰ぎ見る。"], [("空", "WORD", 1), ("仰ぎ見る", "COMPOUND_WORD", 1)], "Base-form compound verb"),
        ("dev", "compound_word", "彼は空を仰ぎ見た。", ["彼は空を仰ぎ見た。"], [("彼", "WORD", 1), ("空", "WORD", 1), ("仰ぎ見た", "COMPOUND_WORD", 1)], "Inflected past compound verb challenge"),
        ("dev", "grammar_pattern", "雨が降るかもしれない。", ["雨が降るかもしれない。"], [("雨", "WORD", 1), ("降る", "WORD", 1), ("かもしれない", "GRAMMAR", 1)], "Grammar vs phrase priority overlap"),
        ("dev", "grammar_pattern", "ここで諦めるわけにはいかない。", ["ここで諦めるわけにはいかない。"], [("ここ", "WORD", 1), ("諦める", "WORD", 1), ("わけにはいかない", "GRAMMAR", 1)], "Multi-token grammar pattern"),
        ("dev", "multi_token_phrase", "時間はあっという間に過ぎた。", ["時間はあっという間に過ぎた。"], [("時間", "WORD", 1), ("あっという間に", "PHRASE", 1), ("過ぎ", "WORD", 1)], "Multi-token idiomatic phrase"),
        ("dev", "multi_token_phrase", "二人は阿吽の呼吸で仕事を進めた。", ["二人は阿吽の呼吸で仕事を進めた。"], [("二人", "WORD", 1), ("阿吽の呼吸", "PHRASE", 1), ("仕事", "WORD", 1), ("進め", "WORD", 1)], "Equal-length Phrase vs CompoundWord priority"),
        ("dev", "ambiguous_expression", "自然を大切にする。", ["自然を大切にする。"], [("自然", "WORD", 1), ("大切", "WORD", 1)], "Reading/sense ambiguity"),
        ("dev", "katakana_loanword", "カフェでコーヒーを飲みます。", ["カフェでコーヒーを飲みます。"], [("カフェ", "WORD", 1), ("コーヒー", "WORD", 1), ("飲み", "WORD", 1)], "Common katakana nouns"),
        ("dev", "proper_noun", "大阪から京都まで電車で行く。", ["大阪から京都まで電車で行く。"], [("大阪", "WORD", 1), ("京都", "WORD", 1), ("電車", "WORD", 1), ("行く", "WORD", 1)], "Japanese city proper nouns"),
        ("dev", "oov", "最近の若者はよく推し活をする。", ["最近の若者はよく推し活をする。"], [("最近", "WORD", 1), ("若者", "WORD", 1), ("よく", "WORD", 1), ("推し活", "OOV", 1)], "Modern slang OOV noun"),
        ("dev", "oov", "休日は家でチルするつもりだ。", ["休日は家でチルするつもりだ。"], [("休日", "WORD", 1), ("家", "WORD", 1), ("チル", "OOV", 1)], "Katakana slang verb OOV"),
        ("dev", "informal", "それ、めっちゃうまいじゃん。", ["それ、めっちゃうまいじゃん。"], [("それ", "WORD", 1), ("めっちゃ", "WORD", 1), ("うまい", "WORD", 1)], "Casual spoken Kansai/youth expression"),
        ("dev", "omitted_subject", "もう昼ご飯を食べましたか。はい、さっき食べました。", ["もう昼ご飯を食べましたか。", "はい、さっき食べました。"], [("もう", "WORD", 1), ("昼ご飯", "WORD", 1), ("食べ", "WORD", 1), ("はい", "WORD", 1), ("さっき", "WORD", 1), ("食べ", "WORD", 2)], "Pro-drop omitted subject + repeated verb"),
        ("dev", "grammar_pattern", "努力したおかげで合格できた。", ["努力したおかげで合格できた。"], [("努力", "WORD", 1), ("おかげで", "GRAMMAR", 1), ("合格", "WORD", 1), ("でき", "WORD", 1)], "Grammar + suru verb"),

        # --- REGRESSION (10) ---
        ("regression", "ambiguous_expression", "映画を見るし、友達の顔も見る。", ["映画を見るし、友達の顔も見る。"], [("映画", "WORD", 1), ("見る", "WORD", 1), ("友達", "WORD", 1), ("顔", "WORD", 1), ("見る", "WORD", 2)], "Repeated surface occurrence in single sentence"),
        ("regression", "grammar_pattern", "約束を破るわけにはいきませんでした。", ["約束を破るわけにはいきませんでした。"], [("約束", "WORD", 1), ("破る", "WORD", 1), ("わけにはいきませんでした", "GRAMMAR", 1)], "Polite negative past inflected grammar challenge"),
        ("regression", "multi_token_phrase", "いつもお世話になっております。", ["いつもお世話になっております。"], [("いつも", "WORD", 1), ("世話になっております", "PHRASE", 1)], "Conjugated honorific phrase challenge"),
        ("regression", "compound_word", "窓を開け放した。", ["窓を開け放した。"], [("窓", "WORD", 1), ("開け放し", "COMPOUND_WORD", 1)], "Inflected compound verb challenge"),
        ("regression", "oov", "その配信はガチ恋勢が多い。", ["その配信はガチ恋勢が多い。"], [("配信", "WORD", 1), ("ガチ恋勢", "OOV", 1), ("多い", "WORD", 1)], "Compound internet slang OOV"),
        ("regression", "katakana_loanword", "ポッドキャストで日本語を学ぶ。", ["ポッドキャストで日本語を学ぶ。"], [("ポッドキャスト", "WORD", 1), ("日本語", "WORD", 1), ("学ぶ", "WORD", 1)], "Loanword previously excluded by runtime env"),
        ("regression", "proper_noun", "佐藤さんと田中さんは新宿駅で会った。", ["佐藤さんと田中さんは新宿駅で会った。"], [("佐藤", "WORD", 1), ("田中", "WORD", 1), ("新宿駅", "WORD", 1), ("会っ", "WORD", 1)], "Person + station proper nouns"),
        ("regression", "ambiguous_expression", "古い橋の下を川が流れている。", ["古い橋の下を川が流れている。"], [("古い", "WORD", 1), ("橋", "WORD", 1), ("下", "WORD", 1), ("川", "WORD", 1), ("流れ", "WORD", 1)], "Homograph noun context"),
        ("regression", "informal", "マジで？それヤバくない？", ["マジで？", "それヤバくない？"], [("マジ", "WORD", 1), ("それ", "WORD", 1), ("ヤバく", "WORD", 1)], "Question-mark multi-sentence casual slang"),
        ("regression", "omitted_subject", "まだ決めていません。もう少し考えます。", ["まだ決めていません。", "もう少し考えます。"], [("まだ", "WORD", 1), ("決め", "WORD", 1), ("もう少し", "WORD", 1), ("考え", "WORD", 1)], "Multi-sentence omitted subject"),

        # --- HELD_OUT (34) ---
        ("held_out", "simple", "図書館で本を借りました。", ["図書館で本を借りました。"], [("図書館", "WORD", 1), ("本", "WORD", 1), ("借り", "WORD", 1)], "Library borrowing"),
        ("held_out", "simple", "子供たちが公園で遊んでいる。", ["子供たちが公園で遊んでいる。"], [("子供", "WORD", 1), ("公園", "WORD", 1), ("遊ん", "WORD", 1)], "Plural suffix + te-iru"),
        ("held_out", "conversational", "おはよう。よく眠れた？", ["おはよう。", "よく眠れた？"], [("おはよう", "WORD", 1), ("よく", "WORD", 1), ("眠れ", "WORD", 1)], "Morning greeting + casual question"),
        ("held_out", "conversational", "すみません、駅はどこですか。", ["すみません、駅はどこですか。"], [("すみません", "WORD", 1), ("駅", "WORD", 1), ("どこ", "WORD", 1)], "Greeting comma + location question"),
        ("held_out", "polite", "先生、お先に失礼します。", ["先生、お先に失礼します。"], [("先生", "WORD", 1), ("お先に失礼します", "PHRASE", 1)], "Polite set phrase"),
        ("held_out", "polite", "部長はもうお帰りになりました。", ["部長はもうお帰りになりました。"], [("部長", "WORD", 1), ("もう", "WORD", 1), ("お", "WORD", 1), ("帰り", "WORD", 1), ("なり", "WORD", 1)], "Honorific o-...-ni naru"),
        ("held_out", "verb_conjugation", "食べさせられたくなかった。", ["食べさせられたくなかった。"], [("食べ", "WORD", 1)], "Causative-passive-desiderative-negative-past verb chain"),
        ("held_out", "verb_conjugation", "もし雨が降れば試合は中止になる。", ["もし雨が降れば試合は中止になる。"], [("もし", "WORD", 1), ("雨", "WORD", 1), ("降れ", "WORD", 1), ("試合", "WORD", 1), ("中止", "WORD", 1), ("なる", "WORD", 1)], "Conditional ba-form"),
        ("held_out", "adj_conjugation", "この問題は思ったより難しくなさそうだ。", ["この問題は思ったより難しくなさそうだ。"], [("問題", "WORD", 1), ("思っ", "WORD", 1), ("難しく", "WORD", 1)], "Adjective stem + sou da"),
        ("held_out", "adj_conjugation", "静かだった町が急に賑やかになった。", ["静かだった町が急に賑やかになった。"], [("静か", "WORD", 1), ("町", "WORD", 1), ("急に", "WORD", 1), ("賑やか", "WORD", 1), ("なっ", "WORD", 1)], "Past na-adjective + adverb"),
        ("held_out", "compound_word", "見知らぬ男が家に上がり込む。", ["見知らぬ男が家に上がり込む。"], [("見知らぬ", "WORD", 1), ("男", "WORD", 1), ("家", "WORD", 1), ("上がり込む", "COMPOUND_WORD", 1)], "Base compound verb in compound_words table"),
        ("held_out", "compound_word", "彼は敵に城を明け渡す。", ["彼は敵に城を明け渡す。"], [("彼", "WORD", 1), ("敵", "WORD", 1), ("城", "WORD", 1), ("明け渡す", "COMPOUND_WORD", 1)], "Base compound verb 明け渡す"),
        ("held_out", "compound_word", "子供たちは遊び暮らした。", ["子供たちは遊び暮らした。"], [("子供", "WORD", 1), ("遊び暮らし", "COMPOUND_WORD", 1)], "Inflected compound verb 遊び暮らす"),
        ("held_out", "grammar_pattern", "環境問題に対して関心が高い。", ["環境問題に対して関心が高い。"], [("環境問題", "WORD", 1), ("に対して", "GRAMMAR", 1), ("関心", "WORD", 1), ("高い", "WORD", 1)], "Compound noun + grammar pattern"),
        ("held_out", "grammar_pattern", "雨にもかかわらず多くの人が集まった。", ["雨にもかかわらず多くの人が集まった。"], [("雨", "WORD", 1), ("にもかかわらず", "GRAMMAR", 1), ("多く", "WORD", 1), ("人", "WORD", 1), ("集まっ", "WORD", 1)], "N2/N3 grammar vs phrase overlap"),
        ("held_out", "grammar_pattern", "学生にとって辞書は欠かせない。", ["学生にとって辞書は欠かせない。"], [("学生", "WORD", 1), ("にとって", "GRAMMAR", 1), ("辞書", "WORD", 1), ("欠かせ", "WORD", 1)], "Grammar pattern にとって"),
        ("held_out", "grammar_pattern", "健康のために毎日運動するようにする。", ["健康のために毎日運動するようにする。"], [("健康", "WORD", 1), ("ため", "WORD", 1), ("毎日", "WORD", 1), ("運動", "WORD", 1), ("ようにする", "GRAMMAR", 1)], "Grammar pattern ようにする"),
        ("held_out", "grammar_pattern", "間違いに違いない。", ["間違いに違いない。"], [("間違い", "WORD", 1), ("に違いない", "GRAMMAR", 1)], "Grammar-only pattern"),
        ("held_out", "multi_token_phrase", "どうぞよろしくお願いします。", ["どうぞよろしくお願いします。"], [("どうぞ", "WORD", 1), ("よろしくお願いします", "PHRASE", 1)], "Polite greeting phrase"),
        ("held_out", "multi_token_phrase", "この道具はとても役に立つ。", ["この道具はとても役に立つ。"], [("道具", "WORD", 1), ("とても", "WORD", 1), ("役に立つ", "PHRASE", 1)], "Multi-token verbal idiom"),
        ("held_out", "multi_token_phrase", "失敗を気にするな。", ["失敗を気にするな。"], [("失敗", "WORD", 1), ("気にする", "PHRASE", 1)], "Phrase with final particle な"),
        ("held_out", "ambiguous_expression", "高い山に登って高い弁当を食べた。", ["高い山に登って高い弁当を食べた。"], [("高い", "WORD", 1), ("山", "WORD", 1), ("登っ", "WORD", 1), ("高い", "WORD", 2), ("弁当", "WORD", 1), ("食べ", "WORD", 1)], "Repeated polysemous adjective"),
        ("held_out", "ambiguous_expression", "彼女はいつも気を使う。", ["彼女はいつも気を使う。"], [("彼女", "WORD", 1), ("いつも", "WORD", 1), ("気", "WORD", 1), ("使う", "WORD", 1)], "Polysemous noun + verb"),
        ("held_out", "katakana_loanword", "スマートフォンでスケジュールを確認する。", ["スマートフォンでスケジュールを確認する。"], [("スマートフォン", "WORD", 1), ("スケジュール", "WORD", 1), ("確認", "WORD", 1)], "Katakana tech nouns"),
        ("held_out", "katakana_loanword", "エンジニアがサーバーを再起動した。", ["エンジニアがサーバーを再起動した。"], [("エンジニア", "WORD", 1), ("サーバー", "WORD", 1), ("再起動", "WORD", 1)], "IT loanwords + compound Sino-Japanese noun"),
        ("held_out", "proper_noun", "山田先生は北海道大学で研究している。", ["山田先生は北海道大学で研究している。"], [("山田", "WORD", 1), ("先生", "WORD", 1), ("北海道大学", "WORD", 1), ("研究", "WORD", 1)], "Person name + university proper noun"),
        ("held_out", "proper_noun", "富士山は日本で一番高い山だ。", ["富士山は日本で一番高い山だ。"], [("富士山", "WORD", 1), ("日本", "WORD", 1), ("一番", "WORD", 1), ("高い", "WORD", 1), ("山", "WORD", 1)], "Landmark + country proper nouns"),
        ("held_out", "oov", "この動画、マジでバズり散らかしてる。", ["この動画、マジでバズり散らかしてる。"], [("動画", "WORD", 1), ("マジ", "WORD", 1), ("バズり散らかし", "OOV", 1)], "Novel OOV slang compound"),
        ("held_out", "oov", "新製品のプロトタイプをデプロイした。", ["新製品のプロトタイプをデプロイした。"], [("新製品", "WORD", 1), ("プロトタイプ", "WORD", 1), ("デプロイ", "OOV", 1)], "Tech OOV loanword verb"),
        ("held_out", "oov", "週末にヌン活へ行く予定だ。", ["週末にヌン活へ行く予定だ。"], [("週末", "WORD", 1), ("ヌン活", "OOV", 1), ("行く", "WORD", 1), ("予定", "WORD", 1)], "Japanese trend slang OOV"),
        ("held_out", "informal", "ちょっと待って、今行くからさ。", ["ちょっと待って、今行くからさ。"], [("ちょっと", "WORD", 1), ("待っ", "WORD", 1), ("今", "WORD", 1), ("行く", "WORD", 1)], "Casual spoken sentence with sentence-final さ"),
        ("held_out", "informal", "お腹すいたし、ラーメン食べに行こうぜ。", ["お腹すいたし、ラーメン食べに行こうぜ。"], [("お腹", "WORD", 1), ("すい", "WORD", 1), ("ラーメン", "WORD", 1), ("食べ", "WORD", 1), ("行こう", "WORD", 1)], "Casual volitional + ぜ"),
        ("held_out", "omitted_subject", "さっき駅で見かけましたよ。急いでいたみたいです。", ["さっき駅で見かけましたよ。", "急いでいたみたいです。"], [("さっき", "WORD", 1), ("駅", "WORD", 1), ("見かけ", "WORD", 1), ("急い", "WORD", 1)], "Two-sentence omitted subject & object"),
        ("held_out", "omitted_subject", "もう帰るの？うん、明日早いんだ。", ["もう帰るの？", "うん、明日早いんだ。"], [("もう", "WORD", 1), ("帰る", "WORD", 1), ("うん", "WORD", 1), ("明日", "WORD", 1), ("早い", "WORD", 1)], "Casual dialogue with omitted pronouns"),
    ]

    splits: Dict[str, List[Dict[str, Any]]] = {"dev": [], "regression": [], "held_out": []}
    for idx, (split, cat, text, sents, items, note) in enumerate(specs, start=1):
        expected_knowledge = [_span_item(text, surf, utype, occ) for surf, utype, occ in items]
        splits[split].append({
            "sample_id": f"rakushu_nlp_{idx:03d}",
            "split_key": f"sent:{text}",
            "category": cat,
            "text": text,
            "sentences": sents,
            "expected_knowledge": expected_knowledge,
            "notes": note,
            "annotation_source": "ai_provisional",
            "human_reviewed": False,
        })

    payload = {
        "dataset_id": "nlp_knowledge_rakushu_v1",
        "version": "1.0.0",
        "source": "Rakushu Engine task-specific Japanese corpus cross-checked against data/jmdict_1000_staging.db",
        "license": "Internal project evaluation corpus (provisional)",
        "annotation_methodology": "ai_provisional_with_db_cross_check",
        "human_reviewed": False,
        "known_limitations": [
            "Gold knowledge spans and OOV labels are AI-authored provisional annotations pending human linguistic review.",
            "Rakushu grammar table currently holds 1,410 patterns with Chinese/Japanese explanations while phrases hold Vietnamese meanings and compound_words hold English glosses.",
            "Matcher operates on exact token-span surface concatenation, so inflected grammar/phrases/compounds are expected failure modes.",
        ],
        "splits": splits,
    }
    errors = validate_dataset_payload(payload)
    if errors:
        raise RuntimeError(f"nlp_knowledge_rakushu_v1 validation errors: {errors}")
    return payload


def build_wsd_dataset(nlp: NlpService, ks: KnowledgeService) -> Dict[str, Any]:
    # Each tuple:
    # (split, category, sentence, ctx_before, ctx_after, target_surface, occ, expected_state, accepted_substrings, ref_vi, note)
    specs: List[Tuple[str, str, str, str, str, str, int, str, List[str], str, str]] = [
        # --- DEV (20) ---
        ("dev", "context_determined", "この時計は値段がとても高い。", "お店で値段を見た。", "少し考えよう。", "高い", 1, "VALID", ["đắt"], "đắt (giá)", "Price sense vs height"),
        ("dev", "context_determined", "彼はクラスで一番背が高い。", "バスケットボールの選手だ。", "すぐに目立つ。", "高い", 1, "VALID", ["cao"], "cao (chiều cao)", "Height sense vs price"),
        ("dev", "context_determined", "毎朝五時に早く起きます。", "仕事が忙しいからだ。", "まだ外は暗い。", "早く", 1, "VALID", ["sớm"], "sớm", "Early vs fast"),
        ("dev", "context_determined", "責任がとても重い仕事だ。", "新しいプロジェクトを任された。", "気が引き締まる。", "重い", 1, "VALID", ["quan trọng", "nghiêm trọng"], "quan trọng / nặng nề", "Responsibility sense"),
        ("dev", "context_determined", "荷物が重くて持てません。", "駅まで歩いている。", "助けてほしい。", "重く", 1, "VALID", ["nặng"], "nặng (trọng lượng)", "Physical weight"),
        ("dev", "context_determined", "霧が深くて前が見えない。", "山道を運転している。", "スピードを落とそう。", "深く", 1, "VALID", ["dày"], "dày (sương mù)", "Thick fog sense"),
        ("dev", "context_determined", "あの二人は仲がとても深い。", "小学生の頃からの友達だ。", "何でも話し合える。", "深い", 1, "VALID", ["gần"], "thân thiết / gần gũi", "Close relationship"),
        ("dev", "context_determined", "昨夜は眠りが浅かった。", "少し緊張していたようだ。", "今朝は眠い。", "浅かっ", 1, "VALID", ["nhẹ (ngủ)"], "nông / ngủ không sâu", "Light sleep"),
        ("dev", "context_determined", "腕の傷は浅いので安心した。", "転んで少し擦りむいた。", "すぐ治るだろう。", "浅い", 1, "VALID", ["nhẹ (chấn thương)"], "nông / nhẹ (vết thương)", "Shallow wound"),
        ("dev", "context_determined", "ファンから熱い応援が届いた。", "決勝戦の前日だった。", "選手たちは喜んだ。", "熱い", 1, "VALID", ["nhiệt tình", "hăng hái", "đam mê"], "nồng nhiệt / nhiệt tình", "Passionate support"),
        ("dev", "context_determined", "猫舌なので熱いスープが飲めない。", "テーブルに料理が並んだ。", "少し冷ますことにした。", "熱い", 1, "VALID", ["nóng (cảm giác)"], "nóng (nhiệt độ)", "Hot soup"),
        ("dev", "reading_homograph", "この表現は少し古風な風がある。", "文章のスタイルについて話している。", "趣が感じられる。", "風", 1, "VALID", ["phong cách", "cách"], "phong cách / dáng vẻ", "ふう vs かぜ"),
        ("dev", "reading_homograph", "今日は海からの風が強い。", "海岸を散歩している。", "帽子が飛びそうだ。", "風", 1, "VALID", ["gió"], "gió", "かぜ vs ふう"),
        ("dev", "pos_shift", "頭が痛くて病院に行った。", "朝から熱がある。", "薬をもらって帰った。", "頭", 1, "VALID", ["đầu"], "đầu (bộ phận cơ thể)", "Body noun vs animal counter とう"),
        ("dev", "repeated_surface", "駅で友達に会って、その時計は安いと聞いた。", "駅前で待ち合わせた。", "お土産を買った。", "安い", 1, "VALID", ["rẻ"], "rẻ", "Price cheap"),
        ("dev", "repeated_surface", "夜になるとこの通りは静かで安い雰囲気になる。", "昼間とはまったく違う。", "歩きやすい。", "安い", 1, "VALID", ["yên tĩnh"], "yên tĩnh", "Quiet/peaceful sense"),
        ("dev", "missing_sense", "大事な会議の前に友達へ電話を掛ける。", "予定を変更したいからだ。", "すぐに出てくれた。", "掛ける", 1, "NO_SUITABLE_CANDIDATE", [], "gọi (điện thoại)", "Staging DB candidates for 掛ける contain only 'treo', missing 'gọi điện'"),
        ("dev", "missing_sense", "先生の話が面白くてついメモを取る。", "大切なポイントばかりだ。", "ノートがいっぱいになった。", "取る", 1, "NO_SUITABLE_CANDIDATE", [], "ghi chép", "Top-5 candidates are lấy/trao/nhận/chọn/loại bỏ; lacks 'ghi chép'"),
        ("dev", "missing_sense", "大勢の前でスピーチをして緊張で上がった。", "初めての発表会だった。", "頭が真っ白になった。", "上がっ", 1, "NO_SUITABLE_CANDIDATE", [], "run / hồi hộp", "Top-5 for 上がる lack nervousness sense"),
        ("dev", "genuinely_ambiguous", "彼女は長い話を始めた。", "会議室に全員が集まった。", "資料が配られた。", "長い", 1, "AMBIGUOUS", ["dài (đoạn)", "dài (thời gian)"], "dài (độ dài nội dung hoặc thời gian)", "Both length and duration senses fit"),

        # --- REGRESSION (8) ---
        ("regression", "repeated_surface", "映画を見るし、友達の顔も見る。", "休日のできごとだ。", "無理はしないでおこう。", "見る", 1, "VALID", ["nhìn thấy", "trải nghiệm"], "xem (phim)", "First occurrence = watch movie"),
        ("regression", "repeated_surface", "映画を見るし、友達の顔も見る。", "休日のできごとだ。", "無理はしないでおこう。", "見る", 2, "VALID", ["nhìn thấy", "kiểm tra"], "gặp / nhìn thấy (bạn bè)", "Second occurrence of 見る in same sentence"),
        ("regression", "missing_sense", "忙しい朝に電話をかけて、終わったらすぐ切る。", "出かける直前だった。", "電車に間に合った。", "切る", 1, "VALID", ["kết thúc cuộc trò chuyện"], "ngắt / kết thúc cuộc gọi", "Hang up phone sense IS in top-5"),
        ("regression", "missing_sense", "カードゲームを始める前にトランプをよく切る。", "友達が四人で集まった。", "配り始めた。", "切る", 1, "NO_SUITABLE_CANDIDATE", [], "xào bài / trộn bài", "Shuffle cards sense NOT in top-5 candidates"),
        ("regression", "reading_homograph", "その理由は誰の目にも明白だ。", "証拠がすべて揃っている。", "議論の余地はない。", "明白", 1, "VALID", ["rõ ràng", "dễ hiểu"], "rõ ràng", "めいはく vs あからさま"),
        ("regression", "context_determined", "先生に分からない文法を聞く。", "授業のあとで質問した。", "丁寧に教えてくれた。", "聞く", 1, "VALID", ["hỏi"], "hỏi", "Non-first sense 'ask' vs first sense 'listen'"),
        ("regression", "idiomatic", "相手の心を読むのは難しい。", "表情だけでは分からない。", "ゆっくり話し合おう。", "読む", 1, "VALID", ["đọc thấu tâm tư"], "đọc thấu suy nghĩ / tâm tư", "Idiomatic sense present in candidate 4"),
        ("regression", "genuinely_ambiguous", "この店はいつも新しい本を置いている。", "駅前に新しくできた。", "よく立ち寄る。", "本", 1, "AMBIGUOUS", ["sách", "cuốn sách"], "sách / cuốn sách", "Overlapping senses 'sách' and 'cuốn sách'"),

        # --- HELD_OUT (36, disjoint lemmas from dev where possible!) ---
        ("held_out", "context_determined", "暗い部屋から急に外へ出た。", "映画館が終わったあとだ。", "少し眩しかった。", "暗い", 1, "VALID", ["tối"], "tối (thiếu ánh sáng)", "Dark room"),
        ("held_out", "missing_sense", "彼は最近なんだか表情が暗い。", "仕事で失敗したらしい。", "励ましてあげたい。", "暗い", 1, "NO_SUITABLE_CANDIDATE", [], "u ám / buồn bã", "Staging DB has only 'tối tăm' for 暗い; figurative gloomy sense missing"),
        ("held_out", "context_determined", "彼女は性格がとても明るい。", "いつも笑顔で話しかけてくる。", "周りが楽しくなる。", "明るい", 1, "VALID", ["vui vẻ"], "vui vẻ / hoạt bát", "Cheerful personality"),
        ("held_out", "context_determined", "このコーヒーは苦味が濃い。", "濃いめに淹れてもらった。", "目が覚めそうだ。", "濃い", 1, "VALID", ["đậm", "đặc"], "đậm vị / đặc", "Strong taste"),
        ("held_out", "context_determined", "スープの味が少し薄い。", "お湯を入れすぎたかもしれない。", "塩を足そう。", "薄い", 1, "VALID", ["nhạt", "loãng"], "nhạt (vị)", "Weak/bland flavor"),
        ("held_out", "context_determined", "この本はページ数がとても薄い。", "バッグにすぐ入る。", "電車で読み切れる。", "薄い", 1, "VALID", ["mỏng"], "mỏng", "Thin book"),
        ("held_out", "context_determined", "兄は背が高くて声が太い。", "電話越しでもすぐ分かる。", "落ち着いた話し方だ。", "太い", 1, "VALID", ["giọng nói trầm"], "trầm (giọng nói)", "Deep voice"),
        ("held_out", "context_determined", "壊れたパソコンを自分で直す。", "部品を新しく買った。", "うまく動いた。", "直す", 1, "VALID", ["sửa chữa"], "sửa chữa", "Repair computer"),
        ("held_out", "context_determined", "お医者さんに風邪を直してもらう。", "三日間ずっと寝ていた。", "ようやく元気になった。", "直し", 1, "VALID", ["chữa trị"], "chữa trị", "Cure illness"),
        ("held_out", "context_determined", "来月の旅行先を今日決める。", "みんなで地図を見ている。", "北海道にしよう。", "決める", 1, "VALID", ["quyết định", "chọn lựa"], "quyết định", "Decide destination"),
        ("held_out", "context_determined", "重要な試験を受けるために東京へ行く。", "一年間ずっと勉強してきた。", "合格を祈っている。", "受ける", 1, "VALID", ["Nhận", "Chấp nhận"], "tham dự / nhận (kỳ thi)", "Take/receive exam"),
        ("held_out", "context_determined", "冷蔵庫に冷たい飲み物を入れる。", "買い物から帰ってきた。", "あとで飲もう。", "入れる", 1, "VALID", ["đặt vào"], "đặt vào / cho vào", "Put into fridge"),
        ("held_out", "context_determined", "その会社に新しい社員を入れる。", "人手が足りなくなってきた。", "面接の準備をする。", "入れる", 1, "VALID", ["làm việc", "chấp nhận"], "tuyển / nhận vào làm", "Hire/admit staff"),
        ("held_out", "context_determined", "友達と約束した時間にちょうど合う。", "時計を確認した。", "遅れずに済んだ。", "合う", 1, "VALID", ["phù hợp", "trùng hợp"], "khớp / phù hợp", "Match/coincide"),
        ("held_out", "context_determined", "彼女はいつも細かいところまで気を配る。", "チェックがとても丁寧だ。", "ミスが少ない。", "細かい", 1, "VALID", ["cẩn thận"], "tỉ mỉ / cẩn thận", "Attentive to detail"),
        ("held_out", "context_determined", "財布の中に細かいお金がない。", "自動販売機を使いたい。", "両替してもらおう。", "細かい", 1, "VALID", ["nhỏ bé", "nhỏ xíu"], "tiền lẻ / nhỏ", "Small change"),
        ("held_out", "context_determined", "彼女は冷たい態度で断った。", "少し怒っていたようだ。", "話しかけにくかった。", "冷たい", 1, "VALID", ["lạnh lùng"], "lạnh lùng", "Cold attitude"),
        ("held_out", "context_determined", "夏は冷たいお茶が一番おいしい。", "外は三十度を超えている。", "冷蔵庫から取り出した。", "冷たい", 1, "VALID", ["lạnh (cảm giác)"], "lạnh / mát lạnh", "Cold drink"),
        ("held_out", "context_determined", "家族はみんな強い絆で結ばれている。", "困難な時もお互いを支える。", "安心感がある。", "強い", 1, "VALID", ["mạnh mẽ", "chắc chắn"], "bền chặt / mạnh mẽ", "Strong bond"),
        ("held_out", "context_determined", "祖父は昔から体が弱い。", "季節の変わり目に気をつけている。", "無理をしない。", "弱い", 1, "VALID", ["yếu"], "yếu (sức khỏe)", "Weak health"),
        ("held_out", "reading_homograph", "この紙に名前を書いてください。", "受付で書類を受け取った。", "ペンも貸してくれた。", "紙", 1, "VALID", ["giấy"], "giấy (かみ)", "かみ vs し"),
        ("held_out", "reading_homograph", "この料理は少し甘みのある味だ。", "初めて食べる郷土料理だ。", "とても気に入った。", "味", 1, "VALID", ["mùi vị"], "mùi vị (あじ)", "あじ vs み"),
        ("held_out", "reading_homograph", "二人の間には長い沈黙が続いた。", "重要な決定の直後だった。", "誰も言葉を出せなかった。", "間", 1, "VALID", ["khoảng thời gian"], "khoảng thời gian (あいだ)", "あいだ vs ま vs かん"),
        ("held_out", "reading_homograph", "今月は五十分ほど遅刻した。", "電車の遅延が原因だった。", "駅員に証明書をもらった。", "分", 1, "VALID", ["phút"], "phút (ふん)", "ふん vs ぶ"),
        ("held_out", "reading_homograph", "窓を開けて新鮮な空気を入れる。", "部屋が暑くなってきた。", "風が入って気持ちいい。", "開け", 1, "VALID", ["mở"], "mở (cửa sổ)", "Unpack verb 開ける"),
        ("held_out", "idiomatic", "罪を着るのは絶対に嫌だ。", "自分は本当は何もしていない。", "真実を話そう。", "着る", 1, "VALID", ["chịu trách nhiệm"], "chịu tội / chịu trách nhiệm thay", "Idiomatic 着る vs wear clothes"),
        ("held_out", "idiomatic", "電車の中で席を立つとお年寄りが座った。", "次の駅まであと少しだった。", "喜んでくれてよかった。", "立つ", 1, "VALID", ["rời đi", "đứng lên"], "đứng dậy / rời chỗ", "Stand up / leave seat"),
        ("held_out", "idiomatic", "この古いスマホは電池が一日しか持たない。", "買い替える時期かもしれない。", "モバイルバッテリーを持ち歩く。", "持た", 1, "VALID", ["duy trì"], "duy trì / trụ được", "Last/endure sense of 持つ"),
        ("held_out", "pos_shift", "彼は厳しい先生として知られている。", "質問にはいつも真剣に答える。", "学生からの信頼も厚い。", "厳しい", 1, "VALID", ["nghiêm ngặt"], "nghiêm khắc", "Strict teacher sense"),
        ("held_out", "context_determined", "机の上に古い写真がある。", "引き出しを整理していた。", "懐かしい思い出がよみがえる。", "上", 1, "VALID", ["trên"], "trên (bề mặt)", "Spatial noun 上"),
        ("held_out", "repeated_surface", "図書館で本を借りて、その本を週末に読む。", "静かな午後だった。", "コーヒーを飲みながら過ごした。", "本", 1, "VALID", ["sách", "cuốn sách"], "sách", "First occurrence of 本"),
        ("held_out", "repeated_surface", "図書館で本を借りて、その本を週末に読む。", "静かな午後だった。", "コーヒーを飲みながら過ごした。", "本", 2, "VALID", ["sách", "cuốn sách"], "cuốn sách", "Second occurrence of 本"),
        ("held_out", "missing_sense", "風邪を引いてしまって学校を休んだ。", "昨日から喉が痛い。", "ゆっくり寝よう。", "引い", 1, "NO_SUITABLE_CANDIDATE", [], "bị (cảm)", "Top candidates for 引く are kéo/hút; lacks 'bị (bệnh)'"),
        ("held_out", "missing_sense", "新しい仕事に就くことにした。", "毎日覚えることが多い。", "早く慣れたい。", "就く", 1, "NO_SUITABLE_CANDIDATE", [], "nhận việc / làm (nghề)", "Top candidates for 就く cover ngồi/lên ngôi/bắt đầu hành trình/học nghề; lacks 'nhận việc'"),
        ("held_out", "missing_sense", "試合の途中で足をつってしまった。", "準備運動が足りなかった。", "すぐにベンチへ戻った。", "足", 1, "VALID", ["chân"], "chân", "Foot/leg sense present"),
        ("held_out", "missing_sense", "ここは常に手が回らないほど忙しい。", "人気店だからだ。", "店員を増やすべきだ。", "手", 1, "NO_SUITABLE_CANDIDATE", [], "nhân lực / sự xoay xở", "Idiomatic 手が回らない sense absent from literal hand candidates"),
    ]

    splits: Dict[str, List[Dict[str, Any]]] = {"dev": [], "regression": [], "held_out": []}
    for idx, (split, cat, sent, ctx_b, ctx_a, target_surf, occ, exp_state, accept_subs, ref_vi, note) in enumerate(specs, start=1):
        seg = SubtitleSegment(text=sent, sequence_number=idx)
        tokens = nlp.tokenize(seg)
        token_candidates = ks.build_token_candidates(tokens, limit=5)

        matches = [
            (i, tok)
            for i, tok in enumerate(tokens)
            if tok.surface == target_surf or target_surf in tok.surface
        ]
        # Prefer exact surface match first
        exact_matches = [(i, tok) for i, tok in enumerate(tokens) if tok.surface == target_surf]
        pool = exact_matches if exact_matches else matches
        if len(pool) < occ:
            raise ValueError(
                f"Sample {idx} ({sent}): target {target_surf!r} occ={occ} not found in tokens {[t.surface for t in tokens]}"
            )
        tok_idx, target_tok = pool[occ - 1]
        token_key = f"t{tok_idx + 1}"
        cands = token_candidates.get(token_key, [])
        if not cands:
            raise ValueError(
                f"Sample {idx} ({sent}): no DB candidates generated for {token_key} ({target_tok.surface}/{target_tok.lemma}/{target_tok.pos})"
            )

        if exp_state == "NO_SUITABLE_CANDIDATE":
            accepted_ids: List[str] = []
            # Verify none of accept_subs accidentally appear
            for sub in accept_subs:
                for c in cands:
                    if sub.lower() in c["meaning"].lower():
                        raise ValueError(f"Sample {idx} expected missing sense but found {c['meaning']!r}")
        else:
            accepted_ids = [
                c["candidate_id"]
                for c in cands
                if any(sub.lower() in c["meaning"].lower() for sub in accept_subs)
            ]
            if not accepted_ids:
                raise ValueError(
                    f"Sample {idx} ({sent}) {target_tok.surface}: none of {accept_subs} matched DB candidates {[c['meaning'] for c in cands]}"
                )

        # Ensure unambiguous sample key even when 2 occurrences share a sentence
        split_key = f"wsd:{target_tok.lemma}:{sent}:occ{occ}"
        # Wait: ensure dev/held_out sentences don't share the same sentence!
        splits[split].append({
            "sample_id": f"wsd_{split}_{idx:03d}",
            "split_key": f"sent:{sent}" if occ == 1 and not any(s["sentence"] == sent for s in splits[split]) else split_key,
            "category": cat,
            "sentence": sent,
            "context_before": ctx_b,
            "context_after": ctx_a,
            "target_surface": target_tok.surface,
            "target_lemma": target_tok.lemma,
            "target_reading": target_tok.reading,
            "target_pos": target_tok.pos,
            "char_start": target_tok.start_position,
            "char_end": target_tok.end_position,
            "token_key": token_key,
            "candidates": cands,
            "accepted_candidate_ids": accepted_ids,
            "expected_state": exp_state,
            "reference_meaning_vi": ref_vi,
            "context_note": note,
            "annotation_source": "ai_provisional",
            "human_reviewed": False,
        })

    # Fix split_key uniqueness across repeated-surface pairs in the SAME split while keeping cross-split disjoint
    for sp_samples in splits.values():
        sent_to_key = {}
        for s in sp_samples:
            sent_to_key.setdefault(s["sentence"], f"sent:{s['sentence']}")
            s["split_key"] = sent_to_key[s["sentence"]]

    dev_lemmas = [s["target_lemma"] for s in splits["dev"]]
    held_lemmas = [s["target_lemma"] for s in splits["held_out"]]
    overlap = compute_lemma_overlap(dev_lemmas, held_lemmas)

    missing_count = sum(
        1 for sp in splits.values() for s in sp if s["expected_state"] == "NO_SUITABLE_CANDIDATE"
    )
    payload = {
        "dataset_id": "wsd_benchmark_v1",
        "version": "1.0.0",
        "source": "Curated Japanese WSD occurrences aligned to data/jmdict_1000_staging.db via KnowledgeService.build_token_candidates(limit=5)",
        "license": "Internal project evaluation corpus (provisional)",
        "annotation_methodology": "ai_provisional_db_aligned",
        "human_reviewed": False,
        "lemma_overlap_dev_vs_held_out": overlap,
        "known_limitations": [
            f"{sum(len(v) for v in splits.values())} ambiguous occurrences across 8 WSD categories; gold accepted_candidate_ids and reference_meaning_vi are AI-authored provisional labels pending human review.",
            "Candidate sets are frozen from jmdict_1000_staging.db (limit=5) at build time.",
            f"Includes {missing_count} intentional candidate-missing (NO_SUITABLE_CANDIDATE) cases where the lexical entry exists in DB but the contextual sense is absent from top-5 candidates.",
        ],
        "splits": splits,
    }
    errors = validate_dataset_payload(payload)
    if errors:
        raise RuntimeError(f"wsd_benchmark_v1 validation errors: {errors}")
    return payload


def build_translation_dataset() -> Dict[str, Any]:
    short_1 = [
        "皆さん、こんにちは。",
        "今日は日本語の勉強方法について話します。",
        "毎日少しずつ聞くことが大切です。",
        "それでは始めましょう。",
    ]
    short_2 = [
        "昨日の会議お疲れ様でした。",
        "新しいデザインは来週までに決めます。",
        "もし変更があれば連絡してください。",
        "よろしくお願いします。",
    ]
    medium_1 = [
        "こんにちは、健太です。",
        "今日は東京の天気について少し話したいと思います。",
        "朝から雨が降ったり止んだりして、とても蒸し暑いですね。",
        "駅の前では傘を持って急いでいる人がたくさんいました。",
        "でも昼ごろからは少しずつ空が明るくなってきました。",
        "午後は友達と渋谷のカフェで打ち合わせをする予定です。",
        "新しいアプリのデザインを三十分ほど話し合います。",
        "そのあとで近くの書店に寄って技術書を二冊買うつもりです。",
        "最近、日本語のポッドキャストを毎日聞くようにしています。",
        "最初は速くて難しかったですが、今はだいぶ慣れてきました。",
        "皆さんも好きな話題から始めてみてください。",
        "きっと楽しく続けられると思います。",
    ]
    medium_2 = [
        "佐藤さん、おはようございます。",
        "先ほど田中部長からメールが届きました。",
        "来月十五日に大阪支社で重要なプレゼンがあります。",
        "資料のページ数は二十ページ以内にまとめてほしいそうです。",
        "特にグラフの数字は間違えないように確認してください。",
        "明日の午後三時から会議室でリハーサルを行います。",
        "もし都合が悪ければ、今日中に連絡をお願いします。",
        "ところで、新しいプロジェクターの設定はもう終わりましたか。",
        "昨日はケーブルが合わなくて少し困りましたね。",
        "今日は予備のアダプターも二つ準備しておきました。",
        "準備が整えば、本番も落ち着いて話せるはずです。",
        "では、午後の作業も頑張っていきましょう。",
    ]
    long_1 = [
        f"第{i}文として、日本語の会話練習では文脈を意識することが重要です。" if i % 4 == 1 else
        (f"たとえば第{i}場面では、話し手が「そうですね」と優しく相づちを打ちます。" if i % 4 == 2 else
         (f"一方で、第{i}のポイントである敬語や省略表現にも注意しなければなりません。" if i % 4 == 3 else
          f"このように第{i}段階まで毎日十分ずつ復習すると、自然な聞き取り力が身につきます。"))
        for i in range(1, 33)
    ]
    long_2 = [
        "皆さん、こんばんは。今夜のラジオでは地方移住とリモートワークについて語ります。",
        "ゲストとして長野県に移住したエンジニアの山本さんをお迎えしています。",
        "山本さん、今日はよろしくお願いします。",
        "はい、よろしくお願いします。長野は空気がとてもきれいですよ。",
        "東京で働いていた頃は、毎朝満員電車に一時間以上乗っていました。",
        "ところが二年前に会社がフルリモート制度を導入したのです。",
        "最初はネット環境や孤独感が少し心配でした。",
        "実際に引っ越してみると、近所の方々がとても親切で驚きました。",
        "朝は七時に起きて、家の近くの山道を二十分ほど散歩します。",
        "それからコーヒーを淹れて、九時にはオンライン会議に参加します。",
        "昼休みには地元の野菜を使った簡単な料理を作っています。",
        "東京に住んでいた頃より食費が月に二万円ほど下がりました。",
        "もちろん、冬は雪が多いので車のタイヤ交換が欠かせません。",
        "また、夜八時を過ぎると開いているお店がかなり少なくなります。",
        "それでも週末に温泉へ行けるのは大きな魅力だと思います。",
        "仕事と生活のバランスを取り直したい人には良い選択肢ですね。",
        "ちなみに通信速度は問題ありませんか。",
        "光回線を引いたので、ビデオ通話もまったく途切れません。",
        "年に数回だけ本社へ出張しますが、新幹線で二時間ほどです。",
        "移動中に読書やメール整理ができるので苦になりません。",
        "ただ、子育て世代は学校の通学距離も事前に調べるべきです。",
        "地域によってはバスが一日に四本しかない場所もあります。",
        "移住を考えるなら、まず一週間ほどお試し滞在をするのがおすすめです。",
        "観光とは違う日常の買い物のしやすさが見えてきます。",
        "確かに、季節ごとの暮らしを体感するのは大切ですね。",
        "今は自治体ごとに相談窓口や支援金制度も用意されています。",
        "興味がある方は、ぜひ自治体の公式ページを確認してみてください。",
        "本日は貴重なお話をありがとうございました。",
        "こちらこそ、楽しい時間をありがとうございました。",
        "リスナーの皆さんからの質問も番組サイトでお待ちしています。",
        "来週は北海道でカフェを開いた高橋さんにお話を伺います。",
        "それではまた来週、同じ時間にお会いしましょう。",
    ]

    transcripts = [
        ("dev", "short", "tr_short_dev_01", short_1, "Self-created podcast intro"),
        ("held_out", "short", "tr_short_eval_01", short_2, "Self-created workplace closing"),
        ("dev", "medium", "tr_medium_dev_01", medium_1, "Self-created daily schedule monologue"),
        ("held_out", "medium", "tr_medium_eval_01", medium_2, "Self-created office preparation dialogue"),
        ("dev", "long", "tr_long_dev_01", long_1, "Self-created 32-sentence structured study transcript"),
        ("held_out", "long", "tr_long_eval_01", long_2, "Self-created 32-sentence multi-speaker interview transcript"),
    ]
    splits: Dict[str, List[Dict[str, Any]]] = {"dev": [], "held_out": []}
    for split, group, sid, sents, note in transcripts:
        splits[split].append({
            "sample_id": sid,
            "split_key": f"transcript:{sid}",
            "length_group": group,
            "sentence_count": len(sents),
            "char_count": sum(len(s) for s in sents),
            "sentences": sents,
            "notes": note,
            "annotation_source": "ai_provisional",
            "human_reviewed": False,
        })

    payload = {
        "dataset_id": "translation_reliability_v1",
        "version": "1.0.0",
        "source": "Rakushu Engine self-created Japanese transcripts for chunking and reliability evaluation",
        "license": "Internal project evaluation corpus",
        "annotation_methodology": "ai_provisional_reliability_only",
        "human_reviewed": False,
        "known_limitations": [
            "No human-reviewed Vietnamese reference translations are attached; therefore semantic translation quality (chrF/BLEU) is NOT scored automatically.",
            "Designed for structural completion, sentence identity preservation, chunk planning, and fault-injection / live reliability testing.",
        ],
        "splits": splits,
    }
    errors = validate_dataset_payload(payload)
    if errors:
        raise RuntimeError(f"translation_reliability_v1 validation errors: {errors}")
    return payload


def _attach_readonly_index(ks: KnowledgeService) -> None:
    """Builds an in-memory read-only index identical to KnowledgeService.lookup_candidates."""
    import sqlite3
    from src.models import DictionaryEntry

    conn = sqlite3.connect(ks.db_path)
    all_rows = conn.execute(
        "SELECT rowid, term, reading, pos, meaning_vi, gloss_en FROM staging_entries ORDER BY rowid"
    ).fetchall()
    conn.close()

    exact_terms = {row[1] for row in all_rows}
    by_term: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    by_reading: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for _, term, reading, pos, mvi, gloss_en in all_rows:
        if mvi and str(mvi).strip():
            rec = (term, reading, pos, mvi, gloss_en)
            by_term.setdefault(term, []).append(rec)
            by_reading.setdefault(reading, []).append(rec)

    def fast_lookup_candidates(word: str, limit: int = 5) -> List[DictionaryEntry]:
        if not word or word in ks.exclude_terms or limit <= 0:
            return []
        rows = by_term.get(word, []) if word in exact_terms else by_reading.get(word, [])
        candidates: List[DictionaryEntry] = []
        seen = set()
        for term, reading, pos, mvi, gloss_en in rows[: limit * 3]:
            for sense in ks._expand_meanings(str(mvi).strip()):
                key = (term, reading, pos, sense)
                if sense and key not in seen:
                    seen.add(key)
                    candidates.append(DictionaryEntry(
                        term=term, reading=reading, pos=pos, meaning=sense,
                        gloss_en=(gloss_en or "")[:240],
                    ))
                if len(candidates) >= limit:
                    return candidates
        return candidates

    ks.lookup_candidates = fast_lookup_candidates


def main() -> int:
    os.makedirs(DATASETS_DIR, exist_ok=True)
    nlp = NlpService()
    ks = KnowledgeService(exclude_terms=set())
    _attach_readonly_index(ks)

    f02_b = build_nlp_knowledge_dataset()
    f03 = build_wsd_dataset(nlp, ks)
    f05 = build_translation_dataset()

    outputs = [
        ("nlp_knowledge_rakushu_v1.json", f02_b),
        ("wsd_benchmark_v1.json", f03),
        ("translation_reliability_v1.json", f05),
    ]
    for fname, payload in outputs:
        path = os.path.join(DATASETS_DIR, fname)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        counts = {k: len(v) for k, v in payload["splits"].items()}
        print(f"Saved {fname}: {counts}")
    print("WSD lemma overlap (dev vs held_out):", f03["lemma_overlap_dev_vs_held_out"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
