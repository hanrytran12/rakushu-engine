"""Builds a deterministic, CC BY-SA 4.0 attributed subset of UD_Japanese-GSD for F02."""
import json
import os
import sys
import urllib.request
from typing import Any, Dict, List

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.metrics.alignment import UD_TO_RAKUSHU_POS
from evaluation.schemas import validate_dataset_payload

UD_BASE = "https://raw.githubusercontent.com/UniversalDependencies/UD_Japanese-GSD/master"
OUT_PATH = os.path.join(ROOT_DIR, "evaluation", "datasets", "nlp_ud_gsd_v1.json")


def _extract_unidic_reading(misc: str) -> str:
    if not misc or misc == "_":
        return ""
    for part in misc.split("|"):
        if part.startswith("UnidicInfo="):
            fields = part[len("UnidicInfo="):].split(",")
            if len(fields) > 4 and fields[4]:
                return fields[4]
            if fields and fields[0]:
                return fields[0]
    return ""


def _parse_conllu(raw_text: str) -> List[Dict[str, Any]]:
    sentences: List[Dict[str, Any]] = []
    meta: Dict[str, str] = {}
    raw_tokens: List[Dict[str, Any]] = []

    def flush():
        if not raw_tokens or "text" not in meta:
            return
        text = meta["text"]
        cursor = 0
        aligned_tokens: List[Dict[str, Any]] = []
        for tok in raw_tokens:
            surface = tok["surface"]
            idx = text.find(surface, cursor)
            if idx == -1:
                return
            start = idx
            end = start + len(surface)
            cursor = end
            aligned_tokens.append({**tok, "start": start, "end": end})
        sentences.append({
            "sent_id": meta.get("sent_id", ""),
            "doc_id": meta.get("newdoc id", meta.get("sent_id", "")),
            "text": text,
            "tokens": aligned_tokens,
        })

    for line in raw_text.splitlines():
        line = line.rstrip("\r\n")
        if not line:
            flush()
            meta = {}
            raw_tokens = []
            continue
        if line.startswith("# "):
            if " = " in line[2:]:
                key, val = line[2:].split(" = ", 1)
                meta[key.strip()] = val.strip()
            continue
        cols = line.split("\t")
        if len(cols) < 10 or "-" in cols[0] or "." in cols[0]:
            continue
        raw_tokens.append({
            "id": int(cols[0]),
            "surface": cols[1],
            "lemma": cols[2],
            "upos": cols[3],
            "rakushu_pos": UD_TO_RAKUSHU_POS.get(cols[3], "OTHER"),
            "xpos": cols[4],
            "head": int(cols[6]) if cols[6].isdigit() else 0,
            "deprel": cols[7],
            "reading": _extract_unidic_reading(cols[9]),
        })
    flush()
    return sentences


def _select_diverse(pool: List[Dict[str, Any]], count: int, avoid_docs: set) -> List[Dict[str, Any]]:
    filtered = [
        s for s in pool
        if 12 <= len(s["text"]) <= 65
        and s["doc_id"] not in avoid_docs
        and len(s["tokens"]) >= 5
    ]
    step = max(1, len(filtered) // count)
    picked: List[Dict[str, Any]] = []
    seen_texts = set()
    for i in range(0, len(filtered), step):
        item = filtered[i]
        if item["text"] in seen_texts:
            continue
        picked.append(item)
        seen_texts.add(item["text"])
        if len(picked) >= count:
            break
    if len(picked) < count:
        for item in filtered:
            if item["text"] not in seen_texts:
                picked.append(item)
                seen_texts.add(item["text"])
                if len(picked) >= count:
                    break
    return picked


def main() -> int:
    print("Downloading UD_Japanese-GSD dev and test CoNLL-U files...")
    with urllib.request.urlopen(f"{UD_BASE}/ja_gsd-ud-dev.conllu", timeout=30) as resp:
        dev_raw = resp.read().decode("utf-8")
    with urllib.request.urlopen(f"{UD_BASE}/ja_gsd-ud-test.conllu", timeout=30) as resp:
        test_raw = resp.read().decode("utf-8")

    dev_pool = _parse_conllu(dev_raw)
    test_pool = _parse_conllu(test_raw)

    dev_selected = _select_diverse(dev_pool, 20, avoid_docs=set())
    dev_docs = {item["doc_id"] for item in dev_selected}
    held_selected = _select_diverse(test_pool, 40, avoid_docs=dev_docs)

    def to_sample(item: Dict[str, Any], idx: int, split: str) -> Dict[str, Any]:
        return {
            "sample_id": f"ud_gsd_{split}_{idx:02d}",
            "split_key": f"ud_gsd:{item['sent_id']}",
            "source_sent_id": item["sent_id"],
            "source_doc_id": item["doc_id"],
            "text": item["text"],
            "sentences": [item["text"]],
            "tokens": item["tokens"],
            "annotation_source": "external_ud_treebank",
            "human_reviewed": True,
        }

    payload = {
        "dataset_id": "nlp_ud_gsd_v1",
        "version": "1.0.0",
        "source": "https://github.com/UniversalDependencies/UD_Japanese-GSD (master: ja_gsd-ud-dev.conllu, ja_gsd-ud-test.conllu)",
        "license": "CC BY-SA 4.0 (Universal Dependencies / Google Universal Dependency Treebanks v2.0)",
        "annotation_methodology": "external_ud_treebank",
        "human_reviewed": True,
        "known_limitations": [
            "60-sentence subset (20 dev from UD dev, 40 held_out from UD test) rather than full treebank.",
            "UD Japanese GSD uses Short Unit Words (SUW); Rakushu NlpService intentionally merges adjacent NOUN tokens, lowering exact-span alignment against SUW.",
            "UnidicInfo[4] records phonological pronunciation (e.g. ヘンコー) whereas GiNZA reading_form(True) outputs orthographic kana (ヘンコウ).",
            "UD GSD maps PRON/NUM/SYM to distinct UPOS tags; NlpService.GINZA_POS_MAP maps PRON/NUM/SYM/PART to OTHER whereas Janome maps pronoun/numeral nouns under 名詞 -> NOUN.",
        ],
        "splits": {
            "dev": [to_sample(s, i, "dev") for i, s in enumerate(dev_selected, start=1)],
            "held_out": [to_sample(s, i, "held_out") for i, s in enumerate(held_selected, start=1)],
        },
    }

    errors = validate_dataset_payload(payload)
    if errors:
        raise RuntimeError(f"Dataset validation failed: {errors}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_PATH} (dev={len(dev_selected)}, held_out={len(held_selected)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
