#!/usr/bin/env python3
"""Build EN/PL balanced pico-t (40,000 tokens) per unpolar R1 card 071 / ADR-0064.

Compared to the M-2026-11-24 global-rank Latin trim (which suffered 1.47x Polish
token inflation), this script reserves an explicit deterministic quota for tokens
containing Polish diacritics whose letters belong strictly to the EN/PL alphabet
(ADR-0053), closes them under BPE merges, and fills the remaining 40,000-token
budget with EN/PL Latin/ASCII subwords in merge-rank order (closed under merges).

Rows of tied Q8_0 `token_embd.weight` (1,088 bytes/row) are sliced byte-exactly
without requantization or training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter
from gguf.constants import GGMLQuantizationType

RULE_VERSION = "en-pl-balanced-merge-closed-v1"

CODES = tuple((
    "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z "
    "AA AB AC AD AF AK AL AM AP AR AW BA BC BI BO BP CA CC CD CE CH CI CO CS CT CY DA DF DP DR EA EC ED EF EL EM EN EO "
    "ER ES ET FA FC FI FP FR GA GB GC GI GP HD HL HO HP IA IB IC ID IE IG II IL IM IO IP IR IV IZ KE KS LA LC LE LI MA "
    "MC MI MO MP MS NE NF NG NI NP NS NY OB OC OG OL OM OO OP OS OT PA PC PG PI PK PL PP PR PS PU RA RD RE RL RO RP RR "
    "SA SC SD SE SI SK SL SM SP SS ST SW TA TC TE TM TP TR TS TV TX TY UB UD UE UK UL UM UN UR UT VI WA WD WI WO WW XX "
    "ZE aa ab ac ad ae af ag ak al am an ar as at au ba bb be bi bl bo br bs bu by ca ce ch ci ck co cs ct cu cy cz da "
    "dd de di dl do dr ds dt du dy dz ea ec ed ee ej ek el em en ep er es et ew ex ez fa fe ff fi fl fo fr ft fu fy ga "
    "ge").split())

PL_DIACRITICS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
EN_PL_LETTERS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") | PL_DIACRITICS
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\U0001F1E6-\U0001F1FF]")


def bytes_to_unicode() -> dict[int, str]:
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    mapped = printable[:]
    shift = 0
    for code in range(256):
        if code not in printable:
            printable.append(code)
            mapped.append(256 + shift)
            shift += 1
    return dict(zip(printable, (chr(v) for v in mapped)))


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {ch: code for code, ch in BYTE_ENCODER.items()}


def decode_token(text: str) -> str | None:
    try:
        raw = bytes(BYTE_DECODER[ch] for ch in text)
    except KeyError:
        return None
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return decoded if decoded else None


def is_en_pl_only(decoded: str) -> bool:
    for ch in decoded:
        if ch.isspace() or ch.isdigit() or EMOJI.match(ch):
            continue
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            continue
        if ch in EN_PL_LETTERS:
            continue
        return False
    return True


def has_pl_diacritic(decoded: str) -> bool:
    return any(ch in PL_DIACRITICS for ch in decoded)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Source basal-omni-pico-Q8_0.gguf")
    parser.add_argument("--reference-dir", required=True, help="Directory with pico tokenizer.json & metadata")
    parser.add_argument("--out-gguf", required=True)
    parser.add_argument("--out-dir", required=True, help="Output directory for tokenizer.json and metadata")
    parser.add_argument("--target-tokens", type=int, default=40000)
    parser.add_argument("--pl-quota", type=int, default=6000, help="Max Polish-diacritic EN/PL tokens before ASCII fill")
    args = parser.parse_args()

    reader = GGUFReader(args.source)
    tokens_field = reader.fields["tokenizer.ggml.tokens"]
    types_field = reader.fields["tokenizer.ggml.token_type"]
    merges_field = reader.fields["tokenizer.ggml.merges"]

    def string_at(field, index: int) -> str:
        return bytes(field.parts[field.data[index]]).decode("utf-8", "replace")

    tokens = [string_at(tokens_field, i) for i in range(len(tokens_field.data))]
    types = [int(types_field.parts[types_field.data[i]][0]) for i in range(len(types_field.data))]
    merges = [string_at(merges_field, i) for i in range(len(merges_field.data))]

    index_of = {t: i for i, t in enumerate(tokens)}
    produced_rank: dict[str, int] = {}
    merge_parts: dict[str, tuple[str, str]] = {}
    for rank, merge in enumerate(merges):
        left, _, right = merge.partition(" ")
        joined = left + right
        if joined not in produced_rank:
            produced_rank[joined] = rank
            merge_parts[joined] = (left, right)

    byte_tokens = {t for t in tokens if len(t) == 1 and t in BYTE_DECODER}
    special = {tokens[i] for i, k in enumerate(types) if k in (3, 4)}
    codes = set()
    for code in CODES:
        enc = "".join(BYTE_ENCODER[b] for b in code.encode("utf-8"))
        if enc in index_of:
            codes.add(enc)

    always = byte_tokens | special | codes

    pl_candidates: list[tuple[int, str]] = []
    ascii_candidates: list[tuple[int, str]] = []
    for t in tokens:
        if t in always:
            continue
        dec = decode_token(t)
        if dec is None or not is_en_pl_only(dec):
            continue
        rank = produced_rank.get(t, -1)
        if has_pl_diacritic(dec):
            pl_candidates.append((rank, t))
        else:
            ascii_candidates.append((rank, t))

    pl_candidates.sort(key=lambda pair: (pair[0], index_of[pair[1]]))
    ascii_candidates.sort(key=lambda pair: (pair[0], index_of[pair[1]]))

    def close_merges(initial: set[str]) -> set[str]:
        kept = set(initial)
        stack = list(kept)
        while stack:
            tok = stack.pop()
            parts = merge_parts.get(tok)
            if parts is None:
                continue
            for part in parts:
                if part not in kept and part in index_of:
                    kept.add(part)
                    stack.append(part)
        return kept

    # Step 1: Select Polish-diacritic EN/PL tokens up to pl_quota
    pl_selected = {t for _, t in pl_candidates[: args.pl_quota]}
    base_kept = close_merges(always | pl_selected)

    # Step 2: Binary search ASCII/EN-PL merge-rank prefix to hit target_tokens
    def build_with_ascii(n_ascii: int) -> set[str]:
        extra = {t for _, t in ascii_candidates[:n_ascii]}
        return close_merges(base_kept | extra)

    lo, hi = 0, len(ascii_candidates)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(build_with_ascii(mid)) < args.target_tokens:
            lo = mid + 1
        else:
            hi = mid
    kept = build_with_ascii(lo)
    # If binary search overshot by a few closure tokens, step back to stay <= target_tokens
    while len(kept) > args.target_tokens and lo > 0:
        lo -= 1
        kept = build_with_ascii(lo)

    kept_ids = sorted(index_of[t] for t in kept)
    new_tokens = [tokens[old] for old in kept_ids]
    new_types = [types[old] for old in kept_ids]
    new_index = {t: i for i, t in enumerate(new_tokens)}
    new_merges = [
        m for m in merges
        if (lambda p: p[0] in new_index and p[2] in new_index and (p[0] + p[2]) in new_index)(m.partition(" "))
    ]

    print(
        f"pl_candidates={len(pl_candidates)}, pl_quota={args.pl_quota}, "
        f"ascii_selected={lo}, kept_tokens={len(kept_ids)}, kept_merges={len(new_merges)}"
    )

    embedding = next(t for t in reader.tensors if t.name == "token_embd.weight")
    if embedding.tensor_type != GGMLQuantizationType.Q8_0:
        raise SystemExit(f"Expected Q8_0 token_embd.weight, got {embedding.tensor_type}")
    row_len = int(embedding.shape[0])
    rows = int(embedding.shape[1])
    row_bytes = (row_len // 32) * 34
    raw = embedding.data.reshape(rows, row_bytes)
    sliced = np.ascontiguousarray(raw[kept_ids, :])

    out_gguf = Path(args.out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_gguf), arch=reader.fields["general.architecture"].contents())
    replaced = {
        "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
        "tokenizer.ggml.scores", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count",
        "general.architecture",
    }
    remapped = {
        "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.separator_token_id",
    }
    for key, field in reader.fields.items():
        if key in replaced:
            continue
        vtype = field.types[0]
        if key in remapped:
            old = int(field.contents())
            if old >= len(tokens) or tokens[old] not in new_index:
                continue
            writer.add_key_value(key, new_index[tokens[old]], vtype)
            continue
        if vtype == GGUFValueType.ARRAY:
            writer.add_key_value(key, field.contents(), GGUFValueType.ARRAY, field.types[1])
        else:
            writer.add_key_value(key, field.contents(), vtype)

    writer.add_key_value("general.name", f"basal-omni-pico-t-balanced-pl{args.pl_quota}", GGUFValueType.STRING)
    writer.add_token_list(new_tokens)
    writer.add_token_types(new_types)
    writer.add_token_merges(new_merges)

    for tensor in reader.tensors:
        if tensor.name == "token_embd.weight":
            writer.add_tensor("token_embd.weight", sliced, raw_dtype=GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    ref_dir = Path(args.reference_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("basal.json", "CALIBRATION.json", "chat_template.jinja", "config.json", "tokenizer_config.json"):
        src = ref_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    cal_gguf = ref_dir / "pico-CALIBRATION.gguf.json"
    if cal_gguf.exists():
        shutil.copy2(cal_gguf, out_dir / "CALIBRATION.gguf.json")

    reference = json.loads((ref_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model = reference["model"]
    model["vocab"] = {t: i for i, t in enumerate(new_tokens)}
    first_merge = model["merges"][0] if model["merges"] else ""
    if isinstance(first_merge, list):
        model["merges"] = [m.split(" ", 1) for m in new_merges]
    else:
        model["merges"] = list(new_merges)
    kept_set = set(new_tokens)
    reference["added_tokens"] = [e for e in reference.get("added_tokens", []) if e["content"] in kept_set]
    for entry in reference["added_tokens"]:
        enc = "".join(BYTE_ENCODER[b] for b in entry["content"].encode("utf-8"))
        entry["id"] = new_index.get(entry["content"], new_index.get(enc, entry["id"]))
    (out_dir / "tokenizer.json").write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")

    record = {
        "trim_rule_version": RULE_VERSION,
        "pl_quota": args.pl_quota,
        "kept_tokens": len(kept_ids),
        "kept_merges": len(new_merges),
        "artifact_bytes": out_gguf.stat().st_size,
        "artifact_sha256": hashlib.sha256(out_gguf.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256((out_dir / "tokenizer.json").read_bytes()).hexdigest(),
    }
    out_gguf.with_suffix(".derivation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
