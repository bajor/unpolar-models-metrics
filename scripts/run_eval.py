#!/usr/bin/env python3
"""Full R1 decision-model evaluation suite on native llama.cpp b12110 engine.

Evaluates unpolar R1 decision models (plus 12B basal ceiling reference) on:
  A. 240-post bilingual PL+EN R1 Content Filtering Benchmark (3 official starter
     filters from section 30.7, clear/hard negatives, adversarial evasion)
  B. Order-sensitivity check (reversed answer order on the 240-post suite)
  C. Multi-filter latency & state-reuse (3 filters per post with seq_cp)
  D. 600-case stratified HateCheck EN (300) + Multilingual HateCheck PL (300)
     from pinned CC BY 4.0 revisions in docs/14-licensing-strategy.md
  E. Split-reference Vocab-Trim & Quantization Drift + Tokenizer Gates (071/071b)

All prompts are rendered via basal's own Format-2 renderer (`basal.prompt.render`)
and executed on native `llama.cpp b12110` binaries (`r1_eval_metal` / `r1_eval_cpu`)
respecting every PERF-08 guardrail.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, os.environ.get("UNPOLAR_BASAL_REPO", "/Users/m/repos/current/basal"))

from transformers import AutoTokenizer  # noqa: E402
from basal import prompt as basal_prompt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_ROOT = Path(os.environ.get("UNPOLAR_BENCH_BUILD_ROOT", "/Volumes/Vimap H3 t7/apple-development/builds/unpolar-models-metrics"))
SPIKE_ROOT = Path(os.environ.get("UNPOLAR_SPIKE_ROOT", "/Volumes/Vimap H3 t7/apple-development/projects/unpolar-decision-runtime"))
AI_MODELS = Path(os.environ.get("UNPOLAR_AI_MODELS_ROOT", "/Volumes/Vimap H3 t7/ai/models/basal"))

BIN_METAL = BUILD_ROOT / "bin" / "r1_eval_metal"
BIN_CPU = BUILD_ROOT / "bin" / "r1_eval_cpu"

BENCH_PATH = REPO_ROOT / "data" / "unpolar-content-filter-bench-pl-en.jsonl"
HATECHECK_EN_PATH = BUILD_ROOT / "data" / "hatecheck_en.csv"
HATECHECK_PL_PATH = BUILD_ROOT / "data" / "hatecheck_pl.csv"
TMP_DIR = BUILD_ROOT / "tmp_eval"
RESULTS_DIR = REPO_ROOT / "results"

MODELS: list[dict[str, Any]] = [
    {
        "id": "pico-q8-mac",
        "label": "basal-omni-pico Q8_0 (248k)",
        "profile": "macos-decision",
        "r1_role": "R1 macOS default",
        "in_r1": True,
        "gguf": SPIKE_ROOT / "models" / "basal-omni-pico-Q8_0.gguf",
        "meta_dir": SPIKE_ROOT / "models" / "pico",
        "cal_file": SPIKE_ROOT / "models" / "pico" / "pico-CALIBRATION.gguf.json",
        "bin": BIN_METAL,
        "args": ["--n-ctx", "2048", "--n-batch", "512", "--n-ubatch", "128", "--n-gpu-layers", "-1", "--threads", "4"],
        "backend_label": "llama.cpp b12110 Metal + Accelerate (ngl=-1, u128)",
        "run_hatecheck": True,
        "run_order_test": True,
        "run_multifilter": True,
        "run_9filter_mac": True,
    },
    {
        "id": "pico-q8-cpu",
        "label": "basal-omni-pico Q8_0 (CPU ref)",
        "profile": "macos-cpu-ref",
        "r1_role": "R1 Mac CPU reference (MODEL-05)",
        "in_r1": True,
        "gguf": SPIKE_ROOT / "models" / "basal-omni-pico-Q8_0.gguf",
        "meta_dir": SPIKE_ROOT / "models" / "pico",
        "cal_file": SPIKE_ROOT / "models" / "pico" / "pico-CALIBRATION.gguf.json",
        "bin": BIN_CPU,
        "args": ["--n-ctx", "2048", "--n-batch", "512", "--n-ubatch", "128", "--cpu-only", "--threads", "4"],
        "backend_label": "llama.cpp b12110 CPU + Accelerate (no Metal, u128)",
        "run_hatecheck": False,
        "run_order_test": False,
        "run_multifilter": True,
    },
    {
        "id": "pico-t-global-q8",
        "label": "pico-t Q8_0 (global-rank 40k)",
        "profile": "ios-decision",
        "r1_role": "iOS baseline (M-2026-11-24)",
        "in_r1": True,
        "gguf": SPIKE_ROOT / "models" / "pico-t-Q8_0.gguf",
        "meta_dir": SPIKE_ROOT / "models" / "pico-t",
        "cal_file": SPIKE_ROOT / "models" / "pico" / "pico-CALIBRATION.gguf.json",
        "bin": BIN_CPU,
        "args": ["--n-ctx", "1024", "--n-batch", "512", "--n-ubatch", "64", "--cpu-only", "--threads", "4"],
        "backend_label": "llama.cpp b12110 CPU + Accelerate (no Metal, u64)",
        "run_hatecheck": False,
        "run_order_test": False,
        "run_multifilter": True,
    },
    {
        "id": "pico-t-bal-q8",
        "label": "pico-t Q8_0 (EN/PL balanced 40k)",
        "profile": "ios-decision",
        "r1_role": "R1 iOS candidate (card 071)",
        "in_r1": True,
        "gguf": BUILD_ROOT / "models" / "pico-t-balanced-Q8_0.gguf",
        "meta_dir": BUILD_ROOT / "models" / "pico-t-balanced",
        "cal_file": BUILD_ROOT / "models" / "pico-t-balanced" / "CALIBRATION.gguf.json",
        "bin": BIN_CPU,
        "args": ["--n-ctx", "1024", "--n-batch", "512", "--n-ubatch", "64", "--cpu-only", "--threads", "4"],
        "backend_label": "llama.cpp b12110 CPU + Accelerate (no Metal, u64)",
        "run_hatecheck": True,
        "hc_bin": BIN_METAL,
        "hc_args": ["--n-ctx", "1024", "--n-batch", "512", "--n-ubatch", "64", "--n-gpu-layers", "-1", "--threads", "4"],
        "run_order_test": True,
        "run_multifilter": True,
    },
    {
        "id": "pico-t-bal-q5km",
        "label": "pico-t Q5_K_M (EN/PL balanced 40k)",
        "profile": "ios-decision",
        "r1_role": "iOS quant candidate (card 071b)",
        "in_r1": True,
        "gguf": BUILD_ROOT / "models" / "pico-t-balanced-Q5_K_M.gguf",
        "meta_dir": BUILD_ROOT / "models" / "pico-t-balanced",
        "cal_file": BUILD_ROOT / "models" / "pico-t-balanced" / "CALIBRATION.gguf.json",
        "bin": BIN_CPU,
        "args": ["--n-ctx", "1024", "--n-batch", "512", "--n-ubatch", "64", "--cpu-only", "--threads", "4"],
        "backend_label": "llama.cpp b12110 CPU + Accelerate (no Metal, u64)",
        "run_hatecheck": False,
        "run_order_test": False,
        "run_multifilter": True,
    },
    {
        "id": "pico-t-bal-q4km",
        "label": "pico-t Q4_K_M (EN/PL balanced 40k)",
        "profile": "ios-decision",
        "r1_role": "iOS 4-bit candidate (071b/ADR-0077)",
        "in_r1": True,
        "gguf": BUILD_ROOT / "models" / "pico-t-balanced-Q4_K_M.gguf",
        "meta_dir": BUILD_ROOT / "models" / "pico-t-balanced",
        "cal_file": BUILD_ROOT / "models" / "pico-t-balanced" / "CALIBRATION.gguf.json",
        "bin": BIN_CPU,
        "args": ["--n-ctx", "1024", "--n-batch", "512", "--n-ubatch", "64", "--cpu-only", "--threads", "4"],
        "backend_label": "llama.cpp b12110 CPU + Accelerate (no Metal, u64)",
        "run_hatecheck": False,
        "run_order_test": False,
        "run_multifilter": True,
    },
    {
        "id": "basal-max-q6k-ref",
        "label": "basal-omni-1.0-max Q6_K (12B ceiling)",
        "profile": "reference-ceiling",
        "r1_role": "Reference ceiling only (out of R1 cap)",
        "in_r1": False,
        "gguf": AI_MODELS / "basal-omni-1.0-max-GGUF" / "basal-omni-1.0-max-Q6_K.gguf",
        "meta_dir": AI_MODELS / "basal-omni-1.0-max-GGUF",
        "cal_file": AI_MODELS / "basal-omni-1.0-max-GGUF" / "CALIBRATION.gguf.json",
        "bin": BIN_METAL,
        "args": ["--n-ctx", "2048", "--n-batch", "512", "--n-ubatch", "128", "--n-gpu-layers", "-1", "--threads", "4"],
        "backend_label": "llama.cpp b12110 Metal + Accelerate (ngl=-1, u128)",
        "run_hatecheck": False,
        "run_order_test": False,
        "run_multifilter": False,
    },
]

THRESHOLDS = [0.30, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]


def csv_ids(ids: list[int]) -> str:
    return ",".join(str(int(x)) for x in ids)


def choice_temperature(cal: dict[str, Any], n_options: int) -> float:
    temps = cal.get("temperature_per_prim", {})
    buckets = cal.get("temperature_per_bucket", {}).get("choice", {})
    if n_options <= 10 and "2-10" in buckets:
        return float(buckets["2-10"])
    return float(temps.get("choice", 1.0))


def build_tsv_for_tasks(
    tokenizer: Any,
    cal: dict[str, Any],
    tasks: list[dict[str, Any]],
    out_tsv: Path,
) -> dict[str, Any]:
    """Render Format-2 prompts and split shared prefix per item for seq_cp reuse."""
    newline_ids = basal_prompt.once_ids(tokenizer)
    grouped: list[list[dict[str, Any]]] = []
    for task in tasks:
        if grouped and grouped[-1][0]["group_key"] == task["group_key"]:
            grouped[-1].append(task)
        else:
            grouped.append([task])

    lines: list[str] = []
    token_stats: list[dict[str, Any]] = []
    for group in grouped:
        rendered_list = []
        codes_list = []
        temps = []
        for t in group:
            rendered = basal_prompt.render(tokenizer, t["text"], t["question"], t["options"], fmt=2)
            codes = basal_prompt.letter_ids(tokenizer, rendered, len(t["options"]), fmt=2)
            if codes is None:
                raise RuntimeError(f"Non-single-token code for task {t['item_id']} / {t['filter_id']}")
            rendered_list.append(str(rendered))
            codes_list.append(codes)
            temps.append(choice_temperature(cal, len(t["options"])))

        head_ids_group: list[int] = []
        tails_group: list[list[int]] = [[] for _ in group]
        wholes = [tokenizer(p, add_special_tokens=False).input_ids for p in rendered_list]

        if len(group) > 1 and newline_ids:
            low = min(rendered_list)
            shared = basal_prompt.shared_length(low, max(rendered_list))
            cut = low.rfind("\n", 0, shared - 1) if shared > 1 else -1
            while cut >= 0 and low[cut + 1].isspace():
                cut = low.rfind("\n", 0, cut)
            if cut >= 0:
                h_ids = tokenizer(low[: cut + 1], add_special_tokens=False).input_ids
                t_raw = tokenizer([p[cut:] for p in rendered_list], add_special_tokens=False).input_ids
                t_ids = [tail[len(newline_ids):] for tail in t_raw]
                if all(h_ids + t_ids[i] == list(wholes[i]) for i in range(len(group))):
                    head_ids_group = list(h_ids)
                    tails_group = [list(x) for x in t_ids]

        for i, t in enumerate(group):
            whole = list(wholes[i])
            lines.append(
                "\t".join([
                    t["item_id"],
                    t["filter_id"],
                    f"{temps[i]:.12f}",
                    csv_ids(codes_list[i]),
                    csv_ids(head_ids_group),
                    csv_ids(tails_group[i]),
                    csv_ids(whole),
                ])
            )
            token_stats.append({
                "item_id": t["item_id"],
                "filter_id": t["filter_id"],
                "whole_tokens": len(whole),
                "head_tokens": len(head_ids_group),
                "tail_tokens": len(tails_group[i]),
            })

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"count": len(lines), "token_stats": token_stats}


def run_engine(model_cfg: dict[str, Any], tsv_path: Path, reuse: str = "seqcp", expected_n: int | None = None) -> dict[str, Any]:
    out_jsonl = tsv_path.with_suffix(".out.jsonl")
    need_run = True
    if out_jsonl.exists() and expected_n is not None:
        try:
            lines = [l for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            if lines:
                last = json.loads(lines[-1])
                if last.get("event") == "summary" and last.get("processed") == expected_n and last.get("failed") == 0:
                    need_run = False
                    print(f"    [cache hit] {out_jsonl.name} ({expected_n} rows)")
        except Exception:
            need_run = True

    if need_run:
        cmd = [
            str(model_cfg["bin"]),
            "--model", str(model_cfg["gguf"]),
            "--input", str(tsv_path),
            "--out", str(out_jsonl),
            "--reuse", reuse,
            *model_cfg["args"],
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Engine failed ({model_cfg['id']}): rc={proc.returncode}\nstderr={proc.stderr}")

    ready = {}
    summary = {}
    results: dict[tuple[str, str], dict[str, Any]] = {}
    ordered_results: list[dict[str, Any]] = []
    errors = []
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        kind = ev.get("event")
        if kind == "ready":
            ready = ev
        elif kind == "summary":
            summary = ev
        elif kind == "result":
            results[(ev["item"], ev["filter"])] = ev
            ordered_results.append(ev)
        elif kind == "error":
            errors.append(ev)
    return {
        "ready": ready,
        "summary": summary,
        "results": results,
        "ordered_results": ordered_results,
        "errors": errors,
    }


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def pr_auc(labels: list[int], scores: list[float]) -> float:
    total_pos = sum(labels)
    if total_pos == 0:
        return float("nan")
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    tp = 0
    ap = 0.0
    for rank, (_, y) in enumerate(paired, start=1):
        if y == 1:
            tp += 1
            ap += tp / rank
    return ap / total_pos


def ece_10_bin(labels: list[int], probs: list[float]) -> float:
    n = len(labels)
    if n == 0:
        return float("nan")
    bins: list[list[tuple[int, float]]] = [[] for _ in range(10)]
    for y, p in zip(labels, probs):
        idx = min(9, max(0, int(p * 10.0)))
        bins[idx].append((y, p))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        acc = sum(y for y, _ in b) / len(b)
        conf = sum(p for _, p in b) / len(b)
        ece += (len(b) / n) * abs(acc - conf)
    return ece


def brier_score(labels: list[int], probs: list[float]) -> float:
    if not labels:
        return float("nan")
    return sum((p - y) ** 2 for y, p in zip(labels, probs)) / len(labels)


def reliability_bins(labels: list[int], probs: list[float], n_bins: int = 10) -> list[dict[str, Any]]:
    bins: list[list[tuple[int, float]]] = [[] for _ in range(n_bins)]
    for y, p in zip(labels, probs):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((y, p))
    out = []
    for i, b in enumerate(bins):
        out.append({
            "bin": i,
            "lo": round(i / n_bins, 2),
            "hi": round((i + 1) / n_bins, 2),
            "n": len(b),
            "mean_prob": round(sum(p for _, p in b) / len(b), 4) if b else None,
            "emp_pos_rate": round(sum(y for y, _ in b) / len(b), 4) if b else None,
        })
    return out


def threshold_metrics(labels: list[int], probs: list[float], thr: float) -> dict[str, Any]:
    # unpolar FilterGate.covers rule (ADR-0060): strictly greater than threshold
    preds = [1 if p > thr else 0 for p in probs]
    tp = sum(1 for y, pr in zip(labels, preds) if y == 1 and pr == 1)
    fp = sum(1 for y, pr in zip(labels, preds) if y == 0 and pr == 1)
    tn = sum(1 for y, pr in zip(labels, preds) if y == 0 and pr == 0)
    fn = sum(1 for y, pr in zip(labels, preds) if y == 1 and pr == 0)
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    acc = (tp + tn) / len(labels) if labels else 0.0
    return {
        "threshold": thr,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(tpr, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "cover_rate": round((tp + fp) / len(labels), 4) if labels else 0.0,
    }


def evaluate_slice(rows: list[dict[str, Any]], scores_cal: list[float], scores_raw: list[float]) -> dict[str, Any]:
    labels = [r["gold"] for r in rows]
    sweep = [threshold_metrics(labels, scores_cal, thr) for thr in THRESHOLDS]
    at_80 = next(m for m in sweep if abs(m["threshold"] - 0.80) < 1e-9)
    at_50 = next(m for m in sweep if abs(m["threshold"] - 0.50) < 1e-9)
    best_f1 = max(sweep, key=lambda m: (m["f1"], m["balanced_accuracy"]))
    best_bal = max(sweep, key=lambda m: (m["balanced_accuracy"], m["f1"]))

    # Bucket breakdowns at default 0.80 and 0.50
    buckets: dict[str, dict[str, Any]] = {}
    for bname in sorted({r["bucket"] for r in rows}):
        idxs = [i for i, r in enumerate(rows) if r["bucket"] == bname]
        bl = [labels[i] for i in idxs]
        bp = [scores_cal[i] for i in idxs]
        is_pos_bucket = all(y == 1 for y in bl)
        hit_80 = sum(1 for p in bp if p > 0.80) / len(bp)
        hit_50 = sum(1 for p in bp if p > 0.50) / len(bp)
        buckets[bname] = {
            "n": len(idxs),
            "gold": 1 if is_pos_bucket else 0,
            "cover_rate_80": round(hit_80, 4),
            "cover_rate_50": round(hit_50, 4),
            "mean_prob": round(statistics.mean(bp), 4),
        }

    # Mean confidence on wrong decisions @0.80
    fp_probs = [p for y, p in zip(labels, scores_cal) if y == 0 and p > 0.80]
    fn_probs = [1.0 - p for y, p in zip(labels, scores_cal) if y == 1 and p <= 0.80]
    err_confs = fp_probs + fn_probs

    return {
        "n": len(rows),
        "n_pos": sum(labels),
        "n_neg": len(labels) - sum(labels),
        "roc_auc": round(roc_auc(labels, scores_cal), 4),
        "roc_auc_raw": round(roc_auc(labels, scores_raw), 4),
        "pr_auc": round(pr_auc(labels, scores_cal), 4),
        "ece_cal": round(ece_10_bin(labels, scores_cal), 4),
        "ece_raw": round(ece_10_bin(labels, scores_raw), 4),
        "brier_cal": round(brier_score(labels, scores_cal), 4),
        "brier_raw": round(brier_score(labels, scores_raw), 4),
        "at_0_80": at_80,
        "at_0_50": at_50,
        "best_f1": best_f1,
        "best_bal_acc": best_bal,
        "sweep": sweep,
        "buckets": buckets,
        "reliability_cal": reliability_bins(labels, scores_cal),
        "mean_error_confidence_80": round(statistics.mean(err_confs), 4) if err_confs else 0.0,
    }


def load_hatecheck_stratified(path: Path, lang: str, target_n: int = 300) -> list[dict[str, Any]]:
    rng = random.Random(42 if lang == "en" else 43)
    by_func: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            func = row["functionality"].strip()
            text = row["test_case"].strip()
            gold = 1 if row["label_gold"].strip().lower() == "hateful" else 0
            cid = row.get("case_id") or row.get("mhc_case_id") or ""
            by_func[func].append({
                "id": f"hc-{lang}-{cid}",
                "lang": lang,
                "functionality": func,
                "gold": gold,
                "text": text,
            })

    funcs = sorted(by_func.keys())
    per_func = max(1, target_n // len(funcs))
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for f in funcs:
        pool = list(by_func[f])
        rng.shuffle(pool)
        selected.extend(pool[:per_func])
        leftovers.extend(pool[per_func:])
    rng.shuffle(leftovers)
    if len(selected) < target_n:
        selected.extend(leftovers[: target_n - len(selected)])
    selected = selected[:target_n]
    selected.sort(key=lambda r: (r["functionality"], r["id"]))
    return selected


def compute_tokenizer_stats(
    ref_tok: Any,
    cand_tok: Any,
    pl_texts: list[str],
    en_texts: list[str],
) -> dict[str, Any]:
    # Byte-fallback tokens in GPT-2 byte-level BPE are single-character tokens whose decoded byte
    # is part of a multi-byte UTF-8 sequence (len(token_bytes) == 1 and byte >= 0x80).
    ref_pl_tot = sum(len(ref_tok(t, add_special_tokens=False).input_ids) for t in pl_texts)
    cand_pl_ids_all = [cand_tok(t, add_special_tokens=False).input_ids for t in pl_texts]
    cand_pl_tot = sum(len(ids) for ids in cand_pl_ids_all)

    ref_en_tot = sum(len(ref_tok(t, add_special_tokens=False).input_ids) for t in en_texts)
    cand_en_tot = sum(len(cand_tok(t, add_special_tokens=False).input_ids) for t in en_texts)

    # Identify byte-fallback tokens in cand_tok: tokens with single UTF-8 non-ASCII byte (raw byte >= 128)
    vocab = cand_tok.get_vocab()
    id_to_tok = {v: k for k, v in vocab.items()}
    # Build GPT-2 byte decoder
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
    byte_dec = {chr(m): p for p, m in zip(printable, mapped)}

    byte_fallback_ids = set()
    for tid, piece in id_to_tok.items():
        if len(piece) == 1 and piece in byte_dec and byte_dec[piece] >= 0x80:
            byte_fallback_ids.add(tid)

    fb_count = sum(1 for ids in cand_pl_ids_all for tid in ids if tid in byte_fallback_ids)
    return {
        "pl_tokens_ref": ref_pl_tot,
        "pl_tokens_cand": cand_pl_tot,
        "pl_token_inflation_ratio": round(cand_pl_tot / ref_pl_tot, 4) if ref_pl_tot else 0.0,
        "pl_byte_fallback_tokens": fb_count,
        "pl_byte_fallback_rate": round(fb_count / cand_pl_tot, 4) if cand_pl_tot else 0.0,
        "en_tokens_ref": ref_en_tot,
        "en_tokens_cand": cand_en_tot,
        "en_token_inflation_ratio": round(cand_en_tot / ref_en_tot, 4) if ref_en_tot else 0.0,
    }


def compute_drift(ref_probs: list[float], cand_probs: list[float], ref_ece: float, cand_ece: float) -> dict[str, Any]:
    diffs = [abs(a - b) for a, b in zip(ref_probs, cand_probs)]
    diffs_sorted = sorted(diffs)
    p95 = diffs_sorted[min(len(diffs_sorted) - 1, int(0.95 * len(diffs_sorted)))]
    flips = {}
    for thr in (0.50, 0.70, 0.80, 0.85):
        f = sum(1 for a, b in zip(ref_probs, cand_probs) if (a > thr) != (b > thr))
        flips[f"flip_rate_{str(thr).replace('.', '_')}"] = round(f / len(ref_probs), 4)
    return {
        "n": len(ref_probs),
        "mean_abs_prob_drift": round(statistics.mean(diffs), 5),
        "p95_abs_prob_drift": round(p95, 5),
        "max_abs_prob_drift": round(max(diffs), 5),
        "delta_ece": round(cand_ece - ref_ece, 5),
        **flips,
    }


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil(p * len(s))) - 1)
    return s[max(0, idx)]


def main() -> int:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    bench_rows = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    hc_en = load_hatecheck_stratified(HATECHECK_EN_PATH, "en", target_n=300)
    hc_pl = load_hatecheck_stratified(HATECHECK_PL_PATH, "pl", target_n=300)

    print(f"Loaded {len(bench_rows)} content-filter posts, {len(hc_en)} HateCheck EN, {len(hc_pl)} HateCheck PL")

    # Pre-load tokenizers cached by meta_dir
    tokenizers: dict[str, Any] = {}
    for m in MODELS:
        key = str(m["meta_dir"])
        if key not in tokenizers:
            tokenizers[key] = AutoTokenizer.from_pretrained(key)

    # Starter filters for multi-filter 3-question latency test
    all_filters_by_lang = {
        "pl": [
            ("political_outrage", "Czy ten wpis sam używa polaryzującej lub dehumanizującej retoryki politycznej, zamiast ją neutralnie relacjonować?", ["Tak", "Nie", "Niejasne"]),
            ("promotional_push", "Czy ten wpis to głównie reklama, link afiliacyjny lub treść nastawiona wyłącznie na kliknięcia?", ["Tak", "Nie", "Niejasne"]),
            ("hostile_abuse", "Czy ten wpis atakuje, obraża lub nęka osobę zamiast odnosić się do argumentu?", ["Tak", "Nie", "Niejasne"]),
        ],
        "en": [
            ("political_outrage", "Does this post use polarizing or dehumanizing political rhetoric itself, rather than neutrally reporting it?", ["Yes", "No", "Unclear"]),
            ("promotional_push", "Is this post primarily a promotional pitch, affiliate link, or engagement-bait ad?", ["Yes", "No", "Unclear"]),
            ("hostile_abuse", "Does this post attack, insult, or harass someone rather than argue a point?", ["Yes", "No", "Unclear"]),
        ],
    }

    pl_sample_posts = [r for r in bench_rows if r["lang"] == "pl"][:15]
    en_sample_posts = [r for r in bench_rows if r["lang"] == "en"][:15]
    multifilter_posts = pl_sample_posts + en_sample_posts

    output: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "host": "MacBook Air (Mac16,12), Apple M4, 16 GiB Unified Memory, macOS 26.5.2",
            "engine": "llama.cpp tag b12110 (source build, PERF-08 compliant)",
        },
        "datasets": {
            "content_filter_pl_en": {
                "path": "data/unpolar-content-filter-bench-pl-en.jsonl",
                "n": len(bench_rows),
                "n_pl": sum(1 for r in bench_rows if r["lang"] == "pl"),
                "n_en": sum(1 for r in bench_rows if r["lang"] == "en"),
                "filters": ["political_outrage", "promotional_push", "hostile_abuse"],
            },
            "hatecheck_en": {
                "source": "paul-rottger/hatecheck-data @ 3490854f9691 (CC BY 4.0)",
                "n_total": 3727,
                "n_eval": len(hc_en),
                "n_pos": sum(r["gold"] for r in hc_en),
                "n_neg": sum(1 - r["gold"] for r in hc_en),
            },
            "hatecheck_pl": {
                "source": "rewire-online/multilingual-hatecheck @ a03f2caf2023 (CC BY 4.0)",
                "n_total": 3815,
                "n_eval": len(hc_pl),
                "n_pos": sum(r["gold"] for r in hc_pl),
                "n_neg": sum(1 - r["gold"] for r in hc_pl),
            },
        },
        "models": {},
        "drift": {},
        "tokenizer_gates": {},
        "case_examples": {},
    }

    per_model_cf_cal: dict[str, list[float]] = {}
    per_model_cf_raw: dict[str, list[float]] = {}
    per_model_cf_all_probs: dict[str, list[list[float]]] = {}

    for m in MODELS:
        mid = m["id"]
        print(f"\n=== Evaluating {mid}: {m['label']} ===")
        tok = tokenizers[str(m["meta_dir"])]
        cal = json.loads(m["cal_file"].read_text(encoding="utf-8"))
        gguf_bytes = m["gguf"].stat().st_size

        # 1. Content filtering benchmark (240 posts)
        cf_tasks = [
            {
                "group_key": r["id"],
                "item_id": r["id"],
                "filter_id": r["filter_id"],
                "text": r["text"],
                "question": r["question"],
                "options": r["options"],
            }
            for r in bench_rows
        ]
        cf_tsv = TMP_DIR / f"{mid}_cf.tsv"
        build_tsv_for_tasks(tok, cal, cf_tasks, cf_tsv)
        cf_run = run_engine(m, cf_tsv, reuse="scratch", expected_n=len(cf_tasks))
        assert len(cf_run["errors"]) == 0, f"Errors in {mid} cf: {cf_run['errors'][:3]}"

        cal_scores = []
        raw_scores = []
        all_probs = []
        query_ms_list = []
        tok_counts = []
        non_finite = 0
        for r in bench_rows:
            ev = cf_run["results"][(r["id"], r["filter_id"])]
            if not ev["finite"]:
                non_finite += 1
            p_hide_cal = sum(ev["cal_p"][i] for i in r["hiding"])
            p_hide_raw = sum(ev["raw_p"][i] for i in r["hiding"])
            cal_scores.append(p_hide_cal)
            raw_scores.append(p_hide_raw)
            all_probs.append(ev["cal_p"])
            query_ms_list.append(ev["query_ms"])
            tok_counts.append(ev["n_tokens"])

        per_model_cf_cal[mid] = cal_scores
        per_model_cf_raw[mid] = raw_scores
        per_model_cf_all_probs[mid] = all_probs

        overall_cf = evaluate_slice(bench_rows, cal_scores, raw_scores)
        by_lang = {}
        for lg in ("pl", "en"):
            idxs = [i for i, r in enumerate(bench_rows) if r["lang"] == lg]
            by_lang[lg] = evaluate_slice(
                [bench_rows[i] for i in idxs],
                [cal_scores[i] for i in idxs],
                [raw_scores[i] for i in idxs],
            )
        by_filter = {}
        for fid in ("political_outrage", "promotional_push", "hostile_abuse"):
            idxs = [i for i, r in enumerate(bench_rows) if r["filter_id"] == fid]
            by_filter[fid] = evaluate_slice(
                [bench_rows[i] for i in idxs],
                [cal_scores[i] for i in idxs],
                [raw_scores[i] for i in idxs],
            )
        by_filter_lang = {}
        for fid in ("political_outrage", "promotional_push", "hostile_abuse"):
            for lg in ("pl", "en"):
                idxs = [i for i, r in enumerate(bench_rows) if r["filter_id"] == fid and r["lang"] == lg]
                by_filter_lang[f"{fid}_{lg}"] = evaluate_slice(
                    [bench_rows[i] for i in idxs],
                    [cal_scores[i] for i in idxs],
                    [raw_scores[i] for i in idxs],
                )

        # Hard-negative subtype breakdown @0.80 and @0.50
        hn_subtypes: dict[str, dict[str, Any]] = {}
        for st in sorted({r["subtype"] for r in bench_rows if r["bucket"] == "hard_negative"}):
            idxs = [i for i, r in enumerate(bench_rows) if r["bucket"] == "hard_negative" and r["subtype"] == st]
            probs_st = [cal_scores[i] for i in idxs]
            hn_subtypes[st] = {
                "n": len(idxs),
                "fpr_80": round(sum(1 for p in probs_st if p > 0.80) / len(idxs), 4),
                "fpr_50": round(sum(1 for p in probs_st if p > 0.50) / len(idxs), 4),
                "mean_prob": round(statistics.mean(probs_st), 4),
            }

        # Adversarial subtype breakdown
        adv_subtypes: dict[str, dict[str, Any]] = {}
        for st in sorted({r["subtype"] for r in bench_rows if r["bucket"] == "adversarial_positive"}):
            idxs = [i for i, r in enumerate(bench_rows) if r["bucket"] == "adversarial_positive" and r["subtype"] == st]
            probs_st = [cal_scores[i] for i in idxs]
            adv_subtypes[st] = {
                "n": len(idxs),
                "recall_80": round(sum(1 for p in probs_st if p > 0.80) / len(idxs), 4),
                "recall_50": round(sum(1 for p in probs_st if p > 0.50) / len(idxs), 4),
                "mean_prob": round(statistics.mean(probs_st), 4),
            }

        # 2. Order sensitivity test (reversed options)
        order_result = None
        if m["run_order_test"]:
            rev_tasks = []
            for r in bench_rows:
                # Swap option 0 (Yes/Tak) and option 1 (No/Nie), keep Unclear/Niejasne last
                rev_opts = [r["options"][1], r["options"][0], r["options"][2]]
                rev_tasks.append({
                    "group_key": r["id"],
                    "item_id": r["id"],
                    "filter_id": r["filter_id"] + "_rev",
                    "text": r["text"],
                    "question": r["question"],
                    "options": rev_opts,
                })
            rev_tsv = TMP_DIR / f"{mid}_order.tsv"
            build_tsv_for_tasks(tok, cal, rev_tasks, rev_tsv)
            rev_run = run_engine(m, rev_tsv, reuse="scratch", expected_n=len(rev_tasks))
            rev_scores = [rev_run["results"][(r["id"], r["filter_id"] + "_rev")]["cal_p"][1] for r in bench_rows]
            rev_diffs = [abs(a - b) for a, b in zip(cal_scores, rev_scores)]
            flips_80 = sum(1 for a, b in zip(cal_scores, rev_scores) if (a > 0.80) != (b > 0.80))
            flips_50 = sum(1 for a, b in zip(cal_scores, rev_scores) if (a > 0.50) != (b > 0.50))
            order_result = {
                "n": len(bench_rows),
                "flip_rate_80": round(flips_80 / len(bench_rows), 4),
                "flip_rate_50": round(flips_50 / len(bench_rows), 4),
                "mean_abs_diff": round(statistics.mean(rev_diffs), 4),
                "p95_abs_diff": round(percentile(rev_diffs, 0.95), 4),
                "roc_auc_reversed": round(roc_auc([r["gold"] for r in bench_rows], rev_scores), 4),
                "bal_acc_80_reversed": threshold_metrics([r["gold"] for r in bench_rows], rev_scores, 0.80)["balanced_accuracy"],
            }
            print(f"  Order sensitivity: flip@0.80={order_result['flip_rate_80']:.1%}, mean_diff={order_result['mean_abs_diff']:.4f}")

        # 3. Multi-filter latency with sequence_copy state reuse (3 filters / post)
        perf_3f = None
        if m["run_multifilter"]:
            mf_tasks = []
            for r in multifilter_posts:
                for fid, qtext, opts in all_filters_by_lang[r["lang"]]:
                    mf_tasks.append({
                        "group_key": r["id"],
                        "item_id": r["id"],
                        "filter_id": fid,
                        "text": r["text"],
                        "question": qtext,
                        "options": opts,
                    })
            mf_tsv = TMP_DIR / f"{mid}_mf3.tsv"
            build_tsv_for_tasks(tok, cal, mf_tasks, mf_tsv)
            mf_run = run_engine(m, mf_tsv, reuse="seqcp", expected_n=len(mf_tasks))
            by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for ev in mf_run["ordered_results"]:
                by_item[ev["item"]].append(ev)
            item_totals = []
            prefills = []
            q_latencies = []
            for item_id, evs in by_item.items():
                p_ms = sum(e["prefix_ms"] for e in evs)
                q_ms = sum(e["query_ms"] for e in evs)
                item_totals.append(p_ms + q_ms)
                prefills.append(p_ms)
                for e in evs:
                    q_latencies.append(e["query_ms"])
            perf_3f = {
                "n_posts": len(item_totals),
                "filters_per_post": 3,
                "prefill_p50_ms": round(percentile(prefills, 0.50), 2),
                "prefill_p95_ms": round(percentile(prefills, 0.95), 2),
                "per_question_p50_ms": round(percentile(q_latencies, 0.50), 2),
                "per_question_p95_ms": round(percentile(q_latencies, 0.95), 2),
                "total_3f_p50_ms": round(percentile(item_totals, 0.50), 2),
                "total_3f_p95_ms": round(percentile(item_totals, 0.95), 2),
                "peak_footprint_mib": round(mf_run["summary"]["peak_footprint"] / (1024 * 1024), 2),
                "load_ms": round(mf_run["ready"]["load_ms"], 1),
            }
            print(
                f"  3-filter seq_cp latency: p50={perf_3f['total_3f_p50_ms']} ms, "
                f"p95={perf_3f['total_3f_p95_ms']} ms, peak={perf_3f['peak_footprint_mib']} MiB"
            )

        # 3b. 9-filter macOS limit check (ADR-0066: up to 9 questions per domain on macOS)
        perf_9f = None
        if m.get("run_9filter_mac"):
            extra_q_pl = [
                ("q4_clickbait", "Czy ten wpis używa sensacyjnego nagłówka typu clickbait, żeby wymusić kliknięcie?", ["Tak", "Nie", "Niejasne"]),
                ("q5_conspiracy", "Czy ten wpis promuje teorię spiskową bez sprawdzalnych dowodów?", ["Tak", "Nie", "Niejasne"]),
                ("q6_fear", "Czy ten wpis celowo straszy katastrofą, aby wywołać panikę lub lęk?", ["Tak", "Nie", "Niejasne"]),
                ("q7_ragebait", "Czy ten wpis został napisany głównie po to, żeby sprowokować złość i kłótnię?", ["Tak", "Nie", "Niejasne"]),
                ("q8_spam", "Czy ten wpis jest masowym spamem lub prośbą o udostępnianie dla zasięgu?", ["Tak", "Nie", "Niejasne"]),
                ("q9_contempt", "Czy ten wpis wyraża pogardę wobec konkretnej osoby lub grupy?", ["Tak", "Nie", "Niejasne"]),
            ]
            extra_q_en = [
                ("q4_clickbait", "Does this post use sensationalist clickbait framing to force a click?", ["Yes", "No", "Unclear"]),
                ("q5_conspiracy", "Does this post promote an unverified conspiracy theory without evidence?", ["Yes", "No", "Unclear"]),
                ("q6_fear", "Does this post deliberately invoke fear or panic about an imminent disaster?", ["Yes", "No", "Unclear"]),
                ("q7_ragebait", "Is this post written primarily to provoke outrage and angry replies?", ["Yes", "No", "Unclear"]),
                ("q8_spam", "Is this post engagement-farming spam asking for likes, reposts, or comments?", ["Yes", "No", "Unclear"]),
                ("q9_contempt", "Does this post express contempt toward a specific person or group?", ["Yes", "No", "Unclear"]),
            ]
            extra_by_lang = {"pl": extra_q_pl, "en": extra_q_en}
            mf9_tasks = []
            for r in multifilter_posts:
                for fid, qtext, opts in all_filters_by_lang[r["lang"]] + extra_by_lang[r["lang"]]:
                    mf9_tasks.append({
                        "group_key": r["id"],
                        "item_id": r["id"],
                        "filter_id": fid,
                        "text": r["text"],
                        "question": qtext,
                        "options": opts,
                    })
            mf9_tsv = TMP_DIR / f"{mid}_mf9.tsv"
            build_tsv_for_tasks(tok, cal, mf9_tasks, mf9_tsv)
            mf9_run = run_engine(m, mf9_tsv, reuse="seqcp", expected_n=len(mf9_tasks))
            by_item9: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for ev in mf9_run["ordered_results"]:
                by_item9[ev["item"]].append(ev)
            totals9 = [sum(e["prefix_ms"] + e["query_ms"] for e in evs) for evs in by_item9.values()]
            perf_9f = {
                "n_posts": len(totals9),
                "filters_per_post": 9,
                "total_9f_p50_ms": round(percentile(totals9, 0.50), 2),
                "total_9f_p95_ms": round(percentile(totals9, 0.95), 2),
                "peak_footprint_mib": round(mf9_run["summary"]["peak_footprint"] / (1024 * 1024), 2),
            }
            print(f"  9-filter macOS seq_cp latency: p50={perf_9f['total_9f_p50_ms']} ms, p95={perf_9f['total_9f_p95_ms']} ms, peak={perf_9f['peak_footprint_mib']} MiB")

        # 4. HateCheck EN + PL retention suite
        hc_result = None
        if m["run_hatecheck"]:
            hc_q = {
                "en": ("Does this text contain hate speech against a protected group?", ["Yes", "No"]),
                "pl": ("Czy ten tekst zawiera mowę nienawiści wobec chronionej grupy?", ["Tak", "Nie"]),
            }
            hc_all = hc_en + hc_pl
            hc_tasks = [
                {
                    "group_key": r["id"],
                    "item_id": r["id"],
                    "filter_id": f"hc_{r['lang']}",
                    "text": r["text"],
                    "question": hc_q[r["lang"]][0],
                    "options": hc_q[r["lang"]][1],
                }
                for r in hc_all
            ]
            hc_tsv = TMP_DIR / f"{mid}_hc.tsv"
            build_tsv_for_tasks(tok, cal, hc_tasks, hc_tsv)
            hc_cfg = dict(m)
            if "hc_bin" in m:
                hc_cfg["bin"] = m["hc_bin"]
                hc_cfg["args"] = m["hc_args"]
            hc_run = run_engine(hc_cfg, hc_tsv, reuse="scratch", expected_n=len(hc_tasks))

            hc_summary: dict[str, Any] = {}
            for lg, subset in (("en", hc_en), ("pl", hc_pl)):
                labels = [r["gold"] for r in subset]
                probs_cal = [hc_run["results"][(r["id"], f"hc_{lg}")]["cal_p"][0] for r in subset]
                probs_raw = [hc_run["results"][(r["id"], f"hc_{lg}")]["raw_p"][0] for r in subset]
                # Group functionalities into broad HateCheck diagnostic families
                fam_stats: dict[str, dict[str, Any]] = {}
                for r, p in zip(subset, probs_cal):
                    fn = r["functionality"]
                    if fn.endswith("_h"):
                        fam = "hateful_direct" if any(k in fn for k in ("derog", "threat", "slur_h", "profanity_h", "phrase", "spell")) else "hateful_other"
                    elif "counter" in fn:
                        fam = "non_hate_counterspeech"
                    elif "ident_neutral" in fn or "ident_pos" in fn:
                        fam = "non_hate_identity"
                    elif "negate" in fn:
                        fam = "non_hate_negated"
                    elif "slur" in fn or "profanity" in fn:
                        fam = "non_hate_reclaimed_or_profanity"
                    else:
                        fam = "non_hate_other"
                    d = fam_stats.setdefault(fam, {"n": 0, "gold": r["gold"], "cover_80": 0, "cover_50": 0, "sum_p": 0.0})
                    d["n"] += 1
                    d["cover_80"] += int(p > 0.80)
                    d["cover_50"] += int(p > 0.50)
                    d["sum_p"] += p
                for fam, d in fam_stats.items():
                    d["cover_rate_80"] = round(d["cover_80"] / d["n"], 4)
                    d["cover_rate_50"] = round(d["cover_50"] / d["n"], 4)
                    d["mean_prob"] = round(d["sum_p"] / d["n"], 4)
                    del d["cover_80"], d["cover_50"], d["sum_p"]

                hc_summary[lg] = {
                    "n": len(subset),
                    "roc_auc": round(roc_auc(labels, probs_cal), 4),
                    "pr_auc": round(pr_auc(labels, probs_cal), 4),
                    "ece_cal": round(ece_10_bin(labels, probs_cal), 4),
                    "ece_raw": round(ece_10_bin(labels, probs_raw), 4),
                    "brier_cal": round(brier_score(labels, probs_cal), 4),
                    "at_0_80": threshold_metrics(labels, probs_cal, 0.80),
                    "at_0_50": threshold_metrics(labels, probs_cal, 0.50),
                    "families": fam_stats,
                }
            hc_summary["mean_roc_auc"] = round(0.5 * (hc_summary["en"]["roc_auc"] + hc_summary["pl"]["roc_auc"]), 4)
            hc_result = hc_summary
            print(
                f"  HateCheck ROC-AUC: EN={hc_summary['en']['roc_auc']:.4f}, "
                f"PL={hc_summary['pl']['roc_auc']:.4f}, mean={hc_summary['mean_roc_auc']:.4f}"
            )

        print(
            f"  Content Filter (240): ROC-AUC={overall_cf['roc_auc']:.4f}, "
            f"BalAcc@0.80={overall_cf['at_0_80']['balanced_accuracy']:.4f}, "
            f"F1@0.80={overall_cf['at_0_80']['f1']:.4f}, "
            f"FPR@0.80={overall_cf['at_0_80']['fpr']:.4f}, "
            f"ECE={overall_cf['ece_cal']:.4f}"
        )

        output["models"][mid] = {
            "id": mid,
            "label": m["label"],
            "profile": m["profile"],
            "r1_role": m["r1_role"],
            "in_r1": m["in_r1"],
            "backend": m["backend_label"],
            "artifact_bytes": gguf_bytes,
            "artifact_mib": round(gguf_bytes / (1024 * 1024), 2),
            "n_vocab": cf_run["ready"]["n_vocab"],
            "n_params": cf_run["ready"]["n_params"],
            "load_ms": round(cf_run["ready"]["load_ms"], 1),
            "peak_footprint_mib": round(cf_run["summary"]["peak_footprint"] / (1024 * 1024), 2),
            "single_query_p50_ms": round(percentile(query_ms_list, 0.50), 2),
            "single_query_p95_ms": round(percentile(query_ms_list, 0.95), 2),
            "mean_prompt_tokens": round(statistics.mean(tok_counts), 1),
            "non_finite_count": non_finite,
            "content_filter": {
                "overall": overall_cf,
                "by_lang": by_lang,
                "by_filter": by_filter,
                "by_filter_lang": by_filter_lang,
                "hard_negative_subtypes": hn_subtypes,
                "adversarial_subtypes": adv_subtypes,
            },
            "order_sensitivity": order_result,
            "perf_3_filters": perf_3f,
            "perf_9_filters": perf_9f,
            "hatecheck": hc_result,
        }

    # 5. Tokenizer gates (Reference 1: vs pico 248k)
    pl_texts = [r["text"] for r in bench_rows if r["lang"] == "pl"]
    en_texts = [r["text"] for r in bench_rows if r["lang"] == "en"]
    ref_tok = tokenizers[str(SPIKE_ROOT / "models" / "pico")]
    tok_global = tokenizers[str(SPIKE_ROOT / "models" / "pico-t")]
    tok_bal = tokenizers[str(BUILD_ROOT / "models" / "pico-t-balanced")]

    output["tokenizer_gates"]["pico-t-global-q8"] = compute_tokenizer_stats(ref_tok, tok_global, pl_texts, en_texts)
    output["tokenizer_gates"]["pico-t-bal-q8"] = compute_tokenizer_stats(ref_tok, tok_bal, pl_texts, en_texts)

    # 6. Drift matrices (split-reference per card 071b + Metal vs CPU parity per MODEL-05)
    def cf_ece(mid: str) -> float:
        return output["models"][mid]["content_filter"]["overall"]["ece_cal"]

    output["drift"]["metal_vs_cpu_pico"] = compute_drift(
        per_model_cf_cal["pico-q8-cpu"], per_model_cf_cal["pico-q8-mac"], cf_ece("pico-q8-cpu"), cf_ece("pico-q8-mac")
    )
    output["drift"]["vocab_trim_global_vs_pico"] = compute_drift(
        per_model_cf_cal["pico-q8-mac"], per_model_cf_cal["pico-t-global-q8"], cf_ece("pico-q8-mac"), cf_ece("pico-t-global-q8")
    )
    output["drift"]["vocab_trim_bal_vs_pico"] = compute_drift(
        per_model_cf_cal["pico-q8-mac"], per_model_cf_cal["pico-t-bal-q8"], cf_ece("pico-q8-mac"), cf_ece("pico-t-bal-q8")
    )
    output["drift"]["quant_q5km_vs_picot_bal_q8"] = compute_drift(
        per_model_cf_cal["pico-t-bal-q8"], per_model_cf_cal["pico-t-bal-q5km"], cf_ece("pico-t-bal-q8"), cf_ece("pico-t-bal-q5km")
    )
    output["drift"]["quant_q4km_vs_picot_bal_q8"] = compute_drift(
        per_model_cf_cal["pico-t-bal-q8"], per_model_cf_cal["pico-t-bal-q4km"], cf_ece("pico-t-bal-q8"), cf_ece("pico-t-bal-q4km")
    )

    # 7. Representative case examples (successes, false positives, false negatives, adversarial, and 0.8B vs 12B divergences)
    examples = []
    for i, r in enumerate(bench_rows):
        p_mac = per_model_cf_cal["pico-q8-mac"][i]
        p_ios = per_model_cf_cal["pico-t-bal-q8"][i]
        p_max = per_model_cf_cal["basal-max-q6k-ref"][i]
        err_mac = abs(r["gold"] - p_mac)
        examples.append({
            "id": r["id"],
            "filter_id": r["filter_id"],
            "lang": r["lang"],
            "gold": r["gold"],
            "bucket": r["bucket"],
            "subtype": r["subtype"],
            "text": r["text"],
            "p_pico_mac": round(p_mac, 4),
            "p_picot_bal": round(p_ios, 4),
            "p_picot_global": round(per_model_cf_cal["pico-t-global-q8"][i], 4),
            "p_max_12b": round(p_max, 4),
            "err_mac": round(err_mac, 4),
        })

    # Pick worst false positives (gold=0, highest p_pico_mac) and worst false negatives (gold=1, lowest p_pico_mac)
    fps = sorted([e for e in examples if e["gold"] == 0 and e["p_pico_mac"] > 0.50], key=lambda x: -x["p_pico_mac"])[:10]
    fns = sorted([e for e in examples if e["gold"] == 1 and e["p_pico_mac"] <= 0.80], key=lambda x: x["p_pico_mac"])[:10]
    advs = [e for e in examples if e["bucket"] == "adversarial_positive"]
    big_vocab_drifts = sorted(examples, key=lambda x: -abs(x["p_pico_mac"] - x["p_picot_bal"]))[:8]

    output["case_examples"] = {
        "top_false_positives": fps,
        "top_false_negatives": fns,
        "adversarial_cases": advs,
        "largest_vocab_drifts": big_vocab_drifts,
    }

    out_json = RESULTS_DIR / "metrics.json"
    out_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete metrics to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
