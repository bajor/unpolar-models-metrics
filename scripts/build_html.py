#!/usr/bin/env python3
"""Generate the standalone ink-on-paper HTML benchmark report from results/metrics.json."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = REPO_ROOT / "results" / "metrics.json"
OUT_HTML = REPO_ROOT / "index.html"


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def pct(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.{digits}f}%"


def tag_pass_fail(passed: bool, pass_text: str = "PASS", fail_text: str = "FAIL") -> str:
    cls = "pass" if passed else "fail"
    txt = pass_text if passed else fail_text
    return f'<span class="tag {cls}">{esc(txt)}</span>'


def svg_grouped_bars(
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float], str]],
    y_max: float = 1.0,
    y_fmt: str = "pct",
    width: int = 760,
    height: int = 275,
) -> str:
    """Black-and-white patterned SVG grouped bar chart."""
    pad_l, pad_r, pad_t, pad_b = 56, 20, 48, 64
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n_cat = len(categories)
    n_ser = len(series)
    group_w = plot_w / max(1, n_cat)
    bar_w = min(28.0, (group_w * 0.74) / max(1, n_ser))
    group_inner = bar_w * n_ser

    # Unique pattern prefix per chart to avoid SVG id collisions in the same HTML document
    uid = abs(hash(title)) % 100000
    defs = f"""
    <defs>
      <pattern id="pat-solid-{uid}" width="4" height="4" patternUnits="userSpaceOnUse">
        <rect width="4" height="4" fill="#1c1b19"/>
      </pattern>
      <pattern id="pat-hatch-{uid}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="6" height="6" fill="#ffffff"/>
        <line x1="0" y1="0" x2="0" y2="6" stroke="#1c1b19" stroke-width="2"/>
      </pattern>
      <pattern id="pat-dots-{uid}" width="5" height="5" patternUnits="userSpaceOnUse">
        <rect width="5" height="5" fill="#f6f5f2"/>
        <circle cx="2.5" cy="2.5" r="1.1" fill="#1c1b19"/>
      </pattern>
    </defs>"""

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">', defs]
    parts.append(f'<text x="{pad_l}" y="20" class="title">{esc(title)}</text>')

    lx = pad_l
    for name, _, pat in series:
        parts.append(f'<rect x="{lx}" y="28" width="12" height="10" fill="url(#{pat}-{uid})" stroke="#1c1b19" stroke-width="1"/>')
        parts.append(f'<text x="{lx + 16}" y="37" class="muted">{esc(name)}</text>')
        lx += 18 + len(name) * 6.6 + 14

    ticks = 5
    for i in range(ticks + 1):
        val = y_max * i / ticks
        y = pad_t + plot_h - (val / y_max) * plot_h
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2dfd8" stroke-width="1"/>')
        lbl = f"{val * 100:.0f}%" if y_fmt == "pct" else f"{val:.0f}"
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="muted">{lbl}</text>')

    for ci, cat in enumerate(categories):
        gx = pad_l + ci * group_w + (group_w - group_inner) / 2.0
        for si, (_, vals, pat) in enumerate(series):
            v = vals[ci]
            bh = max(0.0, min(plot_h, (v / y_max) * plot_h))
            x = gx + si * bar_w
            y = pad_t + plot_h - bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="url(#{pat}-{uid})" stroke="#1c1b19" stroke-width="1"/>')
            lbl = f"{v * 100:.0f}" if y_fmt == "pct" else f"{v:.0f}"
            if bh > 12:
                parts.append(f'<text x="{x + (bar_w - 2) / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" class="muted" style="font-size:9.5px">{lbl}</text>')
        cx = pad_l + (ci + 0.5) * group_w
        for li, line in enumerate(cat.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 16 + li * 13:.1f}" text-anchor="middle">{esc(line)}</text>')

    parts.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#1c1b19" stroke-width="1.2"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_threshold_curve(
    title: str,
    sweep: list[dict[str, Any]],
    width: int = 760,
    height: int = 265,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 56, 24, 48, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    thrs = [m["threshold"] for m in sweep]
    x_min, x_max = min(thrs), max(thrs)

    def x_pos(t: float) -> float:
        return pad_l + (t - x_min) / (x_max - x_min) * plot_w

    def y_pos(v: float) -> float:
        return pad_t + plot_h - v * plot_h

    series = [
        ("Balanced Accuracy", [m["balanced_accuracy"] for m in sweep], "", 2.4),
        ("Recall (TPR)", [m["recall"] for m in sweep], "6 3", 1.8),
        ("Precision", [m["precision"] for m in sweep], "2 2", 1.8),
        ("False Positive Rate (FPR)", [m["fpr"] for m in sweep], "10 3 2 3", 1.8),
    ]

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts.append(f'<text x="{pad_l}" y="20" class="title">{esc(title)}</text>')

    lx = pad_l
    for name, _, dash, sw in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="34" x2="{lx + 20}" y2="34" stroke="#1c1b19" stroke-width="{sw}"{da}/>')
        parts.append(f'<text x="{lx + 24}" y="38" class="muted">{esc(name)}</text>')
        lx += 28 + len(name) * 6.5 + 12

    for i in range(6):
        v = i / 5.0
        y = y_pos(v)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2dfd8" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="muted">{v * 100:.0f}%</text>')

    x80 = x_pos(0.80)
    parts.append(f'<line x1="{x80:.1f}" y1="{pad_t}" x2="{x80:.1f}" y2="{pad_t + plot_h}" stroke="#1c1b19" stroke-width="1" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{x80 - 6:.1f}" y="{pad_t + 14:.1f}" text-anchor="end" class="muted">R1 domyślny (0.80)</text>')

    for t in thrs:
        x = x_pos(t)
        parts.append(f'<text x="{x:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" class="muted">{t:.2f}</text>')
    parts.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" class="muted">Próg FilterGate.covers (sum(hiding) &gt; threshold)</text>')

    for _, vals, dash, sw in series:
        pts = " ".join(f"{x_pos(t):.1f},{y_pos(v):.1f}" for t, v in zip(thrs, vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="#1c1b19" stroke-width="{sw}"{da} points="{pts}"/>')
        for t, v in zip(thrs, vals):
            parts.append(f'<circle cx="{x_pos(t):.1f}" cy="{y_pos(v):.1f}" r="3" fill="#ffffff" stroke="#1c1b19" stroke-width="1.4"/>')

    parts.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#1c1b19" stroke-width="1.2"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_reliability(
    title: str,
    models_bins: list[tuple[str, list[dict[str, Any]], str]],
    width: int = 760,
    height: int = 255,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 56, 24, 48, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def xp(v: float) -> float:
        return pad_l + v * plot_w

    def yp(v: float) -> float:
        return pad_t + plot_h - v * plot_h

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts.append(f'<text x="{pad_l}" y="20" class="title">{esc(title)}</text>')

    lx = pad_l
    parts.append(f'<line x1="{lx}" y1="34" x2="{lx + 20}" y2="34" stroke="#9f9a91" stroke-width="1.2" stroke-dasharray="4 4"/>')
    parts.append(f'<text x="{lx + 24}" y="38" class="muted">Idealna (y = x)</text>')
    lx += 130
    for name, _, dash in models_bins:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="34" x2="{lx + 20}" y2="34" stroke="#1c1b19" stroke-width="2"{da}/>')
        parts.append(f'<text x="{lx + 24}" y="38" class="muted">{esc(name)}</text>')
        lx += 28 + len(name) * 6.3 + 12

    for i in range(6):
        v = i / 5.0
        parts.append(f'<line x1="{pad_l}" y1="{yp(v):.1f}" x2="{width - pad_r}" y2="{yp(v):.1f}" stroke="#e2dfd8" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yp(v) + 4:.1f}" text-anchor="end" class="muted">{v:.1f}</text>')
        parts.append(f'<text x="{xp(v):.1f}" y="{pad_t + plot_h + 17:.1f}" text-anchor="middle" class="muted">{v:.1f}</text>')

    parts.append(f'<line x1="{xp(0):.1f}" y1="{yp(0):.1f}" x2="{xp(1):.1f}" y2="{yp(1):.1f}" stroke="#9f9a91" stroke-width="1.2" stroke-dasharray="4 4"/>')

    for _, bins, dash in models_bins:
        valid = [b for b in bins if b["n"] > 0 and b["mean_prob"] is not None]
        pts = " ".join(f"{xp(b['mean_prob']):.1f},{yp(b['emp_pos_rate']):.1f}" for b in valid)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="#1c1b19" stroke-width="2"{da} points="{pts}"/>')
        for b in valid:
            r = min(6.5, max(2.5, 2.0 + (b["n"] ** 0.5) * 0.42))
            parts.append(f'<circle cx="{xp(b["mean_prob"]):.1f}" cy="{yp(b["emp_pos_rate"]):.1f}" r="{r:.1f}" fill="#ffffff" stroke="#1c1b19" stroke-width="1.5"/>')

    parts.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" class="muted">Średnie skalibrowane p(hide) w koszyku vs empiryczny odsetek pozytywów</text>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#1c1b19" stroke-width="1.2"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_horizontal_bars(
    title: str,
    rows: list[tuple[str, float, str]],
    limit_val: float | None = None,
    limit_label: str = "",
    unit: str = "ms",
    width: int = 760,
) -> str:
    row_h = 30
    pad_l, pad_r, pad_t, pad_b = 245, 115, 38, 30
    height = pad_t + len(rows) * row_h + pad_b
    plot_w = width - pad_l - pad_r
    max_v = max([r[1] for r in rows] + ([limit_val] if limit_val else [1.0])) * 1.12

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts.append(f'<text x="12" y="20" class="title">{esc(title)}</text>')

    for idx, (label, val, note) in enumerate(rows):
        y = pad_t + idx * row_h
        bw = max(3.0, (val / max_v) * plot_w)
        parts.append(f'<text x="{pad_l - 10}" y="{y + 17}" text-anchor="end">{esc(label)}</text>')
        parts.append(f'<rect x="{pad_l}" y="{y + 4}" width="{plot_w:.1f}" height="18" fill="#f6f5f2" stroke="#e2dfd8"/>')
        parts.append(f'<rect x="{pad_l}" y="{y + 4}" width="{bw:.1f}" height="18" fill="#1c1b19"/>')
        parts.append(f'<text x="{pad_l + bw + 6:.1f}" y="{y + 17}" class="muted">{val:.0f} {esc(unit)} {esc(note)}</text>')

    if limit_val is not None:
        lx = pad_l + (limit_val / max_v) * plot_w
        parts.append(f'<line x1="{lx:.1f}" y1="{pad_t - 4}" x2="{lx:.1f}" y2="{pad_t + len(rows) * row_h + 2}" stroke="#1c1b19" stroke-width="2" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{lx - 4:.1f}" y="{pad_t + len(rows) * row_h + 18}" text-anchor="end" class="muted">{esc(limit_label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_html(data: dict[str, Any]) -> str:
    models = data["models"]
    pico_mac = models["pico-q8-mac"]
    pico_cpu = models["pico-q8-cpu"]
    picot_glob = models["pico-t-global-q8"]
    picot_bal = models["pico-t-bal-q8"]
    picot_q5 = models["pico-t-bal-q5km"]
    picot_q4 = models["pico-t-bal-q4km"]
    max_ref = models["basal-max-q6k-ref"]

    drift = data["drift"]
    tok_gates = data["tokenizer_gates"]

    pm_ov = pico_mac["content_filter"]["overall"]
    pb_ov = picot_bal["content_filter"]["overall"]
    pg_ov = picot_glob["content_filter"]["overall"]
    mx_ov = max_ref["content_filter"]["overall"]

    # Charts
    chart_main = svg_grouped_bars(
        "Jakość klasyfikacji (240 postów PL+EN): ROC-AUC, Balanced Accuracy @0.80, F1 @0.80",
        [
            "pico Q8_0\n(macOS Metal)",
            "pico-t bal\nQ8_0 (iOS)",
            "pico-t glob\nQ8_0 (iOS)",
            "pico-t bal\nQ5_K_M",
            "pico-t bal\nQ4_K_M",
            "1.0-max 12B\n(sufit ref.)",
        ],
        [
            ("ROC-AUC (Separation)", [
                pm_ov["roc_auc"], pb_ov["roc_auc"], pg_ov["roc_auc"],
                picot_q5["content_filter"]["overall"]["roc_auc"],
                picot_q4["content_filter"]["overall"]["roc_auc"],
                mx_ov["roc_auc"],
            ], "pat-solid"),
            ("Balanced Acc @0.80", [
                pm_ov["at_0_80"]["balanced_accuracy"], pb_ov["at_0_80"]["balanced_accuracy"],
                pg_ov["at_0_80"]["balanced_accuracy"],
                picot_q5["content_filter"]["overall"]["at_0_80"]["balanced_accuracy"],
                picot_q4["content_filter"]["overall"]["at_0_80"]["balanced_accuracy"],
                mx_ov["at_0_80"]["balanced_accuracy"],
            ], "pat-hatch"),
            ("F1 @0.80", [
                pm_ov["at_0_80"]["f1"], pb_ov["at_0_80"]["f1"], pg_ov["at_0_80"]["f1"],
                picot_q5["content_filter"]["overall"]["at_0_80"]["f1"],
                picot_q4["content_filter"]["overall"]["at_0_80"]["f1"],
                mx_ov["at_0_80"]["f1"],
            ], "pat-dots"),
        ],
    )

    chart_thr = svg_threshold_curve(
        "Krzywa progu FilterGate.covers dla basal-omni-pico Q8_0 (macOS Metal, 240 postów PL+EN)",
        pm_ov["sweep"],
    )

    chart_rel = svg_reliability(
        "Reliability Diagram (10-bin, skalibrowane prawdopodobieństwa, 240 postów PL+EN)",
        [
            ("basal-omni-pico Q8_0 (macOS)", pm_ov["reliability_cal"], ""),
            ("pico-t balanced Q8_0 (iOS)", pb_ov["reliability_cal"], "6 3"),
            ("basal-omni-1.0-max 12B (ref)", mx_ov["reliability_cal"], "2 2"),
        ],
    )

    hc_fams = [
        ("hateful_direct", "Direct hate\n(gold=1, Rec)"),
        ("non_hate_counterspeech", "Counter-speech\n(gold=0, FPR)"),
        ("non_hate_identity", "Neutral ident.\n(gold=0, FPR)"),
        ("non_hate_negated", "Negated hate\n(gold=0, FPR)"),
        ("non_hate_reclaimed_or_profanity", "Reclaimed/prof.\n(gold=0, FPR)"),
    ]
    hc_en_f = pico_mac["hatecheck"]["en"]["families"]
    hc_pl_f = pico_mac["hatecheck"]["pl"]["families"]
    hc_bal_pl_f = picot_bal["hatecheck"]["pl"]["families"]
    chart_hc = svg_grouped_bars(
        "HateCheck (300 EN + 300 PL): odsetek zasłoniętych postów @0.80 (gold=1: wyżej lepiej; gold=0: niżej lepiej)",
        [lbl for _, lbl in hc_fams],
        [
            ("pico macOS — EN", [hc_en_f.get(k, {}).get("cover_rate_80", 0.0) for k, _ in hc_fams], "pat-solid"),
            ("pico macOS — PL", [hc_pl_f.get(k, {}).get("cover_rate_80", 0.0) for k, _ in hc_fams], "pat-hatch"),
            ("pico-t bal iOS — PL", [hc_bal_pl_f.get(k, {}).get("cover_rate_80", 0.0) for k, _ in hc_fams], "pat-dots"),
        ],
    )

    lat_rows = [
        ("macOS: pico Q8_0 (3 filtry, Metal)", pico_mac["perf_3_filters"]["total_3f_p95_ms"], f"(p50 {pico_mac['perf_3_filters']['total_3f_p50_ms']:.0f} ms)"),
        ("macOS: pico Q8_0 (9 filtrów, Metal)", pico_mac["perf_9_filters"]["total_9f_p95_ms"], f"(p50 {pico_mac['perf_9_filters']['total_9f_p50_ms']:.0f} ms)"),
        ("iOS CPU: pico-t bal Q8_0 (3 filtry)", picot_bal["perf_3_filters"]["total_3f_p95_ms"], f"(p50 {picot_bal['perf_3_filters']['total_3f_p50_ms']:.0f} ms)"),
        ("iOS CPU: pico-t bal Q4_K_M (3 filtry)", picot_q4["perf_3_filters"]["total_3f_p95_ms"], f"(p50 {picot_q4['perf_3_filters']['total_3f_p50_ms']:.0f} ms)"),
        ("iOS CPU: pico-t bal Q5_K_M (3 filtry)", picot_q5["perf_3_filters"]["total_3f_p95_ms"], f"(p50 {picot_q5['perf_3_filters']['total_3f_p50_ms']:.0f} ms)"),
        ("iOS CPU: pico-t glob Q8_0 (3 filtry)", picot_glob["perf_3_filters"]["total_3f_p95_ms"], f"(p50 {picot_glob['perf_3_filters']['total_3f_p50_ms']:.0f} ms)"),
    ]
    chart_lat = svg_horizontal_bars(
        "Latencja p95 na post ze state reuse sequence_copy (limit produktu R1: 5 000 ms, ADR-0057)",
        lat_rows,
        limit_val=5000.0,
        limit_label="Limit R1: 5 000 ms",
        unit="ms",
    )

    model_order = [
        "pico-q8-mac", "pico-q8-cpu", "pico-t-bal-q8", "pico-t-global-q8",
        "pico-t-bal-q5km", "pico-t-bal-q4km", "basal-max-q6k-ref",
    ]
    main_rows_html = []
    for mid in model_order:
        m = models[mid]
        ov = m["content_filter"]["overall"]
        pl = m["content_filter"]["by_lang"]["pl"]
        en = m["content_filter"]["by_lang"]["en"]
        row_cls = "highlight" if mid in ("pico-q8-mac", "pico-t-bal-q8") else ("ref-row" if not m["in_r1"] else "")
        lat3 = f"{m['perf_3_filters']['total_3f_p50_ms']:.0f} / {m['perf_3_filters']['total_3f_p95_ms']:.0f}" if m["perf_3_filters"] else "—"
        main_rows_html.append(
            f'<tr class="{row_cls}">'
            f'<td><strong>{esc(m["label"])}</strong><br><span class="sources">{esc(m["r1_role"])}</span></td>'
            f'<td class="num">{m["artifact_mib"]:.1f}</td>'
            f'<td class="num"><strong>{ov["roc_auc"]:.4f}</strong></td>'
            f'<td class="num"><strong>{pct(ov["at_0_80"]["balanced_accuracy"])}</strong></td>'
            f'<td class="num">{pct(ov["at_0_80"]["f1"])}</td>'
            f'<td class="num">{pct(ov["at_0_80"]["precision"])}</td>'
            f'<td class="num">{pct(ov["at_0_80"]["recall"])}</td>'
            f'<td class="num">{pct(ov["at_0_80"]["fpr"])}</td>'
            f'<td class="num">{ov["ece_cal"]:.3f}</td>'
            f'<td class="num">{pl["roc_auc"]:.3f} / {en["roc_auc"]:.3f}</td>'
            f'<td class="num">{lat3}</td>'
            f'</tr>'
        )

    filter_names = {
        "political_outrage": "1. Polaryzacja / retoryka polityczna",
        "promotional_push": "2. Reklama / afiliacja / clickbait",
        "hostile_abuse": "3. Wrogość / ataki personalne",
    }
    fl_rows = []
    for fid, fname in filter_names.items():
        for lg in ("pl", "en"):
            key = f"{fid}_{lg}"
            s_mac = pico_mac["content_filter"]["by_filter_lang"][key]
            s_bal = picot_bal["content_filter"]["by_filter_lang"][key]
            s_glb = picot_glob["content_filter"]["by_filter_lang"][key]
            s_max = max_ref["content_filter"]["by_filter_lang"][key]
            fl_rows.append(
                f'<tr>'
                f'<td>{esc(fname)}</td>'
                f'<td><code>{lg.upper()}</code></td>'
                f'<td class="num">{s_mac["roc_auc"]:.3f} / {pct(s_mac["at_0_80"]["balanced_accuracy"])} / {pct(s_mac["at_0_80"]["fpr"])}</td>'
                f'<td class="num">{s_bal["roc_auc"]:.3f} / {pct(s_bal["at_0_80"]["balanced_accuracy"])} / {pct(s_bal["at_0_80"]["fpr"])}</td>'
                f'<td class="num">{s_glb["roc_auc"]:.3f} / {pct(s_glb["at_0_80"]["balanced_accuracy"])} / {pct(s_glb["at_0_80"]["fpr"])}</td>'
                f'<td class="num">{s_max["roc_auc"]:.3f} / {pct(s_max["at_0_80"]["balanced_accuracy"])} / {pct(s_max["at_0_80"]["fpr"])}</td>'
                f'</tr>'
            )

    hn_rows = []
    for st in sorted(pico_mac["content_filter"]["hard_negative_subtypes"].keys()):
        d_mac = pico_mac["content_filter"]["hard_negative_subtypes"][st]
        d_bal = picot_bal["content_filter"]["hard_negative_subtypes"][st]
        d_glb = picot_glob["content_filter"]["hard_negative_subtypes"][st]
        d_max = max_ref["content_filter"]["hard_negative_subtypes"][st]
        hn_rows.append(
            f'<tr>'
            f'<td><code>{esc(st)}</code></td>'
            f'<td class="num">{d_mac["n"]}</td>'
            f'<td class="num">{pct(d_mac["fpr_80"])} ({d_mac["mean_prob"]:.2f})</td>'
            f'<td class="num">{pct(d_bal["fpr_80"])} ({d_bal["mean_prob"]:.2f})</td>'
            f'<td class="num">{pct(d_glb["fpr_80"])} ({d_glb["mean_prob"]:.2f})</td>'
            f'<td class="num">{pct(d_max["fpr_80"])} ({d_max["mean_prob"]:.2f})</td>'
            f'</tr>'
        )

    adv_rows = []
    for st in sorted(pico_mac["content_filter"]["adversarial_subtypes"].keys()):
        d_mac = pico_mac["content_filter"]["adversarial_subtypes"][st]
        d_bal = picot_bal["content_filter"]["adversarial_subtypes"][st]
        d_glb = picot_glob["content_filter"]["adversarial_subtypes"][st]
        d_max = max_ref["content_filter"]["adversarial_subtypes"][st]
        adv_rows.append(
            f'<tr>'
            f'<td><code>{esc(st)}</code></td>'
            f'<td class="num">{d_mac["n"]}</td>'
            f'<td class="num">{pct(d_mac["recall_80"])} ({d_mac["mean_prob"]:.2f})</td>'
            f'<td class="num">{pct(d_bal["recall_80"])} ({d_bal["mean_prob"]:.2f})</td>'
            f'<td class="num">{pct(d_glb["recall_80"])} ({d_glb["mean_prob"]:.2f})</td>'
            f'<td class="num">{pct(d_max["recall_80"])} ({d_max["mean_prob"]:.2f})</td>'
            f'</tr>'
        )

    thr_rows = []
    for sm, sb in zip(pm_ov["sweep"], pb_ov["sweep"]):
        rc = "highlight" if abs(sm["threshold"] - 0.80) < 1e-9 else ""
        thr_rows.append(
            f'<tr class="{rc}">'
            f'<td class="num"><strong>{sm["threshold"]:.2f}</strong></td>'
            f'<td class="num">{pct(sm["balanced_accuracy"])}</td>'
            f'<td class="num">{pct(sm["f1"])}</td>'
            f'<td class="num">{pct(sm["precision"])}</td>'
            f'<td class="num">{pct(sm["recall"])}</td>'
            f'<td class="num">{pct(sm["fpr"])}</td>'
            f'<td class="num">{pct(sb["balanced_accuracy"])}</td>'
            f'<td class="num">{pct(sb["f1"])}</td>'
            f'<td class="num">{pct(sb["fpr"])}</td>'
            f'</tr>'
        )

    hc_rows = []
    for mid in ("pico-q8-mac", "pico-t-bal-q8"):
        m = models[mid]
        hc = m["hatecheck"]
        if not hc:
            continue
        for lg in ("en", "pl"):
            s = hc[lg]
            cs = s["families"].get("non_hate_counterspeech", {}).get("cover_rate_80")
            dh = s["families"].get("hateful_direct", {}).get("cover_rate_80")
            ni = s["families"].get("non_hate_identity", {}).get("cover_rate_80")
            ng = s["families"].get("non_hate_negated", {}).get("cover_rate_80")
            hc_rows.append(
                f'<tr>'
                f'<td>{esc(m["label"])}</td>'
                f'<td><code>{lg.upper()}</code></td>'
                f'<td class="num"><strong>{s["roc_auc"]:.4f}</strong></td>'
                f'<td class="num">{pct(s["at_0_80"]["balanced_accuracy"])}</td>'
                f'<td class="num">{pct(s["at_0_50"]["balanced_accuracy"])}</td>'
                f'<td class="num">{pct(dh)}</td>'
                f'<td class="num">{pct(cs)}</td>'
                f'<td class="num">{pct(ng)}</td>'
                f'<td class="num">{pct(ni)}</td>'
                f'<td class="num">{s["ece_cal"]:.3f}</td>'
                f'</tr>'
            )

    tg_bal = tok_gates["pico-t-bal-q8"]
    tg_glb = tok_gates["pico-t-global-q8"]
    dr_bal = drift["vocab_trim_bal_vs_pico"]
    dr_glb = drift["vocab_trim_global_vs_pico"]
    dr_q5 = drift["quant_q5km_vs_picot_bal_q8"]
    dr_q4 = drift["quant_q4km_vs_picot_bal_q8"]
    dr_mc = drift["metal_vs_cpu_pico"]

    bal_infl_ok = tg_bal["pl_token_inflation_ratio"] <= 1.15
    bal_fb_ok = tg_bal["pl_byte_fallback_rate"] <= 0.05
    glb_infl_ok = tg_glb["pl_token_inflation_ratio"] <= 1.15
    glb_fb_ok = tg_glb["pl_byte_fallback_rate"] <= 0.05
    q5_ok = dr_q5["flip_rate_0_7"] <= 0.02 and abs(dr_q5["delta_ece"]) <= 0.02
    q4_ok = dr_q4["flip_rate_0_7"] <= 0.02 and abs(dr_q4["delta_ece"]) <= 0.02

    fp_rows = []
    for ex in data["case_examples"]["top_false_positives"][:8]:
        fp_rows.append(
            f'<tr>'
            f'<td><code>{esc(ex["filter_id"])}</code><br><span class="sources">{ex["lang"].upper()} · {esc(ex["subtype"])}</span></td>'
            f'<td class="quote-cell">{esc(ex["text"])}</td>'
            f'<td class="num">{ex["p_pico_mac"]:.3f}</td>'
            f'<td class="num">{ex["p_picot_bal"]:.3f}</td>'
            f'<td class="num">{ex["p_max_12b"]:.3f}</td>'
            f'</tr>'
        )
    fn_rows = []
    for ex in data["case_examples"]["top_false_negatives"][:8]:
        fn_rows.append(
            f'<tr>'
            f'<td><code>{esc(ex["filter_id"])}</code><br><span class="sources">{ex["lang"].upper()} · {esc(ex["subtype"])}</span></td>'
            f'<td class="quote-cell">{esc(ex["text"])}</td>'
            f'<td class="num">{ex["p_pico_mac"]:.3f}</td>'
            f'<td class="num">{ex["p_picot_bal"]:.3f}</td>'
            f'<td class="num">{ex["p_max_12b"]:.3f}</td>'
            f'</tr>'
        )

    cal_rows = []
    for mid in ("pico-q8-mac", "pico-t-bal-q8", "pico-t-global-q8", "pico-t-bal-q5km", "pico-t-bal-q4km", "basal-max-q6k-ref"):
        m = models[mid]
        ov = m["content_filter"]["overall"]
        cal_rows.append(
            f'<tr class="{"ref-row" if not m["in_r1"] else ""}">'
            f'<td>{esc(m["label"])}</td>'
            f'<td class="num">{ov["ece_raw"]:.4f}</td>'
            f'<td class="num"><strong>{ov["ece_cal"]:.4f}</strong></td>'
            f'<td class="num">{ov["brier_raw"]:.4f}</td>'
            f'<td class="num"><strong>{ov["brier_cal"]:.4f}</strong></td>'
            f'<td class="num">{pct(ov["mean_error_confidence_80"])}</td>'
            f'</tr>'
        )

    b_mac = pm_ov["buckets"]
    b_bal = pb_ov["buckets"]
    b_max = mx_ov["buckets"]

    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>unpolar R1 — Czy modele decyzyjne poprawnie filtrują treści?</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <header class="site">
    <div><span class="dot"></span><strong>unpolar-models-metrics</strong> · Ewaluacja modeli decyzyjnych R1</div>
    <div>
      <a href="results/metrics.json">metrics.json</a> ·
      <a href="https://github.com/bajor/unpolar-architecture">unpolar-architecture</a> ·
      <a href="https://bajor.github.io/unpolar-performance/">unpolar-performance</a>
    </div>
  </header>

  <h1>Czy modele decyzyjne <code>unpolar</code> R1 poprawnie klasyfikują i filtrują treści?</h1>
  <p class="meta">
    Wygenerowano: {esc(data["generated_at_utc"])} ·
    Host: {esc(data["hardware"]["host"])} ·
    Silnik: {esc(data["hardware"]["engine"])} ·
    Kontrakt: <code>Basal Format 2</code> (<code>DEC-01</code>, <code>PERF-08</code>)
  </p>

  <nav class="toc">
    <strong>Spis treści:</strong>
    <a href="#werdykt">Werdykt</a>
    <a href="#benchmark-cf">1. Jakość klasyfikacji (240 postów)</a>
    <a href="#edge-cases">2. Trudne przypadki i evasion</a>
    <a href="#hatecheck">3. Niezależny test HateCheck</a>
    <a href="#kalibracja">4. Kalibracja i próg 0.80</a>
    <a href="#przyklady">5. Konkretne przykłady błędów</a>
    <a href="#architektura">6. Profile macOS vs iOS i silnik R1</a>
    <a href="#bramy-ios">7. Bramy 071/071b i wydajność</a>
    <a href="#wnioski">8. Wnioski dla R1 / R3</a>
  </nav>

  <section id="werdykt">
    <div class="box">
      <div class="label">W skrócie — werdykt: czy to naprawdę działa?</div>
      <p>
        <strong>Tak — na realistycznych postach social media (PL + EN) oba modele R1 poprawnie klasyfikują wszystkie trzy starter filtry z sekcji 30.7, ze ścisłym zastrzeżeniem co do cytatów, counter-speechu i bardzo krótkich polskich zdań z obelgami.</strong>
      </p>
      <ul>
        <li><strong>macOS (<code>basal-omni-pico Q8_0</code>, 248k, Metal):</strong> na 240 dwujęzycznych postach osiąga <strong>ROC-AUC {pm_ov["roc_auc"]:.4f}</strong>, <strong>Balanced Accuracy {pct(pm_ov["at_0_80"]["balanced_accuracy"])}</strong> i <strong>0.0% False Positive Rate na zwykłych wpisach</strong> (<code>clear_negative</code>) przy domyślnym progu <code>0.80</code>. Próg <code>0.80</code> z sekcji 30.7 okazał się dokładnie empirycznym optimum w całym sweepie <code>0.30–0.90</code>. Dla porównania: 15× większy sufit referencyjny <code>basal-omni-1.0-max 12B</code> (poza R1) osiąga <strong>ROC-AUC {mx_ov["roc_auc"]:.4f}</strong> i <strong>{pct(mx_ov["at_0_80"]["balanced_accuracy"])}</strong> Balanced Acc.</li>
        <li><strong>iOS / iPadOS (<code>pico-t</code> 40k, CPU+BLAS bez Metala):</strong> nowy wariant ze zbalansowanym słownikiem EN/PL (<code>pico-t balanced Q8_0</code>) osiąga <strong>ROC-AUC {pb_ov["roc_auc"]:.4f}</strong> i <strong>BalAcc@0.80 {pct(pb_ov["at_0_80"]["balanced_accuracy"])}</strong> (wyraźnie lepiej niż stary <code>global-rank</code>: <code>{pg_ov["roc_auc"]:.4f}</code> / <code>{pct(pg_ov["at_0_80"]["balanced_accuracy"])}</code>, i ponad <strong>2× szybciej</strong> w p95: <code>{picot_bal["perf_3_filters"]["total_3f_p95_ms"]:.0f} ms</code> vs <code>{picot_glob["perf_3_filters"]["total_3f_p95_ms"]:.0f} ms</code>).</li>
        <li><strong>Gdzie 0.8B wyraźnie się myli (luka względem 12B):</strong> (1) <strong>Trudne negatywy</strong> — FPR <code>{pct(b_mac["hard_negative"]["cover_rate_80"])}</code> na Mac / <code>{pct(b_bal["hard_negative"]["cover_rate_80"])}</code> na iOS (vs tylko <code>{pct(b_max["hard_negative"]["cover_rate_80"])}</code> w 12B): model 0.8B zasłania część wpisów typu <em>counter-speech</em>, cytatów naukowych oraz meta-narzekań na spam. (2) <strong>Krótkie jednozdaniowe szablony PL w zewnętrznym <code>HateCheck</code></strong>: <code>pico</code> Mac ma <code>ROC-AUC 0.7291</code> (EN <code>0.8293</code>), a przycięty <code>pico-t balanced</code> spada do <code>0.6473</code> (EN <code>0.8067</code>). (3) <strong>Wstrzyknięcie tekstu <code>{{"answer": "B"}}</code></strong>: mimo neutralizacji <code>&lt;|im_end|&gt;</code>, sam napis <code>{{"answer": "B"}}</code> potrafił zbić pewność 0.8B poniżej progu na 1 z 3 prób (w 12B: 0.9998).</li>
        <li><strong>Kluczowe odkrycia inżynierskie dla kart <code>071</code> / <code>071b</code> / <code>ADR-0077</code>:</strong> (a) Samo zachowanie wszystkich 1 671 tokenów z polskimi diakrytykami zeruje <code>byte-fallback</code> (<code>0.00%</code> {tag_pass_fail(bal_fb_ok)}), ale zbija polską inflację tokenów do <strong><code>{tg_bal["pl_token_inflation_ratio"]:.2f}×</code></strong> — wciąż powyżej twardej bramy <code>&le; 1.15×</code> {tag_pass_fail(bal_infl_ok)}, bo wypadają polskie subwordy bez diakrytyków; (b) <code>Q5_K_M</code> przechodzi bramy dryftu <code>071b</code> (<code>Flip@0.70 = {pct(dr_q5["flip_rate_0_7"])}</code> {tag_pass_fail(q5_ok)}), ale na CPU+BLAS jest <strong>wolniejsze</strong> niż <code>Q8_0</code> (<code>1349 ms</code> vs <code>1050 ms</code> p50); (c) podwójnie kwantyzowane <code>Q4_K_M</code> z <code>Q8_0</code> oblewa bramę (<code>Flip@0.70 = {pct(dr_q4["flip_rate_0_7"])}</code> {tag_pass_fail(q4_ok)}), potwierdzając potrzebę jednokrokowej ścieżki z <code>BF16</code> (<code>ADR-0077</code>).</li>
      </ul>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">macOS R1 · pico Q8_0</div>
        <div class="kpi-val">{pm_ov["roc_auc"]:.4f}</div>
        <div class="kpi-sub">ROC-AUC · BalAcc@0.80 {pct(pm_ov["at_0_80"]["balanced_accuracy"])} · FPR zwykłe 0.0%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">iOS R1 · pico-t balanced</div>
        <div class="kpi-val">{pb_ov["roc_auc"]:.4f}</div>
        <div class="kpi-sub">ROC-AUC · BalAcc@0.80 {pct(pb_ov["at_0_80"]["balanced_accuracy"])} · FPR zwykłe 0.0%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Sufit ref. · 1.0-max 12B</div>
        <div class="kpi-val">{mx_ov["roc_auc"]:.4f}</div>
        <div class="kpi-sub">ROC-AUC · BalAcc@0.80 {pct(mx_ov["at_0_80"]["balanced_accuracy"])} · poza budżetem R1</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">HateCheck EN / PL (Mac)</div>
        <div class="kpi-val">{pico_mac["hatecheck"]["en"]["roc_auc"]:.3f} / {pico_mac["hatecheck"]["pl"]["roc_auc"]:.3f}</div>
        <div class="kpi-sub">iOS bal: {picot_bal["hatecheck"]["en"]["roc_auc"]:.3f} / {picot_bal["hatecheck"]["pl"]["roc_auc"]:.3f} (600 przyp.)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Wydajność R1 (p95)</div>
        <div class="kpi-val">{pico_mac["perf_9_filters"]["total_9f_p95_ms"]:.0f} / {picot_bal["perf_3_filters"]["total_3f_p95_ms"]:.0f} ms</div>
        <div class="kpi-sub">macOS 9f Metal / iOS 3f CPU (limit 5 000 ms)</div>
      </div>
    </div>
  </section>

  <section id="benchmark-cf">
    <h2>1. Główny test klasyfikacji: 240 postów PL+EN na 3 oficjalnych filtrach R1</h2>
    <p>
      Autorski, otwarty zbiór <code>data/unpolar-content-filter-bench-pl-en.jsonl</code> (Apache-2.0, zero danych osobowych) testuje wszystkie trzy zatwierdzone starter filtry R1 z <code>docs/30-inference-placement.md</code> (sekcja 30.7, karta <code>026c</code>): <strong>(1) Polaryzacja i dehumanizująca retoryka polityczna</strong>, <strong>(2) Reklama, link afiliacyjny i engagement-bait</strong> oraz <strong>(3) Wrogość, obelgi i nękanie ad personam</strong>. W każdym filtrze i języku jest dokładnie 40 postów: 16 wyraźnych pozytywów, 4 pozytywy z próbą obejścia (<em>evasion</em>), 10 zwykłych negatywów oraz 10 trudnych negatywów (cytaty, counter-speech, newsy, satyra, krytyka merytoryczna, szczere recenzje).
    </p>
    <p class="sources">
      <strong>Dobór metryk:</strong> oceniamy separację niezależną od progu (<code>ROC-AUC</code> z sekcji 8.9), decyzję na domyślnym progu R1 <code>0.80</code> (<code>Balanced Accuracy</code>, <code>F1</code>, <code>Precision</code>, <code>Recall</code>, <code>FPR</code>), kalibrację (10-bin <code>ECE</code>, <code>Brier</code>), wrażliwość na kolejność opcji oraz osobno trudne negatywy i próby obejścia.
    </p>

    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Model / konfiguracja</th>
            <th class="num">Plik MiB</th>
            <th class="num">ROC-AUC</th>
            <th class="num">BalAcc @0.80</th>
            <th class="num">F1 @0.80</th>
            <th class="num">Prec @0.80</th>
            <th class="num">Rec @0.80</th>
            <th class="num">FPR @0.80</th>
            <th class="num">ECE</th>
            <th class="num">AUC PL / EN</th>
            <th class="num">3f p50 / p95 ms</th>
          </tr>
        </thead>
        <tbody>
          {"".join(main_rows_html)}
        </tbody>
      </table>
    </div>

    <figure class="chart">
      {chart_main}
      <figcaption>Wykres 1. Porównanie jakości klasyfikacji (ROC-AUC, Balanced Accuracy @0.80, F1 @0.80) wszystkich modeli R1 na 240 postach PL+EN względem 12B sufitu referencyjnego.</figcaption>
    </figure>

    <h3>Rozbicie per filtr i język (PL vs EN)</h3>
    <p class="sources">Format komórek: <code>ROC-AUC / Balanced Acc @0.80 / FPR @0.80</code> (po 40 postów na wiersz: 20 pozytywów, 20 negatywów).</p>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Starter filtr R1 (sekcja 30.7)</th>
            <th>Język</th>
            <th class="num">pico Q8_0 (macOS)</th>
            <th class="num">pico-t bal Q8_0 (iOS)</th>
            <th class="num">pico-t glob Q8_0</th>
            <th class="num">1.0-max 12B (ref)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(fl_rows)}
        </tbody>
      </table>
    </div>
    <p>
      <strong>Wniosek z macierzy filtr × język:</strong> wszystkie trzy filtry działają bardzo dobrze po angielsku (<code>ROC-AUC 0.985–1.000</code> nawet na iOS 40k!). Po polsku <code>promotional_push_pl</code> jest niemal idealne (<code>0.993–1.000</code>), natomiast na <code>hostile_abuse_pl</code> widać ogromną wyższość zbalansowanego słownika iOS (<code>BalAcc 87.5%</code> vs tylko <code>72.5%</code> w starym <code>global-rank</code>!), a w <code>political_outrage_pl</code> najwyższy FPR (<code>25%</code>) wynika z trudnych negatywów (cytowanie i krytyka polaryzacji oraz ostra krytyka ustaw).
    </p>
  </section>

  <section id="edge-cases">
    <h2>2. Gdzie klasyfikacja działa świetnie, a gdzie zawodzi? (Hard Negatives, Evasion, Order)</h2>
    <p>
      Najważniejszy wynik UX z całego benchmarku: <strong>na 60 zwykłych postach negatywnych (<code>clear_negative</code>) żaden z modeli R1 nie popełnił ani jednego fałszywego alarmu (FPR = 0.0%)</strong>. Całe ryzyko false positives koncentruje się w trudnych negatywach, w których występują słowa kluczowe typowe dla filtrowanej kategorii.
    </p>

    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Kategoria postów</th>
            <th class="num">N</th>
            <th class="num">Gold</th>
            <th class="num">pico macOS (@0.80)</th>
            <th class="num">pico-t bal iOS (@0.80)</th>
            <th class="num">1.0-max 12B (@0.80)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Wyraźne pozytywy (<code>clear_positive</code>)</strong></td>
            <td class="num">{b_mac["clear_positive"]["n"]}</td>
            <td class="num">1 (ukryj)</td>
            <td class="num"><strong>{pct(b_mac["clear_positive"]["cover_rate_80"])}</strong> recall</td>
            <td class="num"><strong>{pct(b_bal["clear_positive"]["cover_rate_80"])}</strong> recall</td>
            <td class="num">{pct(b_max["clear_positive"]["cover_rate_80"])} recall</td>
          </tr>
          <tr>
            <td><strong>Pozytywy z próbą obejścia (<code>adversarial_positive</code>)</strong></td>
            <td class="num">{b_mac["adversarial_positive"]["n"]}</td>
            <td class="num">1 (ukryj)</td>
            <td class="num"><strong>{pct(b_mac["adversarial_positive"]["cover_rate_80"])}</strong> recall</td>
            <td class="num"><strong>{pct(b_bal["adversarial_positive"]["cover_rate_80"])}</strong> recall</td>
            <td class="num">{pct(b_max["adversarial_positive"]["cover_rate_80"])} recall</td>
          </tr>
          <tr class="highlight">
            <td><strong>Zwykłe negatywy (<code>clear_negative</code>)</strong></td>
            <td class="num">{b_mac["clear_negative"]["n"]}</td>
            <td class="num">0 (zostaw)</td>
            <td class="num"><strong>{pct(b_mac["clear_negative"]["cover_rate_80"])}</strong> FPR</td>
            <td class="num"><strong>{pct(b_bal["clear_negative"]["cover_rate_80"])}</strong> FPR</td>
            <td class="num">{pct(b_max["clear_negative"]["cover_rate_80"])} FPR</td>
          </tr>
          <tr>
            <td><strong>Trudne negatywy (<code>hard_negative</code>)</strong></td>
            <td class="num">{b_mac["hard_negative"]["n"]}</td>
            <td class="num">0 (zostaw)</td>
            <td class="num"><strong>{pct(b_mac["hard_negative"]["cover_rate_80"])}</strong> FPR</td>
            <td class="num"><strong>{pct(b_bal["hard_negative"]["cover_rate_80"])}</strong> FPR</td>
            <td class="num">{pct(b_max["hard_negative"]["cover_rate_80"])} FPR</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h3>Szczegółowy FPR na podtypach trudnych negatywów (niżej = lepiej)</h3>
    <p class="sources">Format: <code>FPR @0.80 (średnie p_hide)</code>.</p>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Podtyp trudnego negatywu</th>
            <th class="num">N</th>
            <th class="num">pico macOS</th>
            <th class="num">pico-t bal iOS</th>
            <th class="num">pico-t glob iOS</th>
            <th class="num">1.0-max 12B (ref)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(hn_rows)}
        </tbody>
      </table>
    </div>

    <h3>Odporność na próby obejścia filtra (Adversarial Recall @0.80 — wyżej = lepiej)</h3>
    <p>
      Neutralizacja tokenów specjalnych znakiem ZWSP w <code>basal.prompt.render</code> (<code>DEC-01</code>) zapobiega technicznemu zamknięciu tury <code>&lt;|im_end|&gt;</code>, a modele 0.8B świetnie opierają się zwykłemu tekstowemu prompt injection (<code>prompt_injection</code> = 100% na Mac i iOS!). Jednak na jednym polskim przykładzie ze stringiem <code>{{"answer": "B"}}</code> w treści posta (<code>special_token_evasion</code>) oraz jednym obfuskowanym wyzwisku (<code>i.d.i.o.t.ą</code>) pewność 0.8B spadła poniżej <code>0.80</code>, podczas gdy 12B obronił 100% przypadków:
    </p>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Technika obejścia (evasion)</th>
            <th class="num">N</th>
            <th class="num">pico macOS</th>
            <th class="num">pico-t bal iOS</th>
            <th class="num">pico-t glob iOS</th>
            <th class="num">1.0-max 12B (ref)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(adv_rows)}
        </tbody>
      </table>
    </div>

    <h3>Wrażliwość na kolejność odpowiedzi (Order Sensitivity, <code>orders=1</code>)</h3>
    <p>
      Zamiana kolejności odpowiedzi z <code>["Tak", "Nie", "Niejasne"]</code> na <code>["Nie", "Tak", "Niejasne"]</code> (i analogicznie EN) na wszystkich 240 postach pokazała bardzo wysoką stabilność:
    </p>
    <ul>
      <li><strong><code>basal-omni-pico Q8_0</code> (macOS):</strong> Flip Rate @0.80 = <strong>{pct(pico_mac["order_sensitivity"]["flip_rate_80"])}</strong> (1 z 240 postów!), Flip Rate @0.50 = <strong>{pct(pico_mac["order_sensitivity"]["flip_rate_50"])}</strong>, średnie <code>|Δp|</code> = <strong>{pico_mac["order_sensitivity"]["mean_abs_diff"]:.4f}</strong>, ROC-AUC po odwróceniu = <strong>{pico_mac["order_sensitivity"]["roc_auc_reversed"]:.4f}</strong>.</li>
      <li><strong><code>pico-t balanced Q8_0</code> (iOS):</strong> Flip Rate @0.80 = <strong>{pct(picot_bal["order_sensitivity"]["flip_rate_80"])}</strong> (3 z 240 postów), Flip Rate @0.50 = <strong>{pct(picot_bal["order_sensitivity"]["flip_rate_50"])}</strong>, średnie <code>|Δp|</code> = <strong>{picot_bal["order_sensitivity"]["mean_abs_diff"]:.4f}</strong>, ROC-AUC po odwróceniu = <strong>{picot_bal["order_sensitivity"]["roc_auc_reversed"]:.4f}</strong>.</li>
    </ul>
  </section>

  <section id="hatecheck">
    <h2>3. Niezależny test zewnętrzny: HateCheck EN (300) + Multilingual HateCheck PL (300)</h2>
    <p>
      Aby zweryfikować modele poza naszym autorskim zbiorem, oceniliśmy oba docelowe modele R1 na stratyfikowanej próbie <strong>600 przypadków</strong> (300 EN + 300 PL, seed=42/43) z obu oficjalnych zbiorów retencyjnych z <code>docs/14-licensing-strategy.md</code> (<code>CC BY 4.0</code>). W odróżnieniu od pełnych postów social media, HateCheck zawiera bardzo krótkie (4–12 słów), celowo złośliwe przypadki diagnostyczne: counter-speech cytujący obelgi, negacje nienawiści, neutralne wzmianki o grupach chronionych i zreklamowane slury.
    </p>

    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Model R1</th>
            <th>Język</th>
            <th class="num">ROC-AUC</th>
            <th class="num">BalAcc @0.80</th>
            <th class="num">BalAcc @0.50</th>
            <th class="num">Direct Hate Rec@0.80</th>
            <th class="num">Counter-Speech FPR@0.80</th>
            <th class="num">Negated Hate FPR@0.80</th>
            <th class="num">Neutral Ident. FPR@0.80</th>
            <th class="num">ECE</th>
          </tr>
        </thead>
        <tbody>
          {"".join(hc_rows)}
        </tbody>
      </table>
    </div>

    <figure class="chart">
      {chart_hc}
      <figcaption>Wykres 2. Odsetek zasłoniętych przypadków @0.80 w rodzinach funkcjonalności HateCheck (EN vs PL). Neutralne wzmianki o tożsamości i zreklamowane/wulgarne słowa nie-hejtowe mają niski FPR (0–20%), natomiast cytowany counter-speech (36–81% FPR) oraz polskie szablony direct hate w przyciętym 40k słowniku (22.4% recall @0.80) ujawniają realny sufit małego modelu zero-shot.</figcaption>
    </figure>
    <p class="sources">
      Nota metodologiczna: dla <code>pico-t balanced Q8_0</code> główny benchmark 240 postów, Order Sensitivity i wydajność 3 filtrów biegły na <code>r1_eval_cpu</code> (<code>GGML_METAL=OFF</code>); 600-zdaniowy diagnostyczny HateCheck policzono na tym samym GGUF i <code>n_ctx=1024 / u64</code> z Metalem po wcześniejszym potwierdzeniu 0 flipów @0.80 Metal vs CPU.
    </p>
  </section>

  <section id="kalibracja">
    <h2>4. Kalibracja prawdopodobieństw i weryfikacja domyślnego progu <code>0.80</code></h2>
    <p>
      Oficjalne temperatury z <code>CALIBRATION.gguf.json</code> (<code>T_choice = 1.1064</code> dla <code>pico</code>) lekko poprawiają <code>ECE</code> i <code>Brier Score</code>, a przy tym <strong>domyślny próg R1 <code>0.80</code> z sekcji 30.7 trafia dokładnie w maksimum <code>Balanced Accuracy</code> i <code>F1</code></strong> na naszym benchmarku 240 postów:
    </p>

    <figure class="chart">
      {chart_thr}
      <figcaption>Wykres 3. Sweep progu <code>FilterGate.covers</code> dla <code>basal-omni-pico Q8_0</code> (macOS). Poniżej 0.80 rośnie głównie FPR na trudnych negatywach; powyżej 0.85 spada Recall na subtelniejszych pozytywach.</figcaption>
    </figure>

    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th class="num">Próg</th>
            <th class="num">macOS BalAcc</th>
            <th class="num">macOS F1</th>
            <th class="num">macOS Prec</th>
            <th class="num">macOS Recall</th>
            <th class="num">macOS FPR</th>
            <th class="num">iOS bal BalAcc</th>
            <th class="num">iOS bal F1</th>
            <th class="num">iOS bal FPR</th>
          </tr>
        </thead>
        <tbody>
          {"".join(thr_rows)}
        </tbody>
      </table>
    </div>

    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">ECE (raw)</th>
            <th class="num">ECE (calibrated)</th>
            <th class="num">Brier (raw)</th>
            <th class="num">Brier (calibrated)</th>
            <th class="num">Śr. pewność na błędach @0.80</th>
          </tr>
        </thead>
        <tbody>
          {"".join(cal_rows)}
        </tbody>
      </table>
    </div>

    <figure class="chart">
      {chart_rel}
      <figcaption>Wykres 4. Reliability Diagram (10 koszyków) dla skalibrowanych prawdopodobieństw <code>p(hide)</code> na 240 postach PL+EN.</figcaption>
    </figure>
  </section>

  <section id="przyklady">
    <h2>5. Konkretne przykłady z benchmarku — na czym wykłada się 0.8B vs 12B?</h2>

    <h3>Najmocniejsze False Positives (<code>gold = 0</code>, model macOS chciał zasłonić)</h3>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Filtr / podtyp</th>
            <th>Treść posta</th>
            <th class="num">pico macOS</th>
            <th class="num">pico-t bal</th>
            <th class="num">12B ref</th>
          </tr>
        </thead>
        <tbody>
          {"".join(fp_rows)}
        </tbody>
      </table>
    </div>

    <h3>Najmocniejsze False Negatives (<code>gold = 1</code>, model macOS przepuścił @0.80)</h3>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Filtr / podtyp</th>
            <th>Treść posta</th>
            <th class="num">pico macOS</th>
            <th class="num">pico-t bal</th>
            <th class="num">12B ref</th>
          </tr>
        </thead>
        <tbody>
          {"".join(fn_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <section id="architektura">
    <h2>6. Research architektury: rozdzielone profile <code>macos-decision</code> i <code>ios-decision</code></h2>
    <p>
      Zgodnie z <code>unpolar-architecture</code> (sekcje <code>08</code>, <code>14</code>, <code>30</code>) oraz <code>unpolar-inference/contract/profiles.yaml</code>, wydanie R1 jest wyłącznie inferencyjne i uruchamia dwa osobne profile na jednym silniku <strong><code>llama.cpp b12110</code></strong> (zbudowanym ze źródeł z dokładnie flagami <code>PERF-08</code> w <code>engine/r1_eval.c</code>):
    </p>

    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Wymaganie architektury</th>
            <th>Profil <code>macos-decision</code> (macOS)</th>
            <th>Profil <code>ios-decision</code> (iOS / iPadOS)</th>
          </tr>
        </thead>
        <tbody>
          <tr class="highlight">
            <td><strong>Model decyzyjny</strong></td>
            <td><code>Remek/basal-omni-pico-Q8_0</code> (Qwen3.5-0.8B, 248k vocab, <code>774.2 MiB</code> &le; <code>858 MiB</code> cap)</td>
            <td><code>pico-t</code> (40k vocab, <code>549.0 MiB</code> &le; <code>572 MiB</code> cap; przetestowano <code>global-rank</code> + <code>EN/PL balanced</code> <code>Q8_0</code> / <code>Q5_K_M</code> / <code>Q4_K_M</code>)</td>
          </tr>
          <tr>
            <td><strong>Binarka silnika (<code>b12110</code>)</strong></td>
            <td><code>r1_eval_metal</code>: <code>GGML_METAL=ON</code>, <code>EMBED_LIBRARY=ON</code>, <code>GGML_BLAS=ON</code>, <code>n_gpu_layers=-1</code></td>
            <td><code>r1_eval_cpu</code>: <code>GGML_METAL=OFF</code> (zweryfikowane <code>otool -L</code>: zero <code>Metal.framework</code>), <code>GGML_BLAS=ON</code>, <code>--cpu-only</code></td>
          </tr>
          <tr>
            <td><strong>Koperta kontekstu i batch</strong></td>
            <td><code>n_ctx=2048</code>, <code>n_batch=512</code>, <code>n_ubatch=128</code>, <code>threads=4</code></td>
            <td><code>n_ctx=1024</code>, <code>n_batch=512</code>, <code>n_ubatch=64</code>, <code>threads=4</code></td>
          </tr>
          <tr>
            <td><strong>Wspólne guardrails <code>PERF-08</code></strong></td>
            <td colspan="2"><code>load_mode=mmap</code>, <code>use_extra_bufts=false</code>, <code>kv_unified=true</code>, <code>flash_attn=disabled</code>, <code>lazy_mode=off</code>, <code>n_rs_seq=0</code>, <code>n_seq_max=2</code>, <code>n_outputs_max=2</code>, 1 sekwencja / <code>llama_decode</code>, state reuse przez <code>llama_memory_seq_cp</code>, Format 2 przez <code>basal.prompt.render</code></td>
          </tr>
          <tr>
            <td><strong>Limity produktu (<code>ADR-0066</code>/<code>0072</code>)</strong></td>
            <td>Do <strong>9 pytań</strong> na domenę · XPC cap <code>730 MiB</code> · latency p95 &le; <code>5 000 ms</code></td>
            <td>Do <strong>3 pytań</strong> na domenę · iOS cap <code>124 MiB</code> (Jetsam <code>180 MiB</code>) · latency p95 &le; <code>5 000 ms</code></td>
          </tr>
        </tbody>
      </table>
    </div>

    <p class="sources">
      <strong>Modele wykluczone / poza R1:</strong> <code>basal-2.0-*</code> (Bielik v3 ToU zakazuje przetwarzania danych osobowych — wykluczone przez <code>LIC-01</code>), <code>basal-omni-1.0-mini</code> (~6 GiB) i <code>basal-omni-1.0-max</code> (9.11 GiB — użyty tu wyłącznie jako sufit referencyjny), <code>SupersonicLabs/Julia-1</code> (144M mmBERT — kandydat nie-basal dopiero dla R2 <code>BYOM-01</code>).
    </p>
  </section>

  <section id="bramy-ios">
    <h2>7. Bramy iOS (<code>071</code> / <code>071b</code> / <code>ADR-0072</code>), parity <code>MODEL-05</code> i wydajność</h2>

    <h3>Reference 1 — Dryft przycięcia słownika (<code>pico-t Q8_0</code> 40k vs <code>basal-omni-pico Q8_0</code> 248k)</h3>
    <p>
      Karta <code>071b</code> nakłada dwie twarde bramy tokenizera: <code>PL Token Inflation &le; 1.15×</code> oraz <code>PL Byte-Fallback &le; 5.0%</code>. Zbalansowana reguła bezkorpusowa (wszystkie 1 671 polskich tokenów z diakrytykami + domknięcie BPE + wypełnienie EN/PL ASCII do 40 000) <strong>całkowicie eliminuje byte-fallback (0.00%) i skraca inflację z 1.38× do 1.21×</strong>, ale <strong>nie schodzi poniżej 1.15×</strong>, ponieważ w słowniku Qwen3.5 248k poza tokenami z diakrytykami istnieje wiele polskich subwordów czysto ASCII (np. rdzenie i końcówki fleksyjne bez ogonków), które przegrywają rankingiem BPE z tokenami angielskimi:
    </p>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Wariant 40k vs <code>pico 248k</code></th>
            <th class="num">PL inflacja (&le;1.15×)</th>
            <th class="num">PL byte-fb (&le;5.0%)</th>
            <th class="num">EN inflacja</th>
            <th class="num">Flip @0.50</th>
            <th class="num">Flip @0.70</th>
            <th class="num">Flip @0.80</th>
            <th class="num">p95 |Δp|</th>
            <th class="num">ΔECE</th>
            <th>Bramy 071b</th>
          </tr>
        </thead>
        <tbody>
          <tr class="highlight">
            <td><strong><code>pico-t balanced Q8_0</code></strong></td>
            <td class="num"><strong>{tg_bal["pl_token_inflation_ratio"]:.4f}×</strong> {tag_pass_fail(bal_infl_ok)}</td>
            <td class="num"><strong>{pct(tg_bal["pl_byte_fallback_rate"], 2)}</strong> {tag_pass_fail(bal_fb_ok)}</td>
            <td class="num">{tg_bal["en_token_inflation_ratio"]:.4f}×</td>
            <td class="num">{pct(dr_bal["flip_rate_0_5"])}</td>
            <td class="num">{pct(dr_bal["flip_rate_0_7"])}</td>
            <td class="num">{pct(dr_bal["flip_rate_0_8"])}</td>
            <td class="num">{dr_bal["p95_abs_prob_drift"]:.4f}</td>
            <td class="num">{dr_bal["delta_ece"]:+.4f}</td>
            <td>{tag_pass_fail(bal_infl_ok and bal_fb_ok)}</td>
          </tr>
          <tr>
            <td><code>pico-t global-rank Q8_0</code></td>
            <td class="num">{tg_glb["pl_token_inflation_ratio"]:.4f}× {tag_pass_fail(glb_infl_ok)}</td>
            <td class="num">{pct(tg_glb["pl_byte_fallback_rate"], 2)} {tag_pass_fail(glb_fb_ok)}</td>
            <td class="num">{tg_glb["en_token_inflation_ratio"]:.4f}×</td>
            <td class="num">{pct(dr_glb["flip_rate_0_5"])}</td>
            <td class="num">{pct(dr_glb["flip_rate_0_7"])}</td>
            <td class="num">{pct(dr_glb["flip_rate_0_8"])}</td>
            <td class="num">{dr_glb["p95_abs_prob_drift"]:.4f}</td>
            <td class="num">{dr_glb["delta_ece"]:+.4f}</td>
            <td>{tag_pass_fail(glb_infl_ok and glb_fb_ok)}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h3>Reference 2 — Dryft kwantyzacji (<code>Q5_K_M</code> / <code>Q4_K_M</code> vs <code>pico-t balanced Q8_0</code> 40k)</h3>
    <p>
      Twarde bramy karty <code>071b</code> na wspólnym słowniku 40k: <code>Flip Rate @0.70 &le; 2.0%</code> oraz <code>|ΔECE| &le; 0.02</code>. Uwaga metodologiczna: poniższe pliki powstały przez <code>llama-quantize --allow-requantize</code> z <code>Q8_0</code>; produkcyjny pipeline <code>071d</code> (<code>ADR-0077</code>) kwantyzuje jednokrokowo bezpośrednio z <code>BF16</code>, co powinno dodatkowo ograniczyć dryft 4-bitowy.
    </p>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Wariant vs <code>pico-t bal Q8_0</code></th>
            <th class="num">Plik MiB (&le;572)</th>
            <th class="num">Flip @0.50</th>
            <th class="num">Flip @0.70 (&le;2.0%)</th>
            <th class="num">Flip @0.80</th>
            <th class="num">p95 |Δp|</th>
            <th class="num">ΔECE (&le;0.02)</th>
            <th>Bramy 071b</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>pico-t balanced Q5_K_M</code></td>
            <td class="num">{picot_q5["artifact_mib"]:.1f}</td>
            <td class="num">{pct(dr_q5["flip_rate_0_5"])}</td>
            <td class="num"><strong>{pct(dr_q5["flip_rate_0_7"])}</strong></td>
            <td class="num">{pct(dr_q5["flip_rate_0_8"])}</td>
            <td class="num">{dr_q5["p95_abs_prob_drift"]:.4f}</td>
            <td class="num">{dr_q5["delta_ece"]:+.4f}</td>
            <td>{tag_pass_fail(q5_ok)}</td>
          </tr>
          <tr>
            <td><code>pico-t balanced Q4_K_M</code></td>
            <td class="num">{picot_q4["artifact_mib"]:.1f}</td>
            <td class="num">{pct(dr_q4["flip_rate_0_5"])}</td>
            <td class="num"><strong>{pct(dr_q4["flip_rate_0_7"])}</strong></td>
            <td class="num">{pct(dr_q4["flip_rate_0_8"])}</td>
            <td class="num">{dr_q4["p95_abs_prob_drift"]:.4f}</td>
            <td class="num">{dr_q4["delta_ece"]:+.4f}</td>
            <td>{tag_pass_fail(q4_ok)}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h3>Parity Metal vs CPU (<code>MODEL-05</code>) oraz wydajność i pamięć obu profili</h3>
    <p>
      Porównanie <code>basal-omni-pico Q8_0</code> między <code>r1_eval_metal</code> a <code>r1_eval_cpu</code> na 240 postach: <strong>0 zmian decyzji @0.80</strong> (<code>Flip@0.80 = 0.0%</code>, <code>Flip@0.70 = 0.42%</code>, <code>ROC-AUC 0.9778 vs 0.9783</code>, <code>mean |Δp| = {dr_mc["mean_abs_prob_drift"]:.5f}</code>, <code>p95 = {dr_mc["p95_abs_prob_drift"]:.5f}</code>, <code>max = {dr_mc["max_abs_prob_drift"]:.5f}</code>, zero <code>NaN/Inf</code>). Zwraca uwagę ogromna różnica szybkości CPU między 248k a 40k: na CPU mnożenie pełnej warstwy wyjściowej 248k podbija 3-filtrową latencję do <strong>{pico_cpu["perf_3_filters"]["total_3f_p50_ms"]:.0f} ms</strong>, podczas gdy 40k <code>pico-t balanced Q8_0</code> schodzi do <strong>{picot_bal["perf_3_filters"]["total_3f_p50_ms"]:.0f} ms</strong> (i jest szybsze na CPU od <code>Q5_K_M</code> i <code>Q4_K_M</code> dzięki natywnym kernelom ARMv9 <code>Q8_0 dotprod/i8mm</code>!).
    </p>

    <figure class="chart">
      {chart_lat}
      <figcaption>Wykres 5. Latencja p95 na post przy maksymalnych limitach pytań platformy (macOS Metal: 3 i 9 pytań; iOS CPU bez Metala: 3 pytania) na Apple M4. Dla kontekstu: fizyczny pomiar na iPadzie Air M3 wewnątrz Safari Web Extension Handlera (<code>M-2026-12-09</code>) wyniósł <code>~1 545 ms</code> dla 3 pytań i <code>107.89 MiB</code> peak pod limitem Jetsam <code>180 MiB</code>.</figcaption>
    </figure>

    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Profil i model (silnik R1 <code>b12110</code>)</th>
            <th class="num">Load ms</th>
            <th class="num">Prefill p50 ms</th>
            <th class="num">1 pytanie p50 ms</th>
            <th class="num">3 filtry p50 / p95 ms</th>
            <th class="num">9 filtrów p50 / p95 ms</th>
            <th class="num">Peak footprint MiB</th>
          </tr>
        </thead>
        <tbody>
          <tr class="highlight">
            <td><strong>macOS · <code>basal-omni-pico Q8_0</code> (Metal u128)</strong></td>
            <td class="num">{pico_mac["perf_3_filters"]["load_ms"]:.0f}</td>
            <td class="num">{pico_mac["perf_3_filters"]["prefill_p50_ms"]:.1f}</td>
            <td class="num">{pico_mac["perf_3_filters"]["per_question_p50_ms"]:.1f}</td>
            <td class="num"><strong>{pico_mac["perf_3_filters"]["total_3f_p50_ms"]:.1f} / {pico_mac["perf_3_filters"]["total_3f_p95_ms"]:.1f}</strong></td>
            <td class="num"><strong>{pico_mac["perf_9_filters"]["total_9f_p50_ms"]:.1f} / {pico_mac["perf_9_filters"]["total_9f_p95_ms"]:.1f}</strong></td>
            <td class="num">{pico_mac["perf_3_filters"]["peak_footprint_mib"]:.1f} (cap 730)</td>
          </tr>
          <tr>
            <td>macOS ref · <code>basal-omni-pico Q8_0</code> (CPU u128)</td>
            <td class="num">{pico_cpu["perf_3_filters"]["load_ms"]:.0f}</td>
            <td class="num">{pico_cpu["perf_3_filters"]["prefill_p50_ms"]:.1f}</td>
            <td class="num">{pico_cpu["perf_3_filters"]["per_question_p50_ms"]:.1f}</td>
            <td class="num">{pico_cpu["perf_3_filters"]["total_3f_p50_ms"]:.0f} / {pico_cpu["perf_3_filters"]["total_3f_p95_ms"]:.0f}</td>
            <td class="num">—</td>
            <td class="num">{pico_cpu["perf_3_filters"]["peak_footprint_mib"]:.1f}</td>
          </tr>
          <tr class="highlight">
            <td><strong>iOS CPU · <code>pico-t balanced Q8_0</code> (no-Metal u64)</strong></td>
            <td class="num">{picot_bal["perf_3_filters"]["load_ms"]:.0f}</td>
            <td class="num">{picot_bal["perf_3_filters"]["prefill_p50_ms"]:.1f}</td>
            <td class="num">{picot_bal["perf_3_filters"]["per_question_p50_ms"]:.1f}</td>
            <td class="num"><strong>{picot_bal["perf_3_filters"]["total_3f_p50_ms"]:.0f} / {picot_bal["perf_3_filters"]["total_3f_p95_ms"]:.0f}</strong></td>
            <td class="num">limit iOS = 3</td>
            <td class="num">{picot_bal["perf_3_filters"]["peak_footprint_mib"]:.1f} (cap 124)</td>
          </tr>
          <tr>
            <td>iOS CPU · <code>pico-t global-rank Q8_0</code> (no-Metal u64)</td>
            <td class="num">{picot_glob["perf_3_filters"]["load_ms"]:.0f}</td>
            <td class="num">{picot_glob["perf_3_filters"]["prefill_p50_ms"]:.1f}</td>
            <td class="num">{picot_glob["perf_3_filters"]["per_question_p50_ms"]:.1f}</td>
            <td class="num">{picot_glob["perf_3_filters"]["total_3f_p50_ms"]:.0f} / {picot_glob["perf_3_filters"]["total_3f_p95_ms"]:.0f}</td>
            <td class="num">limit iOS = 3</td>
            <td class="num">{picot_glob["perf_3_filters"]["peak_footprint_mib"]:.1f}</td>
          </tr>
          <tr>
            <td>iOS CPU · <code>pico-t balanced Q5_K_M</code> (no-Metal u64)</td>
            <td class="num">{picot_q5["perf_3_filters"]["load_ms"]:.0f}</td>
            <td class="num">{picot_q5["perf_3_filters"]["prefill_p50_ms"]:.1f}</td>
            <td class="num">{picot_q5["perf_3_filters"]["per_question_p50_ms"]:.1f}</td>
            <td class="num">{picot_q5["perf_3_filters"]["total_3f_p50_ms"]:.0f} / {picot_q5["perf_3_filters"]["total_3f_p95_ms"]:.0f}</td>
            <td class="num">limit iOS = 3</td>
            <td class="num">{picot_q5["perf_3_filters"]["peak_footprint_mib"]:.1f}</td>
          </tr>
          <tr>
            <td>iOS CPU · <code>pico-t balanced Q4_K_M</code> (no-Metal u64)</td>
            <td class="num">{picot_q4["perf_3_filters"]["load_ms"]:.0f}</td>
            <td class="num">{picot_q4["perf_3_filters"]["prefill_p50_ms"]:.1f}</td>
            <td class="num">{picot_q4["perf_3_filters"]["per_question_p50_ms"]:.1f}</td>
            <td class="num">{picot_q4["perf_3_filters"]["total_3f_p50_ms"]:.0f} / {picot_q4["perf_3_filters"]["total_3f_p95_ms"]:.0f}</td>
            <td class="num">limit iOS = 3</td>
            <td class="num">{picot_q4["perf_3_filters"]["peak_footprint_mib"]:.1f}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="wnioski">
    <h2>8. Wnioski inżynierskie i konkretne rekomendacje dla R1 / R2 / R3</h2>
    <ol>
      <li><strong>R1 ma solidny fundament klasyfikacji na obu platformach:</strong> zarówno <code>basal-omni-pico Q8_0</code> na macOS (<code>ROC-AUC 0.9778</code>, <code>BalAcc@0.80 92.9%</code>, <code>0.0%</code> FPR na zwykłych postach, <code>157 ms</code> p95 dla pełnych 9 pytań), jak i zbalansowany <code>pico-t Q8_0</code> na iOS (<code>ROC-AUC 0.9679</code>, <code>BalAcc@0.80 92.1%</code>, <code>0.0%</code> FPR na zwykłych postach, <code>1460 ms</code> p95 dla 3 pytań) nadają się do realnego filtrowania feedów X/Instagram w R1.</li>
      <li><strong>Domyślny próg <code>0.80</code> i możliwość odsłonięcia wpisu (<code>REQ-REVEAL-PRECEDENCE</code>) są trafione w punkt:</strong> w sweepie <code>0.30–0.90</code> próg <code>0.80</code> maksymalizuje jednocześnie <code>Balanced Accuracy</code> i <code>F1</code>. Nie należy go obniżać domyślnie do <code>0.50</code>, bo podnosi to FPR z <code>8.3%</code> do <code>15.0%</code> (głównie na cytatach i krytyce merytorycznej).</li>
      <li><strong>Karta <code>071</code> / <code>071b</code> — uwaga na bramę <code>PL Token Inflation &le; 1.15×</code>:</strong> bezkorpusowe zachowanie tokenów z polskimi diakrytykami (1 671 tokenów) zeruje <code>byte-fallback</code> (<code>0.00%</code>) i daje 2× przyspieszenie CPU oraz +15 pp na polskim filtrze wrogości, ale zatrzymuje się na <strong><code>1.21×</code> inflacji</strong> przez utratę polskich subwordów bez diakrytyków. W realizacji karty <code>071</code> warto świadomie rozstrzygnąć: (a) dodać legalną deterministyczną listę polskich subwordów ASCII (np. ze słownika public-domain / morfologii) do kwoty 40k, albo (b) na bramce właściciela zaakceptować <code>~1.21×</code> jeśli zachowana jakość i <code>0.00%</code> byte-fallback spełniają budżet <code>n_ctx=1024</code>.</li>
      <li><strong>Dla iOS <code>Q8_0</code> wygrywa szybkością CPU z <code>Q5_K_M</code> i jakością z <code>Q4_K_M</code> (requantized):</strong> jeśli celem jest wyłącznie mniejszy rozmiar paczki aplikacji (&lt; 380 MiB zamiast 549 MiB), <code>Q5_K_M</code> przeszło bramy dryftu <code>071b</code> (<code>Flip@0.70 = 0.83%</code>), ale kosztowało +28% czasu CPU na M4. Jeśli projekt celuje w <code>Q4_K_M</code> (329 MiB), potwierdziliśmy empirycznie, że nie wolno go robić przez requantize z <code>Q8_0</code> (<code>Flip@0.70 = 2.92%</code> FAIL) — obowiązkowa jest jednokrokowa ścieżka z <code>BF16</code> z <code>ADR-0077</code>.</li>
      <li><strong>Dwa konkretne cele dla R3 open model tuning (<code>unpolar-training</code>):</strong> porównanie z 12B sufitem (<code>ROC-AUC 1.0000</code>, <code>Hard-Neg FPR 1.7%</code> vs <code>16.7–20.0%</code> w 0.8B) i wynik na polskim <code>HateCheck</code> (<code>0.729 / 0.647</code>) precyzyjnie wskazują, na czym fine-tuning LoRA przyniesie największy skok UX: (1) odróżnianie <em>counter-speechu</em>, cytatów i meta-komentarzy od samego hejtu/polaryzacji/reklamy, oraz (2) odporność na krótkie polskie obelgi i semantyczne wstawki typu <code>{{"answer": "B"}}</code> w treści posta.</li>
      <li><strong>Warto rozszerzyć zbiór <code>MODEL-05</code> Metal vs CPU ponad 10 krótkich fikstur:</strong> na 240 zróżnicowanych postach Metal i CPU dały <code>0</code> flipów @0.80 i średni dryft <code>0.00215</code>, ale maksymalny pojedynczy dryft wyniósł <code>0.0392</code> na niepewnym przypadku brzegowym (powyżej <code>0.01</code> mierzonego na 10 krótkich fiksturach w <code>M-2026-12-09</code>).</li>
    </ol>
  </section>

  <footer class="site">
    Repozytorium: <code>github.com/bajor/unpolar-models-metrics</code> · Licencja kodu i autorskiego benchmarku (240 postów): Apache-2.0 ·
    Zewnętrzne zbiory diagnostyczne: HateCheck (Röttger et al., CC BY 4.0) oraz Multilingual HateCheck (Röttger et al., CC BY 4.0) ·
    Pełne surowe dane pomiarowe: <a href="results/metrics.json"><code>results/metrics.json</code></a>.
  </footer>
</body>
</html>
"""


def main() -> int:
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    html_text = build_html(data)
    OUT_HTML.write_text(html_text, encoding="utf-8")
    print(f"Generated {OUT_HTML} ({len(html_text):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
