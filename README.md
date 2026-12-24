# unpolar-models-metrics

Evaluation of **`unpolar` R1** on-device decision models (`basal-omni-pico Q8_0` for `macos-decision`, derived `pico-t` 40k variants for `ios-decision`, plus `basal-omni-1.0-max Q6_K` 12B as an out-of-budget reference ceiling) executed on the native R1 inference engine (**`llama.cpp` tag `b12110`**, `PERF-08` compliant) with Basal Format 2 prompts (`DEC-01`).

## Published Report

- Live GitHub Pages report: <https://bajor.github.io/unpolar-models-metrics/>
- Local HTML entry point: [`index.html`](index.html)
- Raw structured metrics: [`results/metrics.json`](results/metrics.json)

## Layout

- `index.html` + `style.css` — standalone, ink-on-paper Polish/English HTML report with inline SVG charts and concrete error analysis.
- `data/unpolar-content-filter-bench-pl-en.jsonl` — 240 original Apache-2.0 bilingual (PL + EN) social-media posts covering all three R1 starter filters (section 30.7), hard negatives (quotation, counter-speech, news reports, satire, substantive criticism, organic mentions), and adversarial evasion (prompt injection, `<|im_end|>` special-token injection).
- `engine/r1_eval.c` — native C runner for `llama.cpp b12110` matching R1 `contract/profiles.yaml` guardrails (`mmap`, `use_extra_bufts=false`, `kv_unified=true`, `flash_attn=disabled`, `n_rs_seq=0`, `n_seq_max=2`, `n_outputs_max=2`, 1 sequence per `llama_decode`, `llama_memory_seq_cp` state reuse).
- `scripts/trim_vocab_balanced.py` — deterministic corpus-free EN/PL balanced 40k vocabulary trim (card `071` / `ADR-0064`).
- `scripts/generate_benchmark_dataset.py` — reproducible generator for `data/unpolar-content-filter-bench-pl-en.jsonl`.
- `scripts/run_eval.py` — full evaluation pipeline producing `results/metrics.json`.
- `scripts/build_html.py` — HTML + inline SVG report generator from `results/metrics.json`.

## License

Code, scripts, and the 240-post benchmark dataset are licensed under Apache-2.0.
External diagnostic retention benchmarks (`HateCheck` EN and `Multilingual HateCheck` PL, evaluated locally without committing raw external CSVs) are licensed under CC BY 4.0 by Röttger et al.
