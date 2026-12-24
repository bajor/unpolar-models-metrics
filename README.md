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

---

## Jak uruchomić benchmarki lokalnie

### Szybkie ponowne uruchomienie (gdy dysk zewnętrzny jest podpięty)

Jeśli masz już podpięty dysk `/Volumes/Vimap H3 t7` ze zbudowanymi binarkami (`r1_eval_metal`, `r1_eval_cpu`), modelami i pobranym `HateCheck`:

```sh
# 1. (Opcjonalnie) wyczyść cache poprzednich przebiegów, jeśli chcesz wszystko przeliczyć od zera
rm -rf "/Volumes/Vimap H3 t7/apple-development/builds/unpolar-models-metrics/tmp_eval"

# Lub wyczyść cache tylko jednego modelu, np. pico-t-bal-q8:
# rm -f "/Volumes/Vimap H3 t7/apple-development/builds/unpolar-models-metrics/tmp_eval/pico-t-bal-q8_"*.out.jsonl

# 2. Uruchom pełną ewaluację (zapisuje results/metrics.json)
/Users/m/basal-env/bin/python -u scripts/run_eval.py

# 3. Wygeneruj raport HTML (index.html) z results/metrics.json
python3 scripts/build_html.py

# 4. Obejrzyj raport lokalnie w przeglądarce
python3 -m http.server 8080
# -> otwórz http://localhost:8080/
```

---

### Pełne odtworzenie od zera (czysta maszyna Apple Silicon)

#### 1. Wymagania

- macOS na Apple Silicon (M1–M4) z Xcode Command Line Tools (`clang`, `otool`) oraz `cmake` (`brew install cmake`)
- Python 3.12+ z pakietami: `basal` (lub lokalny clone `github.com/rkinas/basal`), `transformers`, `gguf`, `numpy`
- Około 4 GiB wolnego miejsca poza repozytorium (na build `llama.cpp b12110` i wagi `.gguf`; opcjonalnie +9.5 GiB dla 12B sufitu referencyjnego)

Ustaw ścieżkę roboczą poza repozytorium (żadne wagi `.gguf` ani binarki nie mogą trafiać do Gita):

```sh
export BUILD_ROOT="/Volumes/Vimap H3 t7/apple-development/builds/unpolar-models-metrics"
export SPIKE_ROOT="/Volumes/Vimap H3 t7/apple-development/projects/unpolar-decision-runtime"
mkdir -p "$BUILD_ROOT"/{bin,data,models}
```

#### 2. Pobranie przypiętych danych i modeli

1. **Model główny macOS (`basal-omni-pico-Q8_0.gguf` + metadane Format 2):**
   - Wagi GGUF: `https://huggingface.co/Remek/basal-omni-pico-GGUF` (rewizja `f13a8cd528e446dc705131373371e0755e3ad1cf`, plik `basal-omni-pico-Q8_0.gguf`, oczekiwane SHA-256: `f8ef7349c730fca055c01255cdaa5c7b94848285d634b61996bbde5835437354`) + `CALIBRATION.gguf.json`.
   - Metadane i tokenizer: `https://huggingface.co/Remek/basal-omni-pico` (rewizja `f598459767ba6c7a1a911ba839011fe49f10957f`: `basal.json`, `CALIBRATION.json`, `chat_template.jinja`, `config.json`, `tokenizer.json`, `tokenizer_config.json`).
   - *(Opcjonalnie — tylko jako sufit referencyjny poza R1)*: `Remek/basal-omni-1.0-max-GGUF` (`basal-omni-1.0-max-Q6_K.gguf` + metadane).

2. **Publiczne zbiory retencyjne HateCheck (CC BY 4.0, przypięte rewizje z `docs/14-licensing-strategy.md`):**

```sh
curl -sSL "https://raw.githubusercontent.com/paul-rottger/hatecheck-data/3490854f9691/test_suite_cases.csv" \
  -o "$BUILD_ROOT/data/hatecheck_en.csv"

curl -sSL "https://raw.githubusercontent.com/rewire-online/multilingual-hatecheck/a03f2caf2023/MHC%20Final%20Cases/hatecheck_cases_final_polish.csv" \
  -o "$BUILD_ROOT/data/hatecheck_pl.csv"
```

#### 3. Kompilacja silnika R1 (`llama.cpp` tag `b12110`) w obu wariantach

Pobierz źródła `llama.cpp` tag `b12110` do `$LLAMA_SRC` (np. `git clone --branch b12110 --depth 1 https://github.com/ggml-org/llama.cpp "$BUILD_ROOT/llama.cpp-b12110"`):

```sh
export LLAMA_SRC="$SPIKE_ROOT/vendor/llama.cpp-b12110"

# Wariant A — macOS Metal + Accelerate BLAS (plus llama-quantize)
cmake -S "$LLAMA_SRC" -B "$BUILD_ROOT/llama-mac-metal" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON
cmake --build "$BUILD_ROOT/llama-mac-metal" --target llama llama-quantize -j 8

# Wariant B — iOS/CPU reference: ZERO Metal + Accelerate BLAS (PERF-08)
cmake -S "$LLAMA_SRC" -B "$BUILD_ROOT/llama-mac-cpu" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=OFF \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$BUILD_ROOT/llama-mac-cpu" --target llama -j 8
```

Skompiluj oba natywne runnery z [`engine/r1_eval.c`](engine/r1_eval.c) i potwierdź brak `Metal.framework` w binarce CPU:

```sh
clang -O2 -std=c11 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  engine/r1_eval.c \
  "$BUILD_ROOT/llama-mac-metal/src/libllama.a" \
  "$BUILD_ROOT/llama-mac-metal/ggml/src/libggml.a" \
  "$BUILD_ROOT/llama-mac-metal/ggml/src/libggml-cpu.a" \
  "$BUILD_ROOT/llama-mac-metal/ggml/src/ggml-blas/libggml-blas.a" \
  "$BUILD_ROOT/llama-mac-metal/ggml/src/ggml-metal/libggml-metal.a" \
  "$BUILD_ROOT/llama-mac-metal/ggml/src/libggml-base.a" \
  -lc++ -lm -framework Accelerate -framework Metal -framework Foundation \
  -o "$BUILD_ROOT/bin/r1_eval_metal"

clang -O2 -std=c11 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  engine/r1_eval.c \
  "$BUILD_ROOT/llama-mac-cpu/src/libllama.a" \
  "$BUILD_ROOT/llama-mac-cpu/ggml/src/libggml.a" \
  "$BUILD_ROOT/llama-mac-cpu/ggml/src/libggml-cpu.a" \
  "$BUILD_ROOT/llama-mac-cpu/ggml/src/ggml-blas/libggml-blas.a" \
  "$BUILD_ROOT/llama-mac-cpu/ggml/src/libggml-base.a" \
  -lc++ -lm -framework Accelerate -framework Foundation \
  -o "$BUILD_ROOT/bin/r1_eval_cpu"

# Weryfikacja PERF-08 (r1_eval_cpu NIE może linkować Metal.framework):
otool -L "$BUILD_ROOT/bin/r1_eval_cpu"
```

#### 4. Wygenerowanie modeli `pico-t` dla iOS (40k EN/PL balanced + kwantyzacje)

```sh
/Users/m/basal-env/bin/python scripts/trim_vocab_balanced.py \
  --source "$SPIKE_ROOT/models/basal-omni-pico-Q8_0.gguf" \
  --reference-dir "$SPIKE_ROOT/models/pico" \
  --out-gguf "$BUILD_ROOT/models/pico-t-balanced-Q8_0.gguf" \
  --out-dir "$BUILD_ROOT/models/pico-t-balanced" \
  --target-tokens 40000 \
  --pl-quota 6000

"$BUILD_ROOT/llama-mac-metal/bin/llama-quantize" --allow-requantize \
  "$BUILD_ROOT/models/pico-t-balanced-Q8_0.gguf" \
  "$BUILD_ROOT/models/pico-t-balanced-Q5_K_M.gguf" Q5_K_M

"$BUILD_ROOT/llama-mac-metal/bin/llama-quantize" --allow-requantize \
  "$BUILD_ROOT/models/pico-t-balanced-Q8_0.gguf" \
  "$BUILD_ROOT/models/pico-t-balanced-Q4_K_M.gguf" Q4_K_M
```

#### 5. Uruchomienie benchmarków i przebudowa strony HTML

Możesz nadpisać domyślne ścieżki zmiennymi środowiskowymi `UNPOLAR_BENCH_BUILD_ROOT`, `UNPOLAR_SPIKE_ROOT`, `UNPOLAR_AI_MODELS_ROOT` oraz `UNPOLAR_BASAL_REPO`:

```sh
# (Opcjonalnie) regeneracja 240-postowego zbioru PL+EN
python3 scripts/generate_benchmark_dataset.py

# Uruchomienie pełnej ewaluacji -> results/metrics.json
/Users/m/basal-env/bin/python -u scripts/run_eval.py

# Wygenerowanie raportu HTML -> index.html
python3 scripts/build_html.py
```

#### 6. Walidacja przed commitem / pushem

```sh
python3 -m py_compile scripts/*.py
git status --short  # upewnij się, że brak plików .gguf i binarek
```

Push do brancha `main` automatycznie uruchamia wdrożenie GitHub Pages na <https://bajor.github.io/unpolar-models-metrics/>.

## License

Code, scripts, and the 240-post benchmark dataset are licensed under Apache-2.0.
External diagnostic retention benchmarks (`HateCheck` EN and `Multilingual HateCheck` PL, evaluated locally without committing raw external CSVs) are licensed under CC BY 4.0 by Röttger et al.
