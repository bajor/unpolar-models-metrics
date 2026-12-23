// r1_eval.c — R1 decision engine evaluation runner for unpolar on llama.cpp b12110.
//
// Follows unpolar R1 envelope guardrails (PERF-08 / ADR-0037 / ADR-0064 / ADR-0072):
//   - load_mode = LLAMA_LOAD_MODE_MMAP
//   - use_extra_bufts = false
//   - kv_unified = true
//   - flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED
//   - lazy_mode = LLAMA_LAZY_MODE_OFF
//   - n_rs_seq = 0
//   - n_seq_max = 2, n_outputs_max = 2 (1 sequence per llama_decode)
//   - state reuse via llama_memory_seq_cp (seq 0 -> seq 1) across questions sharing a head prefix
//   - Format-2 readout: float32 logits at last position over option code IDs,
//     raw softmax and temperature-calibrated softmax p_cal = softmax(log(max(p, 1e-12)) / T).
//
// Input TSV (tab-separated, one prompt per line, unlimited rows):
//   item_id \t filter_id \t temperature \t code_ids_csv \t head_ids_csv \t tail_ids_csv \t whole_ids_csv
//
// If consecutive lines share the exact same (item_id, head_ids_csv) and --reuse seqcp is enabled,
// seq 0 is kept and copied to seq 1 per question (exact R1 state-reuse path).
// Output: JSONL events to stdout (or --out file).

#include "llama.h"
#include "ggml-backend.h"

#include <mach/mach.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_CODES 32

static FILE *g_out = NULL;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

typedef struct {
    uint64_t footprint;
    uint64_t peak;
    uint64_t resident;
} memory_reading;

static memory_reading read_memory(void) {
    memory_reading r = {0, 0, 0};
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        r.footprint = info.phys_footprint;
        r.resident = info.resident_size;
        if (count >= TASK_VM_INFO_REV4_COUNT) {
            r.peak = info.ledger_phys_footprint_peak;
        }
    }
    return r;
}

static void quiet_log_callback(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level;
    (void)text;
    (void)user_data;
}

static llama_token *parse_ids(const char *text, int *count_out) {
    int cap = 32, n = 0;
    llama_token *vals = (llama_token *)malloc((size_t)cap * sizeof(llama_token));
    const char *p = text;
    while (*p != '\0') {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (n == cap) {
            cap *= 2;
            vals = (llama_token *)realloc(vals, (size_t)cap * sizeof(llama_token));
        }
        vals[n++] = (llama_token)v;
        p = (*end == ',') ? end + 1 : end;
    }
    *count_out = n;
    return vals;
}

typedef struct {
    struct llama_context *ctx;
    struct llama_batch batch;
    int n_batch;
} runner;

static int decode_tokens(runner *st, const llama_token *tokens, int count,
                         llama_seq_id seq, int start_pos) {
    int offset = 0;
    while (offset < count) {
        int chunk = count - offset;
        if (chunk > st->n_batch) chunk = st->n_batch;
        st->batch.n_tokens = chunk;
        for (int i = 0; i < chunk; i++) {
            st->batch.token[i] = tokens[offset + i];
            st->batch.pos[i] = start_pos + offset + i;
            st->batch.n_seq_id[i] = 1;
            st->batch.seq_id[i][0] = seq;
            st->batch.logits[i] = (offset + i == count - 1) ? 1 : 0;
        }
        int status = llama_decode(st->ctx, st->batch);
        if (status != 0) return status;
        offset += chunk;
    }
    return 0;
}

static void read_probs(const float *logits, const llama_token *codes, int n_codes,
                       double temp, double *raw_p, double *cal_p, bool *finite) {
    double max_v = -INFINITY;
    *finite = true;
    for (int i = 0; i < n_codes; i++) {
        double v = (double)logits[codes[i]];
        if (!isfinite(v)) *finite = false;
        if (v > max_v) max_v = v;
    }
    double sum = 0.0;
    for (int i = 0; i < n_codes; i++) {
        raw_p[i] = exp((double)logits[codes[i]] - max_v);
        sum += raw_p[i];
    }
    for (int i = 0; i < n_codes; i++) {
        raw_p[i] /= (sum > 0.0 ? sum : 1.0);
        cal_p[i] = raw_p[i];
    }
    if (temp > 0.0 && fabs(temp - 1.0) > 1e-9) {
        double csum = 0.0;
        for (int i = 0; i < n_codes; i++) {
            double floored = raw_p[i] > 1e-12 ? raw_p[i] : 1e-12;
            cal_p[i] = exp(log(floored) / temp);
            csum += cal_p[i];
        }
        for (int i = 0; i < n_codes; i++) {
            cal_p[i] /= (csum > 0.0 ? csum : 1.0);
        }
    }
}

static bool ids_equal(const llama_token *a, int na, const llama_token *b, int nb) {
    if (na != nb || a == NULL || b == NULL) return false;
    return memcmp(a, b, (size_t)na * sizeof(llama_token)) == 0;
}

int main(int argc, char **argv) {
    g_out = stdout;
    const char *model_path = NULL;
    const char *input_path = NULL;
    const char *out_path = NULL;
    const char *reuse_mode = "seqcp";
    int n_ctx = 2048, n_batch = 512, n_ubatch = 128;
    int n_seq_max = 2, n_outputs_max = 2, n_rs_seq = 0;
    int threads = 4, n_gpu_layers = -1;
    bool cpu_only = false;

    for (int i = 1; i < argc; i++) {
        const char *f = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(f, "--model") == 0 && v) { model_path = argv[++i]; }
        else if (strcmp(f, "--input") == 0 && v) { input_path = argv[++i]; }
        else if (strcmp(f, "--out") == 0 && v) { out_path = argv[++i]; }
        else if (strcmp(f, "--reuse") == 0 && v) { reuse_mode = argv[++i]; }
        else if (strcmp(f, "--n-ctx") == 0 && v) { n_ctx = atoi(argv[++i]); }
        else if (strcmp(f, "--n-batch") == 0 && v) { n_batch = atoi(argv[++i]); }
        else if (strcmp(f, "--n-ubatch") == 0 && v) { n_ubatch = atoi(argv[++i]); }
        else if (strcmp(f, "--threads") == 0 && v) { threads = atoi(argv[++i]); }
        else if (strcmp(f, "--n-gpu-layers") == 0 && v) { n_gpu_layers = atoi(argv[++i]); }
        else if (strcmp(f, "--cpu-only") == 0) { cpu_only = true; n_gpu_layers = 0; }
        else {
            fprintf(stderr, "Unknown option: %s\n", f);
            return 2;
        }
    }
    if (!model_path || !input_path) {
        fprintf(stderr, "Usage: r1_eval --model PATH --input TSV [--out JSONL] [--n-ctx N] [--n-ubatch N] [--n-gpu-layers N] [--cpu-only] [--reuse seqcp|scratch]\n");
        return 2;
    }
    if (out_path) {
        g_out = fopen(out_path, "w");
        if (!g_out) { perror("fopen out"); return 2; }
    }

    llama_log_set(quiet_log_callback, NULL);
    ggml_backend_load_all();

    static ggml_backend_dev_t chosen[2] = {NULL, NULL};
    struct llama_model_params mparams = llama_model_default_params();
    if (cpu_only) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                chosen[0] = dev;
                break;
            }
        }
        mparams.devices = chosen;
    }
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mparams.use_extra_bufts = false;

    double t0 = now_ms();
    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    double load_ms = now_ms() - t0;
    if (!model) {
        fprintf(stderr, "Failed to load model: %s\n", model_path);
        return 1;
    }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)n_batch;
    cparams.n_ubatch = (uint32_t)n_ubatch;
    cparams.n_seq_max = (uint32_t)n_seq_max;
    cparams.n_outputs_max = (uint32_t)n_outputs_max;
    cparams.n_rs_seq = (uint32_t)n_rs_seq;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.kv_unified = true;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    double tc0 = now_ms();
    struct llama_context *ctx = llama_init_from_model(model, cparams);
    double ctx_ms = now_ms() - tc0;
    if (!ctx) {
        fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    memory_reading mload = read_memory();
    fprintf(g_out,
            "{\"event\":\"ready\",\"load_ms\":%.3f,\"ctx_ms\":%.3f,\"n_vocab\":%d,"
            "\"n_params\":%llu,\"model_size\":%llu,\"n_ctx\":%u,\"n_batch\":%d,\"n_ubatch\":%d,"
            "\"n_gpu_layers\":%d,\"cpu_only\":%s,\"reuse\":\"%s\","
            "\"phys_footprint\":%llu,\"peak_footprint\":%llu}\n",
            load_ms, ctx_ms, llama_vocab_n_tokens(vocab),
            (unsigned long long)llama_model_n_params(model),
            (unsigned long long)llama_model_size(model),
            llama_n_ctx(ctx), n_batch, n_ubatch, n_gpu_layers,
            cpu_only ? "true" : "false", reuse_mode,
            (unsigned long long)mload.footprint, (unsigned long long)mload.peak);
    fflush(g_out);

    FILE *fin = fopen(input_path, "r");
    if (!fin) { perror("fopen input"); return 2; }

    runner st = {.ctx = ctx, .n_batch = n_batch};
    st.batch = llama_batch_init(n_batch, 0, n_seq_max);
    llama_memory_t memory = llama_get_memory(ctx);

    bool use_seqcp = (strcmp(reuse_mode, "seqcp") == 0);
    llama_token *cached_head = NULL;
    int cached_head_n = 0;

    char *line = NULL;
    size_t cap = 0;
    ssize_t len = 0;
    double raw_p[MAX_CODES], cal_p[MAX_CODES];
    int processed = 0, failed = 0;

    while ((len = getline(&line, &cap, fin)) > 0) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (line[len - 1] == '\n') line[len - 1] = '\0';

        char *fields[7] = {0};
        int fc = 0;
        char *cur = line;
        while (fc < 7) {
            fields[fc++] = cur;
            char *tab = strchr(cur, '\t');
            if (!tab) break;
            *tab = '\0';
            cur = tab + 1;
        }
        if (fc < 7) continue;

        const char *item_id = fields[0];
        const char *filter_id = fields[1];
        double temp = atof(fields[2]);
        int n_codes = 0, n_head = 0, n_tail = 0, n_whole = 0;
        llama_token *codes = parse_ids(fields[3], &n_codes);
        llama_token *head = parse_ids(fields[4], &n_head);
        llama_token *tail = parse_ids(fields[5], &n_tail);
        llama_token *whole = parse_ids(fields[6], &n_whole);

        if (n_codes > MAX_CODES) n_codes = MAX_CODES;

        double prefix_ms = 0.0;
        double query_ms = 0.0;
        bool reused_prefix = false;
        int status = 0;

        if (!use_seqcp || n_head == 0 || n_tail == 0) {
            llama_memory_clear(memory, true);
            free(cached_head); cached_head = NULL; cached_head_n = 0;
            double qs = now_ms();
            status = decode_tokens(&st, whole, n_whole, 0, 0);
            query_ms = now_ms() - qs;
        } else {
            if (!ids_equal(head, n_head, cached_head, cached_head_n)) {
                llama_memory_clear(memory, true);
                double ps = now_ms();
                status = decode_tokens(&st, head, n_head, 0, 0);
                prefix_ms = now_ms() - ps;
                if (status == 0) {
                    free(cached_head);
                    cached_head = (llama_token *)malloc((size_t)n_head * sizeof(llama_token));
                    memcpy(cached_head, head, (size_t)n_head * sizeof(llama_token));
                    cached_head_n = n_head;
                } else {
                    free(cached_head); cached_head = NULL; cached_head_n = 0;
                }
            } else {
                reused_prefix = true;
            }
            if (status == 0) {
                double qs = now_ms();
                llama_memory_seq_rm(memory, 1, -1, -1);
                llama_memory_seq_cp(memory, 0, 1, -1, -1);
                status = decode_tokens(&st, tail, n_tail, 1, n_head);
                query_ms = now_ms() - qs;
            }
        }

        if (status != 0) {
            failed++;
            fprintf(g_out,
                    "{\"event\":\"error\",\"item\":\"%s\",\"filter\":\"%s\",\"status\":%d,\"n_tokens\":%d}\n",
                    item_id, filter_id, status, n_whole);
        } else {
            const float *logits = llama_get_logits_ith(ctx, -1);
            bool finite = false;
            read_probs(logits, codes, n_codes, temp, raw_p, cal_p, &finite);
            if (use_seqcp && n_head > 0 && n_tail > 0) {
                llama_memory_seq_rm(memory, 1, -1, -1);
            }
            fprintf(g_out,
                    "{\"event\":\"result\",\"item\":\"%s\",\"filter\":\"%s\","
                    "\"n_tokens\":%d,\"n_head\":%d,\"n_tail\":%d,"
                    "\"reused_prefix\":%s,\"prefix_ms\":%.3f,\"query_ms\":%.3f,"
                    "\"finite\":%s,\"raw_p\":[",
                    item_id, filter_id, n_whole, n_head, n_tail,
                    reused_prefix ? "true" : "false", prefix_ms, query_ms,
                    finite ? "true" : "false");
            for (int i = 0; i < n_codes; i++) {
                fprintf(g_out, "%s%.8f", i == 0 ? "" : ",", raw_p[i]);
            }
            fputs("],\"cal_p\":[", g_out);
            for (int i = 0; i < n_codes; i++) {
                fprintf(g_out, "%s%.8f", i == 0 ? "" : ",", cal_p[i]);
            }
            fputs("]}\n", g_out);
            processed++;
        }

        free(codes);
        free(head);
        free(tail);
        free(whole);
    }

    memory_reading mend = read_memory();
    fprintf(g_out,
            "{\"event\":\"summary\",\"processed\":%d,\"failed\":%d,"
            "\"phys_footprint\":%llu,\"peak_footprint\":%llu,\"resident\":%llu}\n",
            processed, failed,
            (unsigned long long)mend.footprint,
            (unsigned long long)mend.peak,
            (unsigned long long)mend.resident);
    fflush(g_out);

    free(cached_head);
    free(line);
    fclose(fin);
    if (out_path) fclose(g_out);
    llama_batch_free(st.batch);
    llama_free(ctx);
    llama_model_free(model);
    return failed > 0 ? 1 : 0;
}
