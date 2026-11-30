// Logits from llama.cpp's Kimi-K3 port, for scripts/kimi_k3_llama_reference.py.
//
//   kimi_k3_logits MODEL.gguf N_GPU_LAYERS N_GEN TOKEN...
//
// Prefills TOKEN... (logits at every position), then decodes N_GEN tokens
// greedily one at a time. Prints one JSON object on stdout:
//   {"n_vocab": V, "prefill": [[V floats] per position],
//    "tokens": [N_GEN ids], "steps": [[V floats] per generated token]}
// Token ids in, logits out: no tokenizer involved.

#include "llama.h"
#include "ggml-backend.h"

#include <stdio.h>
#include <stdlib.h>

static void quiet(enum ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// KIMI_DUMP=1: print every named graph tensor of the prefill to stderr as
// `name n sum first4` (compare with `rlx-kimi-k3 trace`); KIMI_DUMP_ALL=1
// prints every value.
static bool dump_cb(struct ggml_tensor * t, bool ask, void * user) {
    (void) user;
    if (ask) {
        return t->name[0] != '\0';
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return true;
    }
    const int64_t n = ggml_nelements(t);
    float * v = malloc(sizeof(float) * n);
    ggml_backend_tensor_get(t, v, 0, sizeof(float) * n);
    double sum = 0;
    for (int64_t i = 0; i < n; i++) {
        sum += v[i];
    }
    fprintf(stderr, "DUMP %s %lld %.6e", t->name, (long long) n, sum);
    const int64_t shown = getenv("KIMI_DUMP_ALL") ? n : 4;
    for (int64_t i = 0; i < n && i < shown; i++) {
        fprintf(stderr, " %.6e", v[i]);
    }
    fputc('\n', stderr);
    free(v);
    return true;
}

static void print_row(const float * v, int n) {
    putchar('[');
    for (int i = 0; i < n; i++) {
        printf(i ? ",%.9g" : "%.9g", v[i]);
    }
    putchar(']');
}

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL.gguf N_GPU_LAYERS N_GEN TOKEN...\n", argv[0]);
        return 2;
    }
    const int ngl = atoi(argv[2]);
    const int n_gen = atoi(argv[3]);
    const int n_prompt = argc - 4;

    llama_log_set(quiet, NULL);
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    struct llama_context_params cp = llama_context_default_params();
    if (getenv("KIMI_DUMP")) {
        cp.cb_eval = dump_cb;
        cp.cb_eval_user_data = NULL;
    }
    cp.n_ctx = n_prompt + n_gen + 8;
    cp.n_batch = n_prompt + 8;
    cp.n_ubatch = n_prompt + 8;
    cp.n_threads = 4;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create a context\n");
        return 1;
    }

    struct llama_batch b = llama_batch_init(n_prompt, 0, 1);
    for (int i = 0; i < n_prompt; i++) {
        b.token[i] = atoi(argv[4 + i]);
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = n_prompt;
    if (llama_decode(ctx, b)) {
        fprintf(stderr, "prefill failed\n");
        return 1;
    }

    printf("{\"n_vocab\":%d,\"prefill\":[", n_vocab);
    for (int i = 0; i < n_prompt; i++) {
        if (i) {
            putchar(',');
        }
        print_row(llama_get_logits_ith(ctx, i), n_vocab);
    }
    printf("],");

    int * toks = malloc(sizeof(int) * (n_gen > 0 ? n_gen : 1));
    float * rows = malloc(sizeof(float) * n_vocab * (n_gen > 0 ? n_gen : 1));
    int tok = argmax(llama_get_logits_ith(ctx, n_prompt - 1), n_vocab);
    for (int s = 0; s < n_gen; s++) {
        toks[s] = tok;
        if (s + 1 == n_gen) {
            break;
        }
        struct llama_batch one = llama_batch_init(1, 0, 1);
        one.token[0] = tok;
        one.pos[0] = n_prompt + s;
        one.n_seq_id[0] = 1;
        one.seq_id[0][0] = 0;
        one.logits[0] = 1;
        one.n_tokens = 1;
        if (llama_decode(ctx, one)) {
            fprintf(stderr, "decode step %d failed\n", s);
            return 1;
        }
        const float * l = llama_get_logits_ith(ctx, 0);
        for (int i = 0; i < n_vocab; i++) {
            rows[s * n_vocab + i] = l[i];
        }
        tok = argmax(l, n_vocab);
        llama_batch_free(one);
    }

    printf("\"tokens\":[");
    for (int s = 0; s < n_gen; s++) {
        printf(s ? ",%d" : "%d", toks[s]);
    }
    printf("],\"steps\":[");
    for (int s = 0; s + 1 < n_gen; s++) {
        if (s) {
            putchar(',');
        }
        print_row(rows + s * n_vocab, n_vocab);
    }
    printf("]}\n");

    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
