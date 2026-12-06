// Qwen2 / Qwen3 inference in plain C: one token at a time, no SIMD, no threads.
// Reads the .bin files written by ../qwen2/export.py and ../qwen3/export.py.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MODEL_MAGIC   0x716B656E
#define HAS_QKV_BIAS  1
#define HAS_QK_NORM   2

static void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(1); }

// ----------------------------------------------------------------------------- model

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq, head_dim;
    int flags;
    float rope_theta, eps;
} Config;

typedef struct {               // every per-layer tensor is stored for all layers back to back
    float *embed;              // (vocab, dim)
    float *attn_norm;          // (layers, dim)
    float *wq, *bq;            // (layers, heads * head_dim, dim), (layers, heads * head_dim)
    float *wk, *bk;            // (layers, kv_heads * head_dim, dim), (layers, kv_heads * head_dim)
    float *wv, *bv;
    float *q_norm, *k_norm;    // (layers, head_dim)
    float *wo;                 // (layers, dim, heads * head_dim)
    float *ffn_norm;           // (layers, dim)
    float *w_gate, *w_up;      // (layers, hidden_dim, dim)
    float *w_down;             // (layers, dim, hidden_dim)
    float *final_norm;         // (dim)
    float *lm_head;            // (vocab, dim)
} Weights;

typedef struct {
    float *x;                  // residual stream (dim)
    float *xn;                 // normalized x (dim)
    float *q, *k, *v;          // this token's query, key, value
    float *attn_out;           // (heads * head_dim)
    float *scores;             // (max_seq)
    float *gate, *up;          // (hidden_dim)
    float *logits;             // (vocab)
    float *key_cache;          // (layers, max_seq, kv_heads * head_dim)
    float *value_cache;
} State;

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    int exponent = (h >> 10) & 0x1f;
    uint32_t mantissa = h & 0x3ff;
    uint32_t bits;
    if (exponent == 0 && mantissa == 0) {
        bits = sign;
    } else if (exponent == 0) {                    // subnormal
        exponent = 1;
        while (!(mantissa & 0x400)) { mantissa <<= 1; exponent--; }
        bits = sign | (uint32_t)(exponent + 112) << 23 | (mantissa & 0x3ff) << 13;
    } else if (exponent == 31) {                   // inf / nan
        bits = sign | 0xffu << 23 | mantissa << 13;
    } else {
        bits = sign | (uint32_t)(exponent + 112) << 23 | mantissa << 13;
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static float *read_tensor(FILE *f, size_t n) {
    uint16_t *half = malloc(n * sizeof(uint16_t));
    float *out = malloc(n * sizeof(float));
    if (!half || !out) die("out of memory");
    if (fread(half, sizeof(uint16_t), n, f) != n) die("model file is truncated");
    for (size_t i = 0; i < n; i++) out[i] = f16_to_f32(half[i]);
    free(half);
    return out;
}

static void read_config(FILE *f, Config *c) {
    uint32_t magic, version;
    int32_t h[8];
    if (fread(&magic, 4, 1, f) != 1 || magic != MODEL_MAGIC) die("not a qwen .bin file");
    if (fread(&version, 4, 1, f) != 1 || version != 3) die("only version 3 files are supported");
    if (fread(h, 4, 8, f) != 8) die("model file is truncated");
    c->dim = h[0]; c->hidden_dim = h[1]; c->n_layers = h[2]; c->n_heads = h[3];
    c->n_kv_heads = h[4]; c->vocab_size = h[5]; c->max_seq = h[6]; c->head_dim = h[7];
    if (fread(&c->flags, 4, 1, f) != 1 || fread(&c->rope_theta, 4, 1, f) != 1 ||
        fread(&c->eps, 4, 1, f) != 1) die("model file is truncated");
}

static void read_weights(FILE *f, const Config *c, Weights *w) {
    size_t L = c->n_layers, D = c->dim, H = c->hidden_dim, V = c->vocab_size;
    size_t QD = (size_t)c->n_heads * c->head_dim, KVD = (size_t)c->n_kv_heads * c->head_dim;
    int bias = c->flags & HAS_QKV_BIAS, qk_norm = c->flags & HAS_QK_NORM;
    memset(w, 0, sizeof *w);
    w->embed     = read_tensor(f, V * D);
    w->attn_norm = read_tensor(f, L * D);
    w->wq = read_tensor(f, L * QD * D);   if (bias) w->bq = read_tensor(f, L * QD);
    w->wk = read_tensor(f, L * KVD * D);  if (bias) w->bk = read_tensor(f, L * KVD);
    w->wv = read_tensor(f, L * KVD * D);  if (bias) w->bv = read_tensor(f, L * KVD);
    if (qk_norm) {
        w->q_norm = read_tensor(f, L * c->head_dim);
        w->k_norm = read_tensor(f, L * c->head_dim);
    }
    w->wo         = read_tensor(f, L * D * QD);
    w->ffn_norm   = read_tensor(f, L * D);
    w->w_gate     = read_tensor(f, L * H * D);
    w->w_up       = read_tensor(f, L * H * D);
    w->w_down     = read_tensor(f, L * D * H);
    w->final_norm = read_tensor(f, D);
    w->lm_head    = read_tensor(f, V * D);
}

static void alloc_state(const Config *c, State *s) {
    size_t QD = (size_t)c->n_heads * c->head_dim, KVD = (size_t)c->n_kv_heads * c->head_dim;
    size_t cache = (size_t)c->n_layers * c->max_seq * KVD;
    s->x = calloc(c->dim, sizeof(float));
    s->xn = calloc(c->dim, sizeof(float));
    s->q = calloc(QD, sizeof(float));
    s->k = calloc(KVD, sizeof(float));
    s->v = calloc(KVD, sizeof(float));
    s->attn_out = calloc(QD, sizeof(float));
    s->scores = calloc(c->max_seq, sizeof(float));
    s->gate = calloc(c->hidden_dim, sizeof(float));
    s->up = calloc(c->hidden_dim, sizeof(float));
    s->logits = calloc(c->vocab_size, sizeof(float));
    s->key_cache = calloc(cache, sizeof(float));
    s->value_cache = calloc(cache, sizeof(float));
    if (!s->key_cache || !s->value_cache) die("out of memory for the KV cache");
}

// ----------------------------------------------------------------------------- math

// out (d) = W (d, n) @ x (n)
static void matmul(float *out, const float *x, const float *w, int n, int d) {
    for (int i = 0; i < d; i++) {
        float sum = 0.0f;
        for (int j = 0; j < n; j++) sum += w[(size_t)i * n + j] * x[j];
        out[i] = sum;
    }
}

static void rmsnorm(float *out, const float *x, const float *weight, int n, float eps) {
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) sum_sq += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum_sq / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * weight[i];
}

static void softmax(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static float silu(float x) { return x / (1.0f + expf(-x)); }

// Rotary position embedding. Qwen rotates element i together with element i + head_dim/2.
static void rope(float *head, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float angle = pos / powf(theta, 2.0f * i / head_dim);
        float c = cosf(angle), s = sinf(angle);
        float a = head[i], b = head[i + half];
        head[i]        = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

// ----------------------------------------------------------------------------- forward pass

static void attention(const Config *c, const Weights *w, State *s, int layer, int pos) {
    int D = c->dim, HD = c->head_dim, NH = c->n_heads, NKV = c->n_kv_heads;
    int QD = NH * HD, KVD = NKV * HD;

    matmul(s->q, s->xn, w->wq + (size_t)layer * QD * D, D, QD);
    matmul(s->k, s->xn, w->wk + (size_t)layer * KVD * D, D, KVD);
    matmul(s->v, s->xn, w->wv + (size_t)layer * KVD * D, D, KVD);

    if (c->flags & HAS_QKV_BIAS) {                       // Qwen2
        for (int i = 0; i < QD; i++)  s->q[i] += w->bq[(size_t)layer * QD + i];
        for (int i = 0; i < KVD; i++) s->k[i] += w->bk[(size_t)layer * KVD + i];
        for (int i = 0; i < KVD; i++) s->v[i] += w->bv[(size_t)layer * KVD + i];
    }
    if (c->flags & HAS_QK_NORM) {                        // Qwen3
        for (int h = 0; h < NH; h++)  rmsnorm(s->q + h * HD, s->q + h * HD, w->q_norm + layer * HD, HD, c->eps);
        for (int h = 0; h < NKV; h++) rmsnorm(s->k + h * HD, s->k + h * HD, w->k_norm + layer * HD, HD, c->eps);
    }
    for (int h = 0; h < NH; h++)  rope(s->q + h * HD, HD, pos, c->rope_theta);
    for (int h = 0; h < NKV; h++) rope(s->k + h * HD, HD, pos, c->rope_theta);

    float *keys   = s->key_cache   + (size_t)layer * c->max_seq * KVD;
    float *values = s->value_cache + (size_t)layer * c->max_seq * KVD;
    memcpy(keys   + (size_t)pos * KVD, s->k, KVD * sizeof(float));
    memcpy(values + (size_t)pos * KVD, s->v, KVD * sizeof(float));

    int heads_per_kv = NH / NKV;                         // grouped-query attention
    for (int h = 0; h < NH; h++) {
        const float *q = s->q + h * HD;
        int kv = h / heads_per_kv;
        for (int t = 0; t <= pos; t++) {
            const float *k = keys + (size_t)t * KVD + kv * HD;
            float dot = 0.0f;
            for (int i = 0; i < HD; i++) dot += q[i] * k[i];
            s->scores[t] = dot / sqrtf((float)HD);
        }
        softmax(s->scores, pos + 1);
        float *out = s->attn_out + h * HD;
        memset(out, 0, HD * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            const float *v = values + (size_t)t * KVD + kv * HD;
            for (int i = 0; i < HD; i++) out[i] += s->scores[t] * v[i];
        }
    }
    matmul(s->xn, s->attn_out, w->wo + (size_t)layer * D * QD, QD, D);
}

static void feed_forward(const Config *c, const Weights *w, State *s, int layer) {
    int D = c->dim, H = c->hidden_dim;
    matmul(s->gate, s->xn, w->w_gate + (size_t)layer * H * D, D, H);
    matmul(s->up,   s->xn, w->w_up   + (size_t)layer * H * D, D, H);
    for (int i = 0; i < H; i++) s->gate[i] = silu(s->gate[i]) * s->up[i];
    matmul(s->xn, s->gate, w->w_down + (size_t)layer * D * H, H, D);
}

static float *forward(const Config *c, const Weights *w, State *s, int token, int pos) {
    int D = c->dim;
    memcpy(s->x, w->embed + (size_t)token * D, D * sizeof(float));
    for (int l = 0; l < c->n_layers; l++) {
        rmsnorm(s->xn, s->x, w->attn_norm + (size_t)l * D, D, c->eps);
        attention(c, w, s, l, pos);
        for (int i = 0; i < D; i++) s->x[i] += s->xn[i];

        rmsnorm(s->xn, s->x, w->ffn_norm + (size_t)l * D, D, c->eps);
        feed_forward(c, w, s, l);
        for (int i = 0; i < D; i++) s->x[i] += s->xn[i];
    }
    rmsnorm(s->x, s->x, w->final_norm, D, c->eps);
    matmul(s->logits, s->x, w->lm_head, D, c->vocab_size);
    return s->logits;
}

// ----------------------------------------------------------------------------- tokenizer
//
// Byte-level BPE. Text is first split into chunks (words, numbers, punctuation, spaces),
// each chunk starts as one token per byte, and the pair with the lowest merge rank is
// merged until no known merge is left. Special tokens such as <|im_start|> are matched
// whole.

typedef struct { char *bytes; int len; } Piece;
typedef struct { uint64_t pair; int rank; } Merge;

typedef struct {
    Piece *pieces;             // token id -> bytes
    int vocab_size;
    int *by_bytes;             // token ids sorted by their bytes, for lookup
    Merge *merges;             // sorted by pair
    int n_merges;
    int first_special;         // ids from here on are special tokens
} Tokenizer;

static const Tokenizer *sort_ctx;

static int compare_bytes(const char *a, int alen, const char *b, int blen) {
    int n = alen < blen ? alen : blen;
    int r = memcmp(a, b, n);
    return r ? r : alen - blen;
}

static int compare_ids(const void *a, const void *b) {
    const Piece *x = &sort_ctx->pieces[*(const int *)a], *y = &sort_ctx->pieces[*(const int *)b];
    return compare_bytes(x->bytes, x->len, y->bytes, y->len);
}

static int compare_merges(const void *a, const void *b) {
    uint64_t x = ((const Merge *)a)->pair, y = ((const Merge *)b)->pair;
    return (x > y) - (x < y);
}

static int token_id(const Tokenizer *t, const char *bytes, int len) {
    int lo = 0, hi = t->vocab_size - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2, id = t->by_bytes[mid];
        int r = compare_bytes(t->pieces[id].bytes, t->pieces[id].len, bytes, len);
        if (r == 0) return id;
        if (r < 0) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

static uint64_t pair_key(int left, int right) { return (uint64_t)(uint32_t)left << 32 | (uint32_t)right; }

static int merge_rank(const Tokenizer *t, int left, int right) {
    Merge key = { pair_key(left, right), 0 };
    Merge *m = bsearch(&key, t->merges, t->n_merges, sizeof(Merge), compare_merges);
    return m ? m->rank : -1;
}

static void read_tokenizer(FILE *f, Tokenizer *t) {
    if (fread(&t->vocab_size, 4, 1, f) != 1) die("tokenizer is missing");
    t->pieces = malloc(t->vocab_size * sizeof(Piece));
    t->by_bytes = malloc(t->vocab_size * sizeof(int));
    for (int i = 0; i < t->vocab_size; i++) {
        Piece *p = &t->pieces[i];
        if (fread(&p->len, 4, 1, f) != 1) die("tokenizer is truncated");
        p->bytes = malloc(p->len + 1);
        if (fread(p->bytes, 1, p->len, f) != (size_t)p->len) die("tokenizer is truncated");
        p->bytes[p->len] = 0;
        t->by_bytes[i] = i;
    }
    sort_ctx = t;
    qsort(t->by_bytes, t->vocab_size, sizeof(int), compare_ids);

    if (fread(&t->n_merges, 4, 1, f) != 1) die("tokenizer is truncated");
    t->merges = malloc(t->n_merges * sizeof(Merge));
    for (int i = 0; i < t->n_merges; i++) {
        int32_t pair[2];
        if (fread(pair, 4, 2, f) != 2) die("tokenizer is truncated");
        t->merges[i] = (Merge){ pair_key(pair[0], pair[1]), i };
    }
    qsort(t->merges, t->n_merges, sizeof(Merge), compare_merges);
    t->first_special = 151643;                           // <|endoftext|> in every Qwen2/3 vocab
}

static int bpe(const Tokenizer *t, const char *text, int len, int *out) {
    int n = 0;
    for (int i = 0; i < len; i++) out[n++] = token_id(t, text + i, 1);
    for (;;) {
        int best = -1, best_rank = INT32_MAX;
        for (int i = 0; i + 1 < n; i++) {
            int r = merge_rank(t, out[i], out[i + 1]);
            if (r >= 0 && r < best_rank) { best = i; best_rank = r; }
        }
        if (best < 0) return n;
        const Piece *a = &t->pieces[out[best]], *b = &t->pieces[out[best + 1]];
        char joined[1024];
        if (a->len + b->len > (int)sizeof joined) return n;
        memcpy(joined, a->bytes, a->len);
        memcpy(joined + a->len, b->bytes, b->len);
        out[best] = token_id(t, joined, a->len + b->len);
        memmove(out + best + 1, out + best + 2, (n - best - 2) * sizeof(int));
        n--;
    }
}

// Pre-tokenizer: a hand-written version of Qwen's split regex
//   's|'t|'re|'ve|'m|'ll|'d | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Bytes >= 0x80 (any non-ASCII UTF-8) count as letters.
static int is_letter(unsigned char c)  { return ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') || c >= 0x80; }
static int is_digit(unsigned char c)   { return c >= '0' && c <= '9'; }
static int is_newline(unsigned char c) { return c == '\n' || c == '\r'; }
static int is_space(unsigned char c)   { return c == ' ' || c == '\t' || c == '\v' || c == '\f' || is_newline(c); }
static int is_symbol(unsigned char c)  { return !is_space(c) && !is_letter(c) && !is_digit(c); }

static int chunk_length(const unsigned char *s, int n) {
    if (s[0] == '\'' && n > 1) {
        char a = s[1] | 0x20, b = n > 2 ? s[2] | 0x20 : 0;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    }
    int i = 0;
    if (is_letter(s[0]) || (!is_newline(s[0]) && !is_digit(s[0]) && n > 1 && is_letter(s[1]))) {
        i = is_letter(s[0]) ? 0 : 1;
        while (i < n && is_letter(s[i])) i++;
        return i;
    }
    if (is_digit(s[0])) return 1;
    i = s[0] == ' ';
    if (i < n && is_symbol(s[i])) {
        while (i < n && is_symbol(s[i])) i++;
        while (i < n && is_newline(s[i])) i++;
        return i;
    }
    int spaces = 0, last_newline = -1;
    while (spaces < n && is_space(s[spaces])) {
        if (is_newline(s[spaces])) last_newline = spaces;
        spaces++;
    }
    if (last_newline >= 0) return last_newline + 1;
    if (spaces == n || spaces == 1) return spaces;
    return spaces - 1;                                  // leave one space for the next word
}

static int special_token_at(const Tokenizer *t, const char *s, int n, int *len) {
    if (s[0] != '<') return -1;
    for (int l = 2; l <= 24 && l <= n; l++) {
        if (s[l - 1] != '>') continue;
        int id = token_id(t, s, l);
        if (id >= t->first_special) { *len = l; return id; }
    }
    return -1;
}

static int encode(const Tokenizer *t, const char *text, int *out, int max_tokens) {
    int n = 0, len = (int)strlen(text), i = 0, special_len;
    while (i < len) {
        int id = special_token_at(t, text + i, len - i, &special_len);
        if (id >= 0) { out[n++] = id; i += special_len; continue; }
        int end = i + 1;
        while (end < len && special_token_at(t, text + end, len - end, &special_len) < 0) end++;
        while (i < end) {
            int chunk = chunk_length((const unsigned char *)text + i, end - i);
            if (n + chunk > max_tokens) die("prompt is too long");
            n += bpe(t, text + i, chunk, out + n);
            i += chunk;
        }
    }
    return n;
}

// ----------------------------------------------------------------------------- sampling

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

static int sample(float *logits, int n, float temperature) {
    if (temperature == 0.0f) return argmax(logits, n);
    for (int i = 0; i < n; i++) logits[i] /= temperature;
    softmax(logits, n);
    float r = (float)rand() / ((float)RAND_MAX + 1.0f), cumulative = 0.0f;
    for (int i = 0; i < n; i++) {
        cumulative += logits[i];
        if (r < cumulative) return i;
    }
    return n - 1;
}

// ----------------------------------------------------------------------------- main

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.bin> \"<prompt>\" [-n max_tokens] [-t temperature] [--raw]\n"
                        "  --raw  continue the text instead of answering it as a chat message\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1], *prompt = argv[2];
    int max_tokens = 256, raw = 0;
    float temperature = 0.0f;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) temperature = atof(argv[++i]);
        else if (!strcmp(argv[i], "--raw")) raw = 1;
    }
    srand((unsigned)time(NULL));

    Config config; Weights weights; Tokenizer tokenizer; State state;
    FILE *f = fopen(model_path, "rb");
    if (!f) { perror(model_path); return 1; }
    read_config(f, &config);
    read_weights(f, &config, &weights);
    read_tokenizer(f, &tokenizer);
    fclose(f);
    alloc_state(&config, &state);

    size_t text_len = strlen(prompt) + 64;
    char *text = malloc(text_len);
    if (raw) snprintf(text, text_len, "%s", prompt);
    else snprintf(text, text_len, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);

    int *tokens = malloc(config.max_seq * sizeof(int));
    int n_prompt = encode(&tokenizer, text, tokens, config.max_seq);
    int im_end = token_id(&tokenizer, "<|im_end|>", 10);
    int end_of_text = token_id(&tokenizer, "<|endoftext|>", 13);

    if (raw) printf("%s", prompt);
    int token = tokens[0];
    for (int pos = 0; pos < config.max_seq && pos < n_prompt - 1 + max_tokens; pos++) {
        float *logits = forward(&config, &weights, &state, token, pos);
        if (pos + 1 < n_prompt) { token = tokens[pos + 1]; continue; }
        token = sample(logits, config.vocab_size, temperature);
        if (token == im_end || token == end_of_text) break;
        fwrite(tokenizer.pieces[token].bytes, 1, tokenizer.pieces[token].len, stdout);
        fflush(stdout);
    }
    printf("\n");
    return 0;
}
