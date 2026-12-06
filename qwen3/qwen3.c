// Qwen3 (dense) inference on the CPU: f16 weights, SIMD dot products, a thread pool,
// a KV cache that is kept across chat turns.
// Reads the .bin files written by export.py. See ../scalar/qwen.c for the plain version.
//
// Compared with ../qwen2/qwen2.c, Qwen3 drops the Q/K/V biases, normalizes every query and
// key head with RMSNorm before RoPE, and can think in a <think> block before it answers.

#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#endif

#define MODEL_MAGIC   0x716B656E
#define HAS_QKV_BIAS  1
#define HAS_QK_NORM   2

static void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(1); }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// ----------------------------------------------------------------------------- f16

static float f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float)f;
#else
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    int exponent = (h >> 10) & 0x1f;
    uint32_t mantissa = h & 0x3ff;
    uint32_t bits;
    if (exponent == 0 && mantissa == 0) {
        bits = sign;
    } else if (exponent == 0) {
        exponent = 1;
        while (!(mantissa & 0x400)) { mantissa <<= 1; exponent--; }
        bits = sign | (uint32_t)(exponent + 112) << 23 | (mantissa & 0x3ff) << 13;
    } else if (exponent == 31) {
        bits = sign | 0xffu << 23 | mantissa << 13;
    } else {
        bits = sign | (uint32_t)(exponent + 112) << 23 | mantissa << 13;
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
#endif
}

// dot product of an f16 weight row with an f32 vector
static float dot_f16(const uint16_t *w, const float *x, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    for (; i + 16 <= n; i += 16) {
        const float16_t *wi = (const float16_t *)(w + i);
        a0 = vfmaq_f32(a0, vld1q_f32(x + i),      vcvt_f32_f16(vld1_f16(wi)));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4),  vcvt_f32_f16(vld1_f16(wi + 4)));
        a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8),  vcvt_f32_f16(vld1_f16(wi + 8)));
        a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12), vcvt_f32_f16(vld1_f16(wi + 12)));
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),     _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i))), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8))), a1);
    }
    __m256 a = _mm256_add_ps(a0, a1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
#endif
    for (; i < n; i++) sum += f16_to_f32(w[i]) * x[i];
    return sum;
}

// ----------------------------------------------------------------------------- thread pool
//
// parallel(task) runs task(i, n) on n threads (i = 0 on the caller) and waits for all of them.
// Idle workers spin for a short time, because a token needs hundreds of dispatches and a
// wake-up from sleep costs tens of microseconds; after that they sleep on a condition variable.

#define MAX_THREADS 64
typedef void (*Task)(int thread, int n_threads);

static struct {
    int n;
    Task task;
    _Atomic unsigned generation;
    _Atomic int running, sleeping;
    pthread_mutex_t lock;
    pthread_cond_t wake;
} pool = { .n = 1, .lock = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER };

static void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

static void prefer_performance_cores(void) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg;
    unsigned seen = 0;
    prefer_performance_cores();
    for (;;) {
        for (long spins = 0; atomic_load(&pool.generation) == seen; spins++) {
            if (spins < 200000) { cpu_relax(); continue; }
            pthread_mutex_lock(&pool.lock);
            atomic_fetch_add(&pool.sleeping, 1);
            while (atomic_load(&pool.generation) == seen) pthread_cond_wait(&pool.wake, &pool.lock);
            atomic_fetch_sub(&pool.sleeping, 1);
            pthread_mutex_unlock(&pool.lock);
        }
        seen = atomic_load(&pool.generation);
        pool.task(id, pool.n);
        atomic_fetch_sub(&pool.running, 1);
    }
    return NULL;
}

static void parallel(Task task) {
    if (pool.n == 1) { task(0, 1); return; }
    pool.task = task;
    atomic_store(&pool.running, pool.n - 1);
    atomic_fetch_add(&pool.generation, 1);
    if (atomic_load(&pool.sleeping) > 0) {
        pthread_mutex_lock(&pool.lock);
        pthread_cond_broadcast(&pool.wake);
        pthread_mutex_unlock(&pool.lock);
    }
    task(0, pool.n);
    while (atomic_load(&pool.running) > 0) cpu_relax();
}

static int performance_core_count(void) {
#if defined(__APPLE__)
    int n = 0;
    size_t size = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, NULL, 0) == 0 && n > 0) return n;
#endif
    long n_online = sysconf(_SC_NPROCESSORS_ONLN);
    return n_online > 0 ? (int)n_online : 1;
}

static void start_threads(int n) {
    pool.n = n < 1 ? 1 : n > MAX_THREADS ? MAX_THREADS : n;
    prefer_performance_cores();
    for (int i = 1; i < pool.n; i++) {
        pthread_t t;
        pthread_create(&t, NULL, worker, (void *)(intptr_t)i);
    }
}

// out (d) = W (d, n) @ x (n), rows split across the threads
static struct { float *out; const float *x; const uint16_t *w; int n, d; } mm;

static void matmul_rows(int thread, int n_threads) {
    int first = (int)((long)mm.d * thread / n_threads), last = (int)((long)mm.d * (thread + 1) / n_threads);
    for (int i = first; i < last; i++) mm.out[i] = dot_f16(mm.w + (size_t)i * mm.n, mm.x, mm.n);
}

static void matmul(float *out, const float *x, const uint16_t *w, int n, int d) {
    mm.out = out; mm.x = x; mm.w = w; mm.n = n; mm.d = d;
    if ((size_t)n * d < 65536) matmul_rows(0, 1);
    else parallel(matmul_rows);
}

// ----------------------------------------------------------------------------- model

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq, head_dim;
    int flags;
    float rope_theta, eps;
} Config;

typedef struct {               // f16, every per-layer tensor stored for all layers back to back
    const uint16_t *embed;     // (vocab, dim)
    const uint16_t *attn_norm; // (layers, dim)
    const uint16_t *wq;        // (layers, heads * head_dim, dim)
    const uint16_t *wk;        // (layers, kv_heads * head_dim, dim)
    const uint16_t *wv;
    const uint16_t *q_norm, *k_norm;  // (layers, head_dim)
    const uint16_t *wo;        // (layers, dim, heads * head_dim)
    const uint16_t *ffn_norm;  // (layers, dim)
    const uint16_t *w_gate, *w_up;  // (layers, hidden_dim, dim)
    const uint16_t *w_down;    // (layers, dim, hidden_dim)
    const uint16_t *final_norm;// (dim)
    const uint16_t *lm_head;   // (vocab, dim)
} Weights;

typedef struct {
    float *x, *xn, *q, *k, *v, *attn_out, *gate, *up, *logits;
    float *scores;             // (threads, context)
    float *key_cache;          // (layers, context, kv_heads * head_dim)
    float *value_cache;
    int context;
} State;

typedef struct { Config config; Weights weights; State state; } Model;

static const uint16_t *take(const uint16_t **cursor, size_t n) {
    const uint16_t *t = *cursor;
    *cursor += n;
    return t;
}

static const uint8_t *map_file(const char *path, size_t *size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    *size = (size_t)st.st_size;
    void *data = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) die("mmap failed");
    madvise(data, *size, MADV_WILLNEED);
    return data;
}

// returns a pointer to the tokenizer, which follows the weights
static const uint8_t *load_model(Model *m, const uint8_t *file, size_t file_size) {
    Config *c = &m->config;
    uint32_t header[2];
    memcpy(header, file, 8);
    if (header[0] != MODEL_MAGIC || header[1] != 3) die("not a version 3 qwen .bin file");
    int32_t h[8];
    memcpy(h, file + 8, sizeof h);
    c->dim = h[0]; c->hidden_dim = h[1]; c->n_layers = h[2]; c->n_heads = h[3];
    c->n_kv_heads = h[4]; c->vocab_size = h[5]; c->max_seq = h[6]; c->head_dim = h[7];
    memcpy(&c->flags, file + 40, 4);
    memcpy(&c->rope_theta, file + 44, 4);
    memcpy(&c->eps, file + 48, 4);
    if (c->flags != HAS_QK_NORM) die("this is not a Qwen3 model (use ../qwen2 for Qwen2)");

    size_t L = c->n_layers, D = c->dim, H = c->hidden_dim, V = c->vocab_size;
    size_t QD = (size_t)c->n_heads * c->head_dim, KVD = (size_t)c->n_kv_heads * c->head_dim;
    const uint16_t *p = (const uint16_t *)(file + 52);
    Weights *w = &m->weights;
    w->embed      = take(&p, V * D);
    w->attn_norm  = take(&p, L * D);
    w->wq         = take(&p, L * QD * D);
    w->wk         = take(&p, L * KVD * D);
    w->wv         = take(&p, L * KVD * D);
    w->q_norm     = take(&p, L * c->head_dim);
    w->k_norm     = take(&p, L * c->head_dim);
    w->wo         = take(&p, L * D * QD);
    w->ffn_norm   = take(&p, L * D);
    w->w_gate     = take(&p, L * H * D);
    w->w_up       = take(&p, L * H * D);
    w->w_down     = take(&p, L * D * H);
    w->final_norm = take(&p, D);
    w->lm_head    = take(&p, V * D);
    if ((const uint8_t *)p > file + file_size) die("model file is truncated");
    return (const uint8_t *)p;
}

static void alloc_state(Model *m, int context) {
    Config *c = &m->config;
    State *s = &m->state;
    size_t QD = (size_t)c->n_heads * c->head_dim, KVD = (size_t)c->n_kv_heads * c->head_dim;
    size_t cache = (size_t)c->n_layers * context * KVD;
    s->context = context;
    s->x = calloc(c->dim, sizeof(float));
    s->xn = calloc(c->dim, sizeof(float));
    s->q = calloc(QD, sizeof(float));
    s->k = calloc(KVD, sizeof(float));
    s->v = calloc(KVD, sizeof(float));
    s->attn_out = calloc(QD, sizeof(float));
    s->gate = calloc(c->hidden_dim, sizeof(float));
    s->up = calloc(c->hidden_dim, sizeof(float));
    s->logits = calloc(c->vocab_size, sizeof(float));
    s->scores = calloc((size_t)MAX_THREADS * context, sizeof(float));
    s->key_cache = calloc(cache, sizeof(float));
    s->value_cache = calloc(cache, sizeof(float));
    if (!s->key_cache || !s->value_cache) die("out of memory for the KV cache (lower -c)");
}

// ----------------------------------------------------------------------------- forward pass

static void rmsnorm(float *out, const float *x, const uint16_t *weight, int n, float eps) {
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) sum_sq += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum_sq / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * f16_to_f32(weight[i]);
}

static void softmax(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static float silu(float x) { return x / (1.0f + expf(-x)); }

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

static struct { Model *m; int layer, pos; } att;

static void attention_heads(int thread, int n_threads) {
    Config *c = &att.m->config;
    State *s = &att.m->state;
    int HD = c->head_dim, NH = c->n_heads, KVD = c->n_kv_heads * HD, pos = att.pos;
    int heads_per_kv = NH / c->n_kv_heads;
    const float *keys   = s->key_cache   + (size_t)att.layer * s->context * KVD;
    const float *values = s->value_cache + (size_t)att.layer * s->context * KVD;
    float *scores = s->scores + (size_t)thread * s->context;
    float scale = 1.0f / sqrtf((float)HD);

    for (int h = NH * thread / n_threads; h < NH * (thread + 1) / n_threads; h++) {
        const float *q = s->q + h * HD;
        int kv = h / heads_per_kv;
        for (int t = 0; t <= pos; t++) {
            const float *k = keys + (size_t)t * KVD + kv * HD;
            float dot = 0.0f;
            for (int i = 0; i < HD; i++) dot += q[i] * k[i];
            scores[t] = dot * scale;
        }
        softmax(scores, pos + 1);
        float *out = s->attn_out + h * HD;
        memset(out, 0, HD * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            const float *v = values + (size_t)t * KVD + kv * HD;
            for (int i = 0; i < HD; i++) out[i] += scores[t] * v[i];
        }
    }
}

static void attention(Model *m, int layer, int pos) {
    Config *c = &m->config;
    Weights *w = &m->weights;
    State *s = &m->state;
    int D = c->dim, HD = c->head_dim, QD = c->n_heads * HD, KVD = c->n_kv_heads * HD;

    matmul(s->q, s->xn, w->wq + (size_t)layer * QD * D, D, QD);
    matmul(s->k, s->xn, w->wk + (size_t)layer * KVD * D, D, KVD);
    matmul(s->v, s->xn, w->wv + (size_t)layer * KVD * D, D, KVD);
    for (int h = 0; h < c->n_heads; h++) {
        rmsnorm(s->q + h * HD, s->q + h * HD, w->q_norm + (size_t)layer * HD, HD, c->eps);
        rope(s->q + h * HD, HD, pos, c->rope_theta);
    }
    for (int h = 0; h < c->n_kv_heads; h++) {
        rmsnorm(s->k + h * HD, s->k + h * HD, w->k_norm + (size_t)layer * HD, HD, c->eps);
        rope(s->k + h * HD, HD, pos, c->rope_theta);
    }

    size_t at = ((size_t)layer * s->context + pos) * KVD;
    memcpy(s->key_cache + at, s->k, KVD * sizeof(float));
    memcpy(s->value_cache + at, s->v, KVD * sizeof(float));

    att.m = m; att.layer = layer; att.pos = pos;
    parallel(attention_heads);
    matmul(s->xn, s->attn_out, w->wo + (size_t)layer * D * QD, QD, D);
}

static void feed_forward(Model *m, int layer) {
    Config *c = &m->config;
    Weights *w = &m->weights;
    State *s = &m->state;
    int D = c->dim, H = c->hidden_dim;
    matmul(s->gate, s->xn, w->w_gate + (size_t)layer * H * D, D, H);
    matmul(s->up,   s->xn, w->w_up   + (size_t)layer * H * D, D, H);
    for (int i = 0; i < H; i++) s->gate[i] = silu(s->gate[i]) * s->up[i];
    matmul(s->xn, s->gate, w->w_down + (size_t)layer * D * H, H, D);
}

static float *forward(Model *m, int token, int pos) {
    Config *c = &m->config;
    Weights *w = &m->weights;
    State *s = &m->state;
    int D = c->dim;
    for (int i = 0; i < D; i++) s->x[i] = f16_to_f32(w->embed[(size_t)token * D + i]);
    for (int l = 0; l < c->n_layers; l++) {
        rmsnorm(s->xn, s->x, w->attn_norm + (size_t)l * D, D, c->eps);
        attention(m, l, pos);
        for (int i = 0; i < D; i++) s->x[i] += s->xn[i];

        rmsnorm(s->xn, s->x, w->ffn_norm + (size_t)l * D, D, c->eps);
        feed_forward(m, l);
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

typedef struct { const char *bytes; int len; } Piece;
typedef struct { uint64_t pair; int rank; } Merge;

typedef struct {
    Piece *pieces;
    int vocab_size;
    int *by_bytes;
    Merge *merges;
    int n_merges;
    int first_special;
    int im_end, end_of_text;
} Tokenizer;

static const Tokenizer *sort_ctx;

static int compare_bytes(const char *a, int alen, const char *b, int blen) {
    int r = memcmp(a, b, alen < blen ? alen : blen);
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

static int32_t read_i32(const uint8_t **p) {
    int32_t v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

static void load_tokenizer(Tokenizer *t, const uint8_t *p) {
    t->vocab_size = read_i32(&p);
    t->pieces = malloc(t->vocab_size * sizeof(Piece));
    t->by_bytes = malloc(t->vocab_size * sizeof(int));
    for (int i = 0; i < t->vocab_size; i++) {
        t->pieces[i].len = read_i32(&p);
        t->pieces[i].bytes = (const char *)p;
        p += t->pieces[i].len;
        t->by_bytes[i] = i;
    }
    sort_ctx = t;
    qsort(t->by_bytes, t->vocab_size, sizeof(int), compare_ids);

    t->n_merges = read_i32(&p);
    t->merges = malloc(t->n_merges * sizeof(Merge));
    for (int i = 0; i < t->n_merges; i++) {
        int left = read_i32(&p), right = read_i32(&p);
        t->merges[i] = (Merge){ pair_key(left, right), i };
    }
    qsort(t->merges, t->n_merges, sizeof(Merge), compare_merges);
    t->first_special = 151643;
    t->im_end = token_id(t, "<|im_end|>", 10);
    t->end_of_text = token_id(t, "<|endoftext|>", 13);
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
    return spaces - 1;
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

// returns the number of tokens, or -1 if they do not fit in max_tokens
static int encode(const Tokenizer *t, const char *text, int *out, int max_tokens) {
    int n = 0, len = (int)strlen(text), i = 0, special_len;
    while (i < len) {
        int id = special_token_at(t, text + i, len - i, &special_len);
        if (id >= 0) {
            if (n == max_tokens) return -1;
            out[n++] = id;
            i += special_len;
            continue;
        }
        int end = i + 1;
        while (end < len && special_token_at(t, text + end, len - end, &special_len) < 0) end++;
        while (i < end) {
            int chunk = chunk_length((const unsigned char *)text + i, end - i);
            if (n + chunk > max_tokens) return -1;
            n += bpe(t, text + i, chunk, out + n);
            i += chunk;
        }
    }
    return n;
}

// ----------------------------------------------------------------------------- generation

typedef struct {
    float temperature;
    int max_reply_tokens;
    int show_stats;
    const char *assistant_start;   // text that opens every assistant turn
} Options;

static int sample(float *logits, int n, float temperature) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    if (temperature == 0.0f) return best;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { logits[i] = expf((logits[i] - logits[best]) / temperature); sum += logits[i]; }
    float r = sum * (float)rand() / ((float)RAND_MAX + 1.0f), cumulative = 0.0f;
    for (int i = 0; i < n; i++) {
        cumulative += logits[i];
        if (r < cumulative) return i;
    }
    return n - 1;
}

// Feed text into the model starting at *pos, then print the reply until an end token.
// Returns 0 if the text does not fit in the context.
static int generate(Model *m, const Tokenizer *t, int *pos, const char *text, const Options *o) {
    int context = m->state.context;
    int *tokens = malloc(context * sizeof(int));
    int n_prompt = encode(t, text, tokens, context - *pos - 1);
    if (n_prompt <= 0) { free(tokens); return 0; }

    double start = now();
    float *logits = NULL;
    for (int i = 0; i < n_prompt; i++) logits = forward(m, tokens[i], (*pos)++);
    double prompt_done = now();

    int n_reply = 0;
    while (n_reply < o->max_reply_tokens && *pos < context) {
        int token = sample(logits, m->config.vocab_size, o->temperature);
        if (token == t->im_end || token == t->end_of_text) break;
        fwrite(t->pieces[token].bytes, 1, t->pieces[token].len, stdout);
        fflush(stdout);
        n_reply++;
        logits = forward(m, token, (*pos)++);
    }
    if (o->show_stats) {
        double end = now();
        fprintf(stderr, "\n[prompt: %d tokens, %.1f tok/s | reply: %d tokens, %.1f tok/s]",
                n_prompt, n_prompt / (prompt_done - start), n_reply, n_reply / (end - prompt_done));
    }
    free(tokens);
    return 1;
}

static void chat(Model *m, const Tokenizer *t, const Options *o) {
    const char *system_turn = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    char line[16384], turn[16384 + 128];
    int pos = 0;
    printf("Chat ready. Ctrl+D to quit.\n\n");
    for (;;) {
        printf("You: ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        line[strcspn(line, "\n")] = 0;
        if (!line[0]) continue;

        snprintf(turn, sizeof turn, "%s<|im_start|>user\n%s<|im_end|>\n%s",
                 pos == 0 ? system_turn : "", line, o->assistant_start);
        printf("Assistant: ");
        if (!generate(m, t, &pos, turn, o)) {
            printf("[context is full, starting a new conversation]\n");
            pos = 0;
            snprintf(turn, sizeof turn, "%s<|im_start|>user\n%s<|im_end|>\n%s",
                     system_turn, line, o->assistant_start);
            if (!generate(m, t, &pos, turn, o)) printf("[message is too long for the context; raise -c]");
        }
        int end_turn[2] = { t->im_end, token_id(t, "\n", 1) };
        for (int i = 0; i < 2 && pos < m->state.context; i++) forward(m, end_turn[i], pos++);
        printf("\n\n");
    }
}

// ----------------------------------------------------------------------------- main

static void usage(const char *program) {
    fprintf(stderr,
        "usage: %s <model.bin> [options] [\"prompt\"]\n"
        "  without a prompt, start a chat\n"
        "  -n <tokens>   longest reply (default 4096)\n"
        "  -t <temp>     sampling temperature, 0 = always the most likely token (default 0.7)\n"
        "  -c <tokens>   context length, including the chat history (default 8192)\n"
        "  --no-think    answer without the <think> block\n"
        "  --raw         continue the prompt as plain text instead of answering it\n"
        "  --stats       print the speed after each reply\n"
        "  THREADS=<n>   environment variable: number of threads\n", program);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 2 || argv[1][0] == '-') usage(argv[0]);
    Options o = { .temperature = 0.7f, .max_reply_tokens = 4096,
                  .assistant_start = "<|im_start|>assistant\n" };
    const char *prompt = NULL;
    int context = 8192, raw = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) o.max_reply_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) o.temperature = atof(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) context = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--raw")) raw = 1;
        else if (!strcmp(argv[i], "--no-think"))
            o.assistant_start = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        else if (!strcmp(argv[i], "--stats")) o.show_stats = 1;
        else if (argv[i][0] == '-') usage(argv[0]);
        else prompt = argv[i];
    }
    srand((unsigned)time(NULL));
    start_threads(getenv("THREADS") ? atoi(getenv("THREADS")) : performance_core_count());

    static Model model;
    static Tokenizer tokenizer;
    size_t file_size;
    const uint8_t *file = map_file(argv[1], &file_size);
    load_tokenizer(&tokenizer, load_model(&model, file, file_size));
    alloc_state(&model, context);
    Config *c = &model.config;
    fprintf(stderr, "qwen3: %d layers, dim %d, %d heads (%d kv), vocab %d, %d threads, context %d\n",
            c->n_layers, c->dim, c->n_heads, c->n_kv_heads, c->vocab_size, pool.n, context);

    if (!prompt) {
        chat(&model, &tokenizer, &o);
        return 0;
    }
    char *text = malloc(strlen(prompt) + 256);
    if (raw) {
        strcpy(text, prompt);
        printf("%s", prompt);
    } else {
        sprintf(text, "<|im_start|>user\n%s<|im_end|>\n%s", prompt, o.assistant_start);
    }
    int pos = 0;
    if (!generate(&model, &tokenizer, &pos, text, &o)) die("prompt is too long for the context; raise -c");
    printf("\n");
    return 0;
}
