/* Shared by the synthesizer (model.c) and the recognizer (asr.c): the SERCEW01 weight-file reader and the layer
 * kernels, as static inline functions so each model's loops compile with them in place. Row-major time x channels. */
#ifndef SERCE_NN_H
#define SERCE_NN_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const float *w, *b; int in, out; } linear_t;  /* w: (in, out) */
typedef struct { const float *g, *b; int dim; } norm_t;
typedef struct { const float *w, *b; int k, in, out; } conv_t;  /* w: (k, in, out) */
typedef struct { const float *w, *b; int k, ch; } dwconv_t;     /* w: (k, ch) */

typedef struct {
    norm_t norm1, norm_c, norm2;
    linear_t qkv, proj, pw1, pw2, ffn1, ffn2;
    dwconv_t dw;
} enc_block_t;

/* ---------------------------------------------------------------- weight file */

typedef struct {
    const char *name;
    size_t name_len;
    int ndim;
    uint32_t dims[4];
    const float *data;
} entry_t;

typedef struct {
    entry_t *e;
    uint32_t n;
    char *err;
    size_t errlen;
    int failed;
} loader_t;

static inline const float *need4(loader_t *L, const char *name, int ndim, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    if (L->failed) return NULL;
    uint32_t want[4] = {d0, d1, d2, d3};
    for (uint32_t i = 0; i < L->n; i++) {
        const entry_t *e = &L->e[i];
        if (e->name_len != strlen(name) || memcmp(e->name, name, e->name_len) != 0) continue;
        int ok = e->ndim == ndim;
        for (int d = 0; ok && d < ndim; d++) ok = e->dims[d] == want[d];
        if (!ok) {
            snprintf(L->err, L->errlen, "tensor %s has an unexpected shape", name);
            L->failed = 1;
            return NULL;
        }
        return e->data;
    }
    snprintf(L->err, L->errlen, "weight file has no tensor %s", name);
    L->failed = 1;
    return NULL;
}

static inline const float *need(loader_t *L, const char *name, int ndim, uint32_t d0, uint32_t d1, uint32_t d2) {
    return need4(L, name, ndim, d0, d1, d2, 0);
}

static inline int has_tensor(const loader_t *L, const char *name) {
    for (uint32_t i = 0; i < L->n; i++)
        if (L->e[i].name_len == strlen(name) && memcmp(L->e[i].name, name, L->e[i].name_len) == 0) return 1;
    return 0;
}

static inline void get_linear(loader_t *L, linear_t *l, const char *p, int in, int out) {
    char n[96];
    snprintf(n, sizeof n, "%s.w", p);
    l->w = need(L, n, 2, in, out, 0);
    snprintf(n, sizeof n, "%s.b", p);
    l->b = need(L, n, 1, out, 0, 0);
    l->in = in;
    l->out = out;
}

static inline void get_norm(loader_t *L, norm_t *x, const char *p, int dim) {
    char n[96];
    snprintf(n, sizeof n, "%s.g", p);
    x->g = need(L, n, 1, dim, 0, 0);
    snprintf(n, sizeof n, "%s.b", p);
    x->b = need(L, n, 1, dim, 0, 0);
    x->dim = dim;
}

static inline void get_conv(loader_t *L, conv_t *c, const char *p, int k, int in, int out) {
    char n[96];
    snprintf(n, sizeof n, "%s.w", p);
    c->w = need(L, n, 3, k, in, out);
    snprintf(n, sizeof n, "%s.b", p);
    c->b = need(L, n, 1, out, 0, 0);
    c->k = k;
    c->in = in;
    c->out = out;
}

static inline void get_dw(loader_t *L, dwconv_t *c, const char *p, int k, int ch) {
    char n[96];
    snprintf(n, sizeof n, "%s.w", p);
    c->w = need(L, n, 2, k, ch, 0);
    snprintf(n, sizeof n, "%s.b", p);
    c->b = need(L, n, 1, ch, 0, 0);
    c->k = k;
    c->ch = ch;
}

/* main.py's ConformerLiteBlock */
static inline void get_enc_block(loader_t *L, enc_block_t *b, const char *p, int dim, int kernel, int ffn) {
    char n[72];
#define P(s) (snprintf(n, sizeof n, "%s." s, p), n)
    get_norm(L, &b->norm1, P("norm1"), dim);
    get_linear(L, &b->qkv, P("qkv"), dim, 3 * dim);
    get_linear(L, &b->proj, P("proj"), dim, dim);
    get_norm(L, &b->norm_c, P("norm_c"), dim);
    get_linear(L, &b->pw1, P("pw1"), dim, 2 * dim);
    get_dw(L, &b->dw, P("dw"), kernel, dim);
    get_linear(L, &b->pw2, P("pw2"), dim, dim);
    get_norm(L, &b->norm2, P("norm2"), dim);
    get_linear(L, &b->ffn1, P("ffn1"), dim, ffn);
    get_linear(L, &b->ffn2, P("ffn2"), ffn, dim);
#undef P
}

static inline int parse_entries(loader_t *L, unsigned char *buf, size_t len) {
    if (len < 12 || memcmp(buf, "SERCEW01", 8) != 0) {
        snprintf(L->err, L->errlen, "not a Serce weight file (bad magic)");
        return -1;
    }
    memcpy(&L->n, buf + 8, 4);
    if (L->n == 0 || L->n > 100000 || !(L->e = calloc(L->n, sizeof *L->e))) {
        snprintf(L->err, L->errlen, "bad tensor count");
        return -1;
    }
    size_t pos = 12;
    for (uint32_t i = 0; i < L->n; i++) {
        entry_t *e = &L->e[i];
        uint16_t nl;
        if (len - pos < 2) goto truncated;
        memcpy(&nl, buf + pos, 2);
        pos += 2;
        if (len - pos < (size_t)nl + 1) goto truncated;
        e->name = (const char *)buf + pos;
        e->name_len = nl;
        pos += nl;
        e->ndim = buf[pos++];
        if (e->ndim < 1 || e->ndim > 4 || len - pos < 4u * e->ndim) goto truncated;
        size_t count = 1;
        for (int d = 0; d < e->ndim; d++) {
            memcpy(&e->dims[d], buf + pos, 4);
            pos += 4;
            if (e->dims[d] == 0 || e->dims[d] > SIZE_MAX / count) goto truncated;
            count *= e->dims[d];
        }
        size_t pad = (4 - (pos & 3)) & 3;
        if (pad > len - pos) goto truncated;
        pos += pad;
        if (count > (len - pos) / 4) goto truncated;
        e->data = (const float *)(buf + pos);
        pos += count * 4;
    }
    return 0;
truncated:
    snprintf(L->err, L->errlen, "weight file is truncated or corrupt");
    return -1;
}

/* ---------------------------------------------------------------- kernels (row-major, time x channels) */

/* Eight or four floats at any address; the compiler splits them where the CPU's vectors are shorter. */
typedef float v8 __attribute__((vector_size(32), aligned(4), may_alias));
typedef float v4 __attribute__((vector_size(16), aligned(4), may_alias));

/* y += x w for `rows` rows and the first `wide` vectors of columns: the sums stay in registers over all inputs. */
#define MUL_TILE(name, vec)                                                                                                    \
    static inline __attribute__((always_inline)) void name(const float *w, int in, int out, const float *x, float *y, int rows, \
                                                           int wide) {                                                         \
        vec sum[6][2];                                                                                                         \
        for (int r = 0; r < rows; r++)                                                                                         \
            for (int k = 0; k < wide; k++) sum[r][k] = ((const vec *)(y + (size_t)r * out))[k];                                \
        for (int i = 0; i < in; i++, w += out)                                                                                 \
            for (int r = 0; r < rows; r++)                                                                                     \
                for (int k = 0; k < wide; k++) sum[r][k] += x[(size_t)r * in + i] * ((const vec *)w)[k];                       \
        for (int r = 0; r < rows; r++)                                                                                         \
            for (int k = 0; k < wide; k++) ((vec *)(y + (size_t)r * out))[k] = sum[r][k];                                      \
    }
MUL_TILE(mul_tile8, v8)
MUL_TILE(mul_tile4, v4)
#undef MUL_TILE

/* y += x w for T rows of x; w: (in, out) */
static inline void linear_add(const float *restrict w, int in, int out, const float *restrict x, int T, float *restrict y) {
#define COLUMNS(tile, wide)                                                                                                    \
    do {                                                                                                                       \
        int t = 0;                                                                                                             \
        for (; t + 6 <= rows; t += 6) tile(w + o, in, out, x + (size_t)t * in, y + (size_t)t * out + o, 6, wide);              \
        for (; t + 2 <= rows; t += 2) tile(w + o, in, out, x + (size_t)t * in, y + (size_t)t * out + o, 2, wide);              \
        for (; t < rows; t++) tile(w + o, in, out, x + (size_t)t * in, y + (size_t)t * out + o, 1, wide);                      \
    } while (0)
    for (int t0 = 0; t0 < T; t0 += 48, x += (size_t)48 * in, y += (size_t)48 * out) { /* rows that stay in the cache */
        const int rows = T - t0 < 48 ? T - t0 : 48;
        int o = 0;
        for (; o + 16 <= out; o += 16) COLUMNS(mul_tile8, 2);
        for (; o + 4 <= out; o += 4) COLUMNS(mul_tile4, 1);
        for (int t = 0; o < out && t < rows; t++)
            for (int i = 0; i < in; i++)
                for (int k = o; k < out; k++) y[(size_t)t * out + k] += x[(size_t)t * in + i] * w[(size_t)i * out + k];
    }
#undef COLUMNS
}

static inline void linear(const linear_t *l, const float *x, int T, float *y) {
    for (int t = 0; t < T; t++) memcpy(y + (size_t)t * l->out, l->b, sizeof(float) * l->out);
    linear_add(l->w, l->in, l->out, x, T, y);
}

static inline void layer_norm(const norm_t *n, const float *x, int T, float *y) { /* eps 1e-5; y may be x */
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * n->dim;
        float *yt = y + (size_t)t * n->dim;
        double mean = 0.0, var = 0.0;
        for (int c = 0; c < n->dim; c++) mean += xt[c];
        mean /= n->dim;
        for (int c = 0; c < n->dim; c++) var += (xt[c] - mean) * (xt[c] - mean);
        const float inv = (float)(1.0 / sqrt(var / n->dim + 1e-5)), mu = (float)mean;
        for (int c = 0; c < n->dim; c++) yt[c] = (xt[c] - mu) * inv * n->g[c] + n->b[c];
    }
}

static inline float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float silu(float x) { return x * sigmoid(x); }

/* e^x within 2e-7, for x <= 88; plain arithmetic, so loops over it vectorize. */
static inline float fast_expf(float x) {
    x = x < -87.0f ? -87.0f : x;
    const float n = (x * 1.44269504f + 12582912.0f) - 12582912.0f; /* rounds to an integer */
    const float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.6666666e-1f + r * (4.1666666e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
    const int32_t bits = ((int32_t)n + 127) * (1 << 23);
    float two_n;
    memcpy(&two_n, &bits, sizeof two_n);
    return p * two_n;
}

/* gelu for the large layers: erf within 1.5e-7 (Abramowitz and Stegun 7.1.26) */
static inline void gelu_fast(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const float z = fabsf(x[i]) * 0.70710678118654752f, t = 1.0f / (1.0f + 0.3275911f * z);
        const float tail = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * fast_expf(-z * z);
        const float up = 0.5f * tail * x[i]; /* x (1 - Phi(|x|)) */
        x[i] = x[i] > 0.0f ? x[i] - up : up;
    }
}

static inline void gelu_all(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = gelu(x[i]);
}

static inline void add(float *x, const float *y, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] += y[i];
}

/* Depthwise conv over zero-padded input: y[t] = b + sum_j w[j] x[t + j * dilation - pad]. y != x */
static inline void dwconv_dil(const dwconv_t *c, const float *x, int T, int pad, int dilation, float *y) {
    for (int t = 0; t < T; t++) {
        float *yt = y + (size_t)t * c->ch;
        memcpy(yt, c->b, sizeof(float) * c->ch);
        for (int j = 0; j < c->k; j++) {
            const int s = t + j * dilation - pad;
            if (s < 0 || s >= T) continue;
            const float *w = c->w + (size_t)j * c->ch, *xs = x + (size_t)s * c->ch;
            for (int ch = 0; ch < c->ch; ch++) yt[ch] += w[ch] * xs[ch];
        }
    }
}

/* pad k/2 is "same", k-1 causal */
static inline void dwconv_pad(const dwconv_t *c, const float *x, int T, int pad, float *y) { dwconv_dil(c, x, T, pad, 1, y); }

static inline void dwconv(const dwconv_t *c, const float *x, int T, float *y) { dwconv_pad(c, x, T, c->k / 2, y); }

static inline void conv1d(const conv_t *c, const float *x, int T, float *y) { /* zero-padded "same"; y != x */
    const int pad = c->k / 2;
    for (int t = 0; t < T; t++) {
        float *yt = y + (size_t)t * c->out;
        memcpy(yt, c->b, sizeof(float) * c->out);
        for (int j = 0; j < c->k; j++) {
            const int s = t + j - pad;
            if (s < 0 || s >= T) continue;
            for (int i = 0; i < c->in; i++) {
                const float xi = x[(size_t)s * c->in + i], *w = c->w + ((size_t)j * c->in + i) * c->out;
                for (int o = 0; o < c->out; o++) yt[o] += xi * w[o];
            }
        }
    }
}

/* LayerNorm without affine, then * (1 + scale) + shift (AdaLN); eps 1e-5; y may be x. */
static inline void adaln_norm(const float *x, int T, int dim, const float *shift, const float *scale, float *y) {
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * dim;
        float *yt = y + (size_t)t * dim;
        double mean = 0.0, var = 0.0;
        for (int c = 0; c < dim; c++) mean += xt[c];
        mean /= dim;
        for (int c = 0; c < dim; c++) var += (xt[c] - mean) * (xt[c] - mean);
        const float inv = (float)(1.0 / sqrt(var / dim + 1e-5)), mu = (float)mean;
        for (int c = 0; c < dim; c++) yt[c] = (xt[c] - mu) * inv * (1.0f + scale[c]) + shift[c];
    }
}

/* Value k of n when x (m values) is stretched linearly over them, ends aligned. */
static inline float lerp_at(const float *x, int m, int k, int n) {
    const float pos = (float)(m - 1) / (float)(n - 1) * (float)k;
    int i = (int)pos;
    if (i > m - 1) i = m - 1;
    const float lam = pos - (float)i;
    return x[i] * (1.0f - lam) + x[i < m - 1 ? i + 1 : i] * lam;
}

static inline float rand01(uint64_t *state) { /* splitmix64 -> [0, 1) */
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

static inline float gauss(uint64_t *rng) { /* Box-Muller */
    const float u1 = 1.0f - rand01(rng), u2 = rand01(rng); /* u1 in (0, 1] */
    return sqrtf(-2.0f * logf(u1)) * cosf((float)(2.0 * M_PI) * u2);
}

/* Rotary position embedding on the q or k part of a fused qkv row (apply_rope in main.py). */
static inline void rope(float *v, int T, int stride, int dim, int heads) {
    const int hd = dim / heads, half = hd / 2;
    float freq[32];
    const float step = (float)(-log(10000.0) / half);
    for (int i = 0; i < half; i++) freq[i] = expf((float)i * step);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < half; i++) {
            const float ang = (float)t * freq[i], cs = cosf(ang), sn = sinf(ang);
            for (int h = 0; h < heads; h++) {
                float *p = v + (size_t)t * stride + h * hd;
                const float x1 = p[i], x2 = p[i + half];
                p[i] = x1 * cs - x2 * sn;
                p[i + half] = x1 * sn + x2 * cs;
            }
        }
}

/* Multi-head attention over a fused (T, 3*dim) qkv: query i attends to keys i - back .. i + fwd (a negative bound is
 * unlimited). scores: T floats. */
static inline void attention(const float *qkv, int T, int dim, int heads, int back, int fwd, float *out, float *scores) {
    const int hd = dim / heads, stride = 3 * dim;
    const float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < heads; h++)
        for (int i = 0; i < T; i++) {
            const int lo = back < 0 || i - back < 0 ? 0 : i - back;
            const int hi = fwd < 0 || i + fwd > T - 1 ? T - 1 : i + fwd;
            const float *q = qkv + (size_t)i * stride + h * hd;
            float best = -INFINITY, sum = 0.0f;
            for (int j = lo; j <= hi; j++) {
                const float *k = qkv + (size_t)j * stride + dim + h * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += q[d] * k[d];
                scores[j] = s * scale;
                if (scores[j] > best) best = scores[j];
            }
            for (int j = lo; j <= hi; j++) sum += (scores[j] = expf(scores[j] - best));
            float *o = out + (size_t)i * dim + h * hd;
            memset(o, 0, sizeof(float) * hd);
            for (int j = lo; j <= hi; j++) {
                const float p = scores[j] / sum, *v = qkv + (size_t)j * stride + 2 * dim + h * hd;
                for (int d = 0; d < hd; d++) o[d] += p * v[d];
            }
        }
}

/* ---------------------------------------------------------------- network pieces */

typedef struct { float *h, *qkv, *att, *big, *tmp, *scores; } scratch_t;

/* main.py's ConformerLiteBlock (no padding mask: every frame is real): attention, GLU depthwise conv, FFN. */
static inline void enc_block(const enc_block_t *b, float *x, int T, int heads, scratch_t *s) {
    const int D = b->norm1.dim, H = b->ffn1.out;
    const size_t n = (size_t)T * D;
    layer_norm(&b->norm1, x, T, s->h);
    linear(&b->qkv, s->h, T, s->qkv);
    rope(s->qkv, T, 3 * D, D, heads);
    rope(s->qkv + D, T, 3 * D, D, heads);
    attention(s->qkv, T, D, heads, -1, -1, s->att, s->scores);
    linear(&b->proj, s->att, T, s->tmp);
    add(x, s->tmp, n);

    layer_norm(&b->norm_c, x, T, s->h);
    linear(&b->pw1, s->h, T, s->big); /* GLU: u * sigmoid(g) */
    for (int t = 0; t < T; t++)
        for (int c = 0; c < D; c++) s->h[t * D + c] = s->big[t * 2 * D + c] * sigmoid(s->big[t * 2 * D + D + c]);
    dwconv(&b->dw, s->h, T, s->att);
    gelu_all(s->att, n);
    linear(&b->pw2, s->att, T, s->tmp);
    add(x, s->tmp, n);

    layer_norm(&b->norm2, x, T, s->h);
    linear(&b->ffn1, s->h, T, s->big);
    gelu_all(s->big, (size_t)T * H);
    linear(&b->ffn2, s->big, T, s->tmp);
    add(x, s->tmp, n);
}

#endif
