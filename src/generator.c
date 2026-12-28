#include "generator.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- mel_flow.py: MelFlow */

#define STEPS 8
#define SOUND_TEMP 0.25f
#define GUIDANCE 1.6f
#define TIME 32 /* sine and cosine each */
#define HEADS 4
#define HD (GEN_ATT / HEADS)

void mel_flow_load(loader_t *L, mel_flow_t *g) {
    if (L->failed || !has_tensor(L, "mel.inp.w")) return;
    g->present = 1;
    g->mean = need(L, "mel.mean", 1, MEL, 0, 0);
    g->std = need(L, "mel.std", 1, MEL, 0, 0);
    g->freq = need(L, "mel.freq", 1, TIME, 0, 0);
    g->none = need(L, "mel.none", 2, 1, SERCE_REF_DIM, 0);
    get_linear(L, &g->inp, "mel.inp", MEL + 2 * LAT, GEN);
    get_linear(L, &g->time1, "mel.time1", 2 * TIME, GEN);
    get_linear(L, &g->time2, "mel.time2", GEN, GEN);
    get_linear(L, &g->spk, "mel.spk", SPK_BN_BI, GEN);
    get_linear(L, &g->cond1, "mel.cond1", GEN, 64);
    get_linear(L, &g->cond2, "mel.cond2", 64, 3 * GEN);
    get_linear(L, &g->out, "mel.out", GEN, MEL);
    get_norm(L, &g->norm, "mel.norm", GEN);
    char p[64];
    for (int i = 0; i < GEN_BLOCKS; i++) {
#define P(s) (snprintf(p, sizeof p, "mel.blocks.%d." s, i), p)
        g->blk[i].mod = need(L, P("mod"), 2, 3, GEN, 0);
        get_dw(L, &g->blk[i].dw, P("dw"), 7, GEN);
        get_linear(L, &g->blk[i].pw1, P("pw1"), GEN, 3 * GEN);
        get_linear(L, &g->blk[i].pw2, P("pw2"), 3 * GEN, GEN);
#undef P
    }
    for (int i = 0; i < GEN_LOOKS; i++) {
#define P(s) (snprintf(p, sizeof p, "mel.look.%d." s, 2 * i + 1), p)
        get_norm(L, &g->look[i].norm, P("norm"), GEN);
        get_linear(L, &g->look[i].q, P("q"), GEN, GEN_ATT);
        get_linear(L, &g->look[i].k, P("k"), SERCE_REF_DIM, GEN_ATT);
        get_linear(L, &g->look[i].v, P("v"), SERCE_REF_DIM, GEN_ATT);
        get_linear(L, &g->look[i].out, P("out"), GEN_ATT, GEN);
#undef P
    }
}

/* What stays the same over the sampling steps: the projected conditions and the reference's keys and values. */
typedef struct {
    const float *spk; /* GEN */
    const float *in;  /* F x GEN, or one row when the conditions are absent */
    int rows, n_ref;
    float *k[GEN_LOOKS], *v[GEN_LOOKS]; /* from keys_values */
} given_t;

/* The reference's keys and values for one attention layer, by head: k (HEADS x HD x n), v (HEADS x n x HD).
 * row: caller-provided scratch of n * GEN_ATT * 2 floats. */
static int keys_values(const linear_t *key, const linear_t *value, const float *ref, int n, float *k, float *v, float *row) {
    float *val = row + (size_t)n * GEN_ATT;
    linear(key, ref, n, row);
    linear(value, ref, n, val);
    for (int h = 0; h < HEADS; h++)
        for (int j = 0; j < n; j++)
            for (int d = 0; d < HD; d++) {
                k[(h * HD + d) * n + j] = row[j * GEN_ATT + h * HD + d];
                v[(h * n + j) * HD + d] = val[j * GEN_ATT + h * HD + d];
            }
    if (n > 1) {
        for (int h = 0; h < HEADS; h++)
            if (pack_w_inplace(k + (size_t)h * HD * n, HD, n) != 0 ||
                pack_w_inplace(v + (size_t)h * n * HD, n, HD) != 0)
                return -1;
    }
    return 0;
}

#ifdef SERCE_SCALAR_KERNEL
#define SERCE_MF_BLK 40
#else
#define SERCE_MF_BLK 48
#endif

/* Queries (F x GEN_ATT) over them -> F x GEN_ATT. scores: n floats. S: SERCE_MF_BLK * n floats. */
static void cross_attention(const float *q, const float *k, const float *v, int F, int n, float *out, float *scores, float *S) {
    if (n == 1) {
        for (int t = 0; t < F; t++) memcpy(out + (size_t)t * GEN_ATT, v, sizeof(float) * GEN_ATT);
        return;
    }
    const float scale = 1.0f / sqrtf((float)HD);
    if (S) {
        float qh[SERCE_MF_BLK * HD], oh[SERCE_MF_BLK * HD];
        for (int t0 = 0; t0 < F; t0 += SERCE_MF_BLK) {
            const int rows = F - t0 < SERCE_MF_BLK ? F - t0 : SERCE_MF_BLK;
            for (int h = 0; h < HEADS; h++) {
                for (int r = 0; r < rows; r++)
                    memcpy(qh + r * HD, q + (size_t)(t0 + r) * GEN_ATT + h * HD, sizeof(float) * HD);
                linear_packed_zero(k + (size_t)h * HD * n, HD, 0, HD, n, qh, rows, S);
                for (int r = 0; r < rows; r++) {
                    float *sr = S + (size_t)r * n;
#ifdef SERCE_SCALAR_KERNEL
                    float best = -INFINITY, sum = 0.0f;
                    for (int j = 0; j < n; j++) best = best > sr[j] ? best : sr[j];
                    for (int j = 0; j < n; j++) sum += (sr[j] = expf_nn((sr[j] - best) * scale));
                    const float inv_sum = 1.0f / sum;
#else
                    const float best = max_f32(sr, n);
                    for (int j = 0; j < n; j++) sr[j] = expf_neg_nn((sr[j] - best) * scale);
                    const float inv_sum = 1.0f / sum_f32(sr, n);
#endif
                    for (int j = 0; j < n; j++) sr[j] *= inv_sum;
                }
                linear_packed_zero(v + (size_t)h * n * HD, n, 0, n, HD, S, rows, oh);
                for (int r = 0; r < rows; r++)
                    memcpy(out + (size_t)(t0 + r) * GEN_ATT + h * HD, oh + r * HD, sizeof(float) * HD);
            }
        }
        return;
    }
    for (int t = 0; t < F; t++)
        for (int h = 0; h < HEADS; h++, q += HD, out += HD) {
            linear_packed_zero(k + (size_t)h * HD * n, HD, 0, HD, n, q, 1, scores);
#ifdef SERCE_SCALAR_KERNEL
            float best = -INFINITY, sum = 0.0f;
            for (int j = 0; j < n; j++) best = best > scores[j] ? best : scores[j];
            for (int j = 0; j < n; j++) sum += (scores[j] = expf_nn((scores[j] - best) * scale));
            const float inv_sum = 1.0f / sum;
#else
            const float best = max_f32(scores, n);
            for (int j = 0; j < n; j++) scores[j] = expf_neg_nn((scores[j] - best) * scale);
            const float inv_sum = 1.0f / sum_f32(scores, n);
#endif
            for (int j = 0; j < n; j++) scores[j] *= inv_sum;
            linear_packed_zero(v + (size_t)h * n * HD, n, 0, n, HD, scores, 1, out);
        }
}

/* MelFlow.forward: velocity of the normalized mels x (F x MEL) at time t. h, d: F x GEN each. */
static void velocity(const mel_flow_t *g, const float *x, float t, const given_t *c, int F, float *h, float *d, float *scores,
                     float *S, float *out) {
    float e[2 * TIME], a[GEN], b[GEN], low[64], mod[3 * GEN];
    float tile_tmp[SERCE_MF_BLK * GEN];
    for (int i = 0; i < TIME; i++) e[i] = sinf(t * g->freq[i] * 1000.0f), e[TIME + i] = cosf(t * g->freq[i] * 1000.0f);
    linear(&g->time1, e, 1, a);
    for (int i = 0; i < GEN; i++) a[i] = silu(a[i]);
    linear(&g->time2, a, 1, b);
    for (int i = 0; i < GEN; i++) b[i] = silu(b[i] + c->spk[i]);
    linear(&g->cond1, b, 1, low);
    linear(&g->cond2, low, 1, mod);
    for (int f = 0; f < F; f++) memcpy(h + (size_t)f * GEN, c->in + (c->rows > 1 ? (size_t)f * GEN : 0), sizeof(float) * GEN);
    linear_add_slice(&g->inp, 0, MEL, x, F, h);
    for (int i = 0; i < GEN_BLOCKS; i++) {
        const int l = i / 2;
        if (i % 2) {
            for (int t0 = 0; t0 < F; t0 += SERCE_MF_BLK) {
                const int rows = F - t0 < SERCE_MF_BLK ? F - t0 : SERCE_MF_BLK;
                float *ht = h + (size_t)t0 * GEN, *dt = d + (size_t)t0 * GEN;
                layer_norm(&g->look[l].norm, ht, rows, dt);
                linear(&g->look[l].q, dt, rows, tile_tmp);
                cross_attention(tile_tmp, c->k[l], c->v[l], rows, c->n_ref, dt, scores, S);
                linear(&g->look[l].out, dt, rows, tile_tmp);
                add(ht, tile_tmp, (size_t)rows * GEN);
            }
        }
        const int dilation = 1 << i % 3;
        float scale[GEN], shift[GEN], gate[GEN];
        for (int k = 0; k < GEN; k++) {
            scale[k] = mod[k] + g->blk[i].mod[k];
            shift[k] = mod[GEN + k] + g->blk[i].mod[GEN + k];
            gate[k] = mod[2 * GEN + k] + g->blk[i].mod[2 * GEN + k];
        }
        dwconv_dil(&g->blk[i].dw, h, F, 3 * dilation, dilation, d);
        int ffn_tile = 16;
        if (g->blk[i].pw1.qtype) {
#if defined(__SSE2__) && !defined(__SSSE3__)
            ffn_tile = 15;
#elif defined(SERCE_SCALAR_KERNEL)
            ffn_tile = 12;
#else
            ffn_tile = 16;
#endif
        } else {
#ifdef SERCE_SCALAR_KERNEL
            ffn_tile = 12;
#else
            ffn_tile = 18;
#endif
        }
        for (int t0 = 0; t0 < F; t0 += ffn_tile) {
            const int rows = F - t0 < ffn_tile ? F - t0 : ffn_tile;
            float *ht = h + (size_t)t0 * GEN, *dt = d + (size_t)t0 * GEN;
            adaln_norm(dt, rows, GEN, shift, scale, dt);
            serce_ffn_gelu_gated(&g->blk[i].pw1, &g->blk[i].pw2, dt, ht, gate, 0.0f, NULL, NULL, rows, ht);
        }
    }
    layer_norm(&g->norm, h, F, h);
    linear(&g->out, h, F, out);
}

size_t mel_flow_arena_bytes(int F, int n_ref) {
    const int n = n_ref < 1 ? 1 : n_ref;
    const size_t frames = (size_t)F * GEN, tokens = (size_t)n * GEN_ATT;
    return serce_align64(sizeof(float) * frames) * 3 +
           serce_align64(sizeof(float) * (tokens + GEN_ATT) * 2 * GEN_LOOKS) +
           serce_align64(sizeof(float) * (size_t)F * MEL * 2) +
           serce_align64(sizeof(float) * (size_t)n) +
           serce_align64(sizeof(float) * (size_t)SERCE_MF_BLK * (size_t)n) +
           serce_align64(sizeof(float) * (size_t)n * GEN_ATT * 2);
}

int mel_flow_sample_arena(const mel_flow_t *g, const float *lat, const float *dec, const float *bn, const float *ref, int n_ref,
                          int F, uint64_t *rng, float *mel, serce_arena_t *a) {
    if (n_ref < 1) ref = g->none, n_ref = 1;
    void *own_raw = NULL;
    serce_arena_t local = {0};
    if (!a) {
        const size_t cap = mel_flow_arena_bytes(F, n_ref);
        own_raw = fftwf_malloc(cap + 64);
        if (!own_raw) return -1;
        local.base = (unsigned char *)(((uintptr_t)own_raw + 63u) & ~(uintptr_t)63u);
        local.cap = cap;
        a = &local;
    }
    const size_t mark = serce_arena_mark(a);
    const size_t frames = (size_t)F * GEN, tokens = (size_t)n_ref * GEN_ATT;
    float *in = serce_arena_alloc(a, sizeof(float) * frames);
    float *h = serce_arena_alloc(a, sizeof(float) * frames);
    float *d = serce_arena_alloc(a, sizeof(float) * frames);
    float *kv = serce_arena_alloc(a, sizeof(float) * (tokens + GEN_ATT) * 2 * GEN_LOOKS);
    float *v = serce_arena_alloc(a, sizeof(float) * (size_t)F * MEL * 2);
    float *scores = serce_arena_alloc(a, sizeof(float) * (size_t)n_ref);
    float *S = serce_arena_alloc(a, sizeof(float) * (size_t)SERCE_MF_BLK * (size_t)n_ref);
    float *kv_tmp = serce_arena_alloc(a, sizeof(float) * (size_t)n_ref * GEN_ATT * 2);
    int rc = -1;
    if (!in || !h || !d || !kv || !v || !scores || !S || !kv_tmp) goto done;
    float spk[GEN], silent[SPK_BN_BI] = {0}, no_spk[GEN];
    linear(&g->spk, bn, 1, spk);
    linear(&g->spk, silent, 1, no_spk);
    for (int f = 0; f < F; f++) memcpy(in + (size_t)f * GEN, g->inp.b, sizeof(float) * GEN);
    linear_add_slice(&g->inp, MEL, LAT, lat, F, in);
    linear_add_slice(&g->inp, MEL + LAT, LAT, dec, F, in);
    given_t full = {.spk = spk, .in = in, .rows = F, .n_ref = n_ref}, none = {.spk = no_spk, .in = g->inp.b, .rows = 1, .n_ref = 1};
    for (int l = 0; l < GEN_LOOKS; l++) {
        float *p = kv + l * 2 * (tokens + GEN_ATT);
        full.k[l] = p, full.v[l] = p + tokens, none.k[l] = p + 2 * tokens, none.v[l] = p + 2 * tokens + GEN_ATT;
        if (keys_values(&g->look[l].k, &g->look[l].v, ref, n_ref, full.k[l], full.v[l], kv_tmp)) goto done;
        if (keys_values(&g->look[l].k, &g->look[l].v, g->none, 1, none.k[l], none.v[l], kv_tmp)) goto done;
    }
    for (size_t i = 0; i < (size_t)F * MEL; i++) mel[i] = rng ? SOUND_TEMP * gauss(rng) : 0.0f;
    for (int s = 0; s < STEPS; s++) {
        const float t = 1.0f - cosf((float)(M_PI / 2) * s / STEPS), dt = 1.0f - cosf((float)(M_PI / 2) * (s + 1) / STEPS) - t;
        float *u = v + (size_t)F * MEL;
        velocity(g, mel, t, &full, F, h, d, scores, S, v);
        velocity(g, mel, t, &none, F, h, d, scores, S, u);
        for (size_t i = 0; i < (size_t)F * MEL; i++) mel[i] += dt * (v[i] + (GUIDANCE - 1.0f) * (v[i] - u[i]));
    }
    for (int f = 0; f < F; f++)
        for (int k = 0; k < MEL; k++) mel[f * MEL + k] = mel[f * MEL + k] * g->std[k] + g->mean[k];
    rc = 0;
done:
    serce_arena_reset(a, mark);
    if (own_raw) fftwf_free(own_raw);
    return rc;
}

int mel_flow_sample(const mel_flow_t *g, const float *lat, const float *dec, const float *bn, const float *ref, int n_ref, int F,
                    uint64_t *rng, float *mel) {
    return mel_flow_sample_arena(g, lat, dec, bn, ref, n_ref, F, rng, mel, NULL);
}

/* ---------------------------------------------------------------- refiner.py: Refiner. Arrays are time x frequency x channels. */

static void get_conv2(loader_t *L, conv2_t *c, const char *p, int kt, int kf, int in, int out) {
    char n[96];
    memset(c, 0, sizeof *c);
    c->kt = kt, c->kf = kf, c->in = in, c->out = out;
    snprintf(n, sizeof n, "%s.w", p);
    uint32_t want[4] = {(uint32_t)kt, (uint32_t)kf, (uint32_t)in, (uint32_t)out};
    entry_t *e = find_entry(L, n, 4, want);
    if (!L->failed && e) {
        const int row_in = kt * kf * in;
        const int is_low = strcmp(p, "wh.low") == 0 && kt == 1;
        const int is_high = strcmp(p, "wh.high") == 0 && kt == 1 && kf <= 4;
        if (e->dtype == SERCE_DT_S8_COL || e->dtype == SERCE_DT_S6_COL) {
            const size_t cnt = (size_t)row_in * (size_t)out;
            const size_t data_bytes = e->dtype == SERCE_DT_S8_COL ? cnt : (cnt * 6 + 7) / 8;
            unsigned char *raw = NULL;
            int free_raw = 0;
            if (serce_read_raw(L, e, &raw, &free_raw) == 0) {
                int8_t *wq = malloc(cnt);
                float *sw = malloc(sizeof(float) * (size_t)out);
                if (!wq || !sw) {
                    free(wq);
                    free(sw);
                    snprintf(L->err, L->errlen, "out of memory");
                    L->failed = 1;
                } else {
                    if (e->dtype == SERCE_DT_S8_COL) memcpy(wq, raw, cnt);
                    else serce_unpack_u6_to_s8(raw, cnt, wq);
                    memcpy(sw, raw + data_bytes, sizeof(float) * (size_t)out);
                    if (is_low) {
                        c->q_mode = 1;
                        serce_pack_q_matrix(L, wq, sw, row_in, out, e->dtype, &c->q_low);
                    } else if (is_high) {
                        c->q_mode = 2;
                        for (int df = 0; df < kf; df++)
                            serce_pack_q_matrix(L, wq + (size_t)df * in * out, sw, in, out, e->dtype, &c->q_tap[df]);
                    } else {
                        snprintf(L->err, L->errlen, "tensor %s cannot be quantized", n);
                        L->failed = 1;
                    }
                    free(wq);
                    free(sw);
                }
                if (free_raw) free(raw);
            }
        } else {
            float *w = entry_as_f32(L, e, n);
            const uint8_t qpol = L->quant_req && (is_low || is_high) ? serce_quant_policy(p, row_in, out, L->is_fast_tr) : SERCE_DT_FP32;
            if (!L->failed && w && qpol != SERCE_DT_FP32) {
                if (is_low) {
                    c->q_mode = 1;
                    serce_quantize_and_pack(L, w, row_in, out, qpol, &c->q_low);
                } else {
                    c->q_mode = 2;
                    for (int df = 0; df < kf; df++)
                        serce_quantize_and_pack(L, w + (size_t)df * in * out, in, out, qpol, &c->q_tap[df]);
                }
            } else if (!L->failed && w) {
                if (pack_w_inplace(w, row_in, out) != 0) {
                    snprintf(L->err, L->errlen, "out of memory");
                    L->failed = 1;
                }
                c->w = w;
            }
        }
    }
    snprintf(n, sizeof n, "%s.b", p);
    c->b = need(L, n, 1, out, 0, 0);
}

static void get_frame_norm(loader_t *L, frame_norm_t *x, const char *p, int ch) {
    char n[96];
    snprintf(n, sizeof n, "%s.g", p);
    x->g = need(L, n, 1, ch, 0, 0);
    snprintf(n, sizeof n, "%s.b", p);
    x->b = need(L, n, 1, ch, 0, 0);
}

#ifdef SERCE_SCALAR_KERNEL
static int pack_dw7_ch4_inplace(float *w, int ch) {
    if (ch < 4 || (ch & 3) != 0) return 0;
    float *tmp = malloc(sizeof(float) * 49 * (size_t)ch);
    if (!tmp) return -1;
    float *dst = tmp;
    for (int c = 0; c < ch; c += 4)
        for (int p = 0; p < 49; p++, dst += 4) memcpy(dst, w + (size_t)p * ch + c, 4 * sizeof(float));
    memcpy(w, tmp, sizeof(float) * 49 * (size_t)ch);
    free(tmp);
    return 0;
}
#else
static int pack_dw7_vec_inplace(float *w, int ch) {
    if (ch < SERCE_VEC_W || ch > 128 || (ch % SERCE_VEC_W) != 0) return 0;
    float *tmp = malloc(sizeof(float) * 49 * (size_t)ch);
    if (!tmp) return -1;
    float *dst = tmp;
    for (int s = 0; s < 7; s++)
        for (int c = 0; c < ch; c += SERCE_VEC_W)
            for (int j = 0; j < 7; j++, dst += SERCE_VEC_W)
                memcpy(dst, w + (size_t)(s * 7 + j) * ch + c, SERCE_VEC_W * sizeof(float));
    memcpy(w, tmp, sizeof(float) * 49 * (size_t)ch);
    free(tmp);
    return 0;
}
#endif

static void get_block(loader_t *L, ref_block_t *b, const char *prefix, const char *name, int ch) {
    char p[96];
#define P(s) (snprintf(p, sizeof p, "%s.%s." s, prefix, name), p)
    b->ch = ch;
    float *dw = need(L, P("dw"), 3, 7, 7, ch);
#ifdef SERCE_SCALAR_KERNEL
    if (!L->failed && dw && pack_dw7_ch4_inplace(dw, ch) != 0) {
        snprintf(L->err, L->errlen, "out of memory");
        L->failed = 1;
    }
#else
    if (!L->failed && dw && pack_dw7_vec_inplace(dw, ch) != 0) {
        snprintf(L->err, L->errlen, "out of memory");
        L->failed = 1;
    }
#endif
    b->dw = dw;
    b->gamma = need(L, P("gamma"), 1, ch, 0, 0);
    get_frame_norm(L, &b->norm, P("norm"), ch);
    get_linear(L, &b->up, P("up"), ch, 2 * ch);
    get_linear(L, &b->down, P("down"), 2 * ch, ch);
#undef P
}

static void get_taps(loader_t *L, taps_t *x, const char *name, int bands) {
    memset(x, 0, sizeof *x);
    const float *w = need(L, name, 2, REF_BINS, bands, 0);
    for (int k = 0; w && k < REF_BINS; k++)
        for (int b = 0, n = 0; b < bands && n < 2; b++)
            if (w[k * bands + b] != 0.0f) x->idx[k][n] = b, x->w[k][n++] = w[k * bands + b];
}

static int fft_plan_pair(fftwf_plan *fwd, fftwf_plan *inv) {
    float *frame = fftwf_malloc(sizeof(float) * REF_FFT);
    fftwf_complex *spec = fftwf_malloc(sizeof(fftwf_complex) * REF_BINS);
    if (frame && spec) {
        *fwd = fftwf_plan_dft_r2c_1d(REF_FFT, frame, spec, FFTW_ESTIMATE);
        *inv = fftwf_plan_dft_c2r_1d(REF_FFT, spec, frame, FFTW_ESTIMATE);
    }
    fftwf_free(frame), fftwf_free(spec);
    return *fwd && *inv ? 0 : -1;
}

void refiner_load(loader_t *L, refiner_t *r) {
    if (L->failed || !has_tensor(L, "ref.inp.w")) return;
    r->present = 1;
    get_linear(L, &r->cond, "ref.cond", REF_FEAT, REF_MAPS * REF_SPREAD);
    get_conv2(L, &r->inp, "ref.inp", 3, 5, REF_IN, REF_CH);
    get_conv2(L, &r->low, "ref.low", 1, 4, REF_CH, REF_DEEP);
    get_conv2(L, &r->high, "ref.high", 1, 3, REF_DEEP, 2 * REF_CH);
    get_conv2(L, &r->out, "ref.out", 1, 5, REF_CH, 4);
    get_frame_norm(L, &r->inp_norm, "ref.inp_norm", REF_CH);
    get_frame_norm(L, &r->mid_norm, "ref.mid_norm", REF_DEEP);
    get_frame_norm(L, &r->out_norm, "ref.out_norm", REF_CH);
    get_block(L, &r->enc, "ref", "enc.0", REF_CH);
    get_block(L, &r->dec, "ref", "dec.0", REF_CH);
    for (int i = 0; i < REF_MID; i++) {
        char p[16];
        snprintf(p, sizeof p, "mid.%d", i);
        get_block(L, &r->mid[i], "ref", p, REF_DEEP);
    }
    get_taps(L, &r->interp, "ref.interp", REF_ENV);
    get_taps(L, &r->spread, "ref.spread", REF_SPREAD);
    r->minphase = need(L, "ref.minphase", 2, REF_ENV, REF_BINS, 0);
    for (int n = 0; n < REF_FFT; n++) r->win[n] = (float)sqrt(0.5 - 0.5 * cos(2.0 * M_PI * n / REF_FFT));
}

int refiner_plan(refiner_t *r) { return fft_plan_pair(&r->fwd, &r->inv); }

void refiner_free(refiner_t *r) {
    if (r->fwd) fftwf_destroy_plan(r->fwd);
    if (r->inv) fftwf_destroy_plan(r->inv);
}

/* Frame t of a kt=3 (or general) convolution reading from a circular ring buffer (ring_cap slots of ring_elems). */
static void conv2_frame_ring(const conv2_t *c, const float *ring, int ring_cap, size_t ring_elems, int T, int Fi, int t,
                             int pad, int Fo, float *y) {
    for (int f = 0; f < Fo; f++) memcpy(y + (size_t)f * c->out, c->b, sizeof(float) * c->out);
    for (int dt = 0; dt < c->kt; dt++) {
        const int s = t + dt - c->kt / 2;
        if (s < 0 || s >= T) continue;
        const float *xs = ring + (size_t)(s % ring_cap) * ring_elems;
        for (int df = 0; df < c->kf; df++) {
            const int f0 = pad - df > 0 ? pad - df : 0;
            const int f1 = Fi + pad - df < Fo ? Fi + pad - df : Fo;
            if (f1 > f0) {
                const float *xp = xs + (size_t)(f0 + df - pad) * c->in;
                linear_packed_add(c->w, c->kt * c->kf * c->in, (dt * c->kf + df) * c->in, c->in, c->out,
                                  xp, f1 - f0, y + (size_t)f0 * c->out, NULL, 0);
            }
        }
    }
}

/* Single-frame kt=1, stride=1 convolution; if add_x != NULL, initializes y[0..add_n-1] = add_x + b and accumulates. */
static void conv2_frame_add(const conv2_t *c, const float *x, int Fi, int pad, int Fo, float *y,
                            const float *add_x, int add_n) {
    if (add_x) {
        const int out = c->out;
        for (int k = 0; k < add_n; k++) y[k] = add_x[k] + c->b[k % out];
        for (int k = add_n; k < Fo * out; k++) y[k] = c->b[k % out];
    } else {
        for (int f = 0; f < Fo; f++) memcpy(y + (size_t)f * c->out, c->b, sizeof(float) * c->out);
    }
    for (int df = 0; df < c->kf; df++) {
        const int f0 = pad - df > 0 ? pad - df : 0;
        const int f1 = Fi + pad - df < Fo ? Fi + pad - df : Fo;
        if (f1 > f0) {
            const float *xp = x + (size_t)(f0 + df - pad) * c->in;
            if (c->q_mode == 2 && df < c->kf)
                serce_linear_q_dispatch(&c->q_tap[df], xp, f1 - f0, y + (size_t)f0 * c->out, NULL, 1);
            else
                linear_packed_add(c->w, c->kf * c->in, df * c->in, c->in, c->out,
                                  xp, f1 - f0, y + (size_t)f0 * c->out, NULL, 0);
        }
    }
}

/* In-place/skip kt=1, stride=1 conv accumulation: dst[0..dst_n-1] = skip + b + conv(x), handling trailing partial pixel. */
static void conv2_frame_add_from_skip(const conv2_t *c, const float *x, int Fi, int pad, int Fo, const float *skip,
                                      float *dst, int dst_n) {
    const int out = c->out;
    const int full_f = dst_n / out;
    const int rem = dst_n - full_f * out;
    float tail[128];
    for (int f = 0; f < full_f; f++) {
        const float *sp = skip + (size_t)f * out;
        float *dp = dst + (size_t)f * out;
        for (int k = 0; k < out; k++) dp[k] = sp[k] + c->b[k];
    }
    if (rem > 0) {
        const float *sp = skip + (size_t)full_f * out;
        for (int k = 0; k < rem; k++) tail[k] = sp[k] + c->b[k];
        for (int k = rem; k < out; k++) tail[k] = c->b[k];
    }
    for (int df = 0; df < c->kf; df++) {
        const int f0 = pad - df > 0 ? pad - df : 0;
        const int f1 = Fi + pad - df < Fo ? Fi + pad - df : Fo;
        const int f1_full = f1 < full_f ? f1 : full_f;
        if (f1_full > f0) {
            const float *xp = x + (size_t)(f0 + df - pad) * c->in;
            if (c->q_mode == 2 && df < c->kf)
                serce_linear_q_dispatch(&c->q_tap[df], xp, f1_full - f0, dst + (size_t)f0 * out, NULL, 1);
            else
                linear_packed_add(c->w, c->kf * c->in, df * c->in, c->in, out,
                                  xp, f1_full - f0, dst + (size_t)f0 * out, NULL, 0);
        }
        if (rem > 0 && full_f >= f0 && full_f < f1) {
            const float *xp = x + (size_t)(full_f + df - pad) * c->in;
            if (c->q_mode == 2 && df < c->kf)
                serce_linear_q_dispatch(&c->q_tap[df], xp, 1, tail, NULL, 1);
            else
                linear_packed_add(c->w, c->kf * c->in, df * c->in, c->in, out,
                                  xp, 1, tail, NULL, 0);
        }
    }
    if (rem > 0) memcpy(dst + (size_t)full_f * out, tail, sizeof(float) * (size_t)rem);
}

/* Frame t of a kt=1, stride=2 convolution, L1D-tiled using stack pack buffer (no big scratch needed). */
static void conv2_stride2_frame(const conv2_t *c, const float *x, int Fi, int t, int pad, int Fo, float *y) {
    const int row_in = c->kf * c->in;
    const float *xt = x + (size_t)t * Fi * c->in;
    enum { TILE = 24 };
    if (row_in <= 256) {
        float pack[TILE * 256];
        for (int f0 = 0; f0 < Fo; f0 += TILE) {
            const int fn = Fo - f0 < TILE ? Fo - f0 : TILE;
            for (int oi = 0; oi < fn; oi++) {
                const int f = f0 + oi;
                float *dst = pack + (size_t)oi * row_in;
                const int first = f * 2 - pad, lo = first < 0 ? -first : 0, hi = first + c->kf > Fi ? Fi - first : c->kf;
                if (lo > 0) memset(dst, 0, sizeof(float) * (size_t)lo * c->in);
                if (hi > lo) memcpy(dst + (size_t)lo * c->in, xt + (size_t)(first + lo) * c->in, sizeof(float) * (size_t)(hi - lo) * c->in);
                if (hi < c->kf) memset(dst + (size_t)hi * c->in, 0, sizeof(float) * (size_t)(c->kf - hi) * c->in);
            }
            float *yo = y + (size_t)f0 * c->out;
            if (c->q_mode == 1)
                serce_linear_q_dispatch(&c->q_low, pack, fn, yo, c->b, 0);
            else
                linear_packed_add(c->w, row_in, 0, row_in, c->out, pack, fn, yo, c->b, 0);
        }
        return;
    }
    float *pack = malloc(sizeof(float) * (size_t)row_in);
    if (!pack) return;
    for (int f = 0; f < Fo; f++) {
        const int first = f * 2 - pad, lo = first < 0 ? -first : 0, hi = first + c->kf > Fi ? Fi - first : c->kf;
        if (lo > 0) memset(pack, 0, sizeof(float) * (size_t)lo * c->in);
        if (hi > lo) memcpy(pack + (size_t)lo * c->in, xt + (size_t)(first + lo) * c->in, sizeof(float) * (size_t)(hi - lo) * c->in);
        if (hi < c->kf) memset(pack + (size_t)hi * c->in, 0, sizeof(float) * (size_t)(c->kf - hi) * c->in);
        float *yo = y + (size_t)f * c->out;
        if (c->q_mode == 1)
            serce_linear_q_dispatch(&c->q_low, pack, 1, yo, c->b, 0);
        else
            linear_packed_add(c->w, row_in, 0, row_in, c->out, pack, 1, yo, c->b, 0);
    }
    free(pack);
}

/* FrameNorm on one frame (F x ch), in place. */
static void frame_norm(const frame_norm_t *n, float *x, int F, int ch) {
#ifdef SERCE_SCALAR_KERNEL
#if defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__)
    if (serce_vfp_vec && F >= 1 && ch >= 8 && (ch & 7) == 0 && ch <= 128) {
        serce_frame_norm_vfpvec(x, F, ch, n->g, n->b);
        return;
    }
#endif
    const int N = F * ch;
    const float inv_n = 1.0f / (float)N;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    int i = 0;
    for (; i + 4 <= N; i += 4) m0 += x[i], m1 += x[i + 1], m2 += x[i + 2], m3 += x[i + 3];
    for (; i < N; i++) m0 += x[i];
    const float mean = ((m0 + m1) + (m2 + m3)) * inv_n;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (i = 0; i + 4 <= N; i += 4) {
        const float d0 = x[i] - mean, d1 = x[i + 1] - mean, d2 = x[i + 2] - mean, d3 = x[i + 3] - mean;
        v0 += d0 * d0, v1 += d1 * d1, v2 += d2 * d2, v3 += d3 * d3;
    }
    for (; i < N; i++) {
        const float d = x[i] - mean;
        v0 += d * d;
    }
    const float inv = 1.0f / sqrtf(((v0 + v1) + (v2 + v3)) * inv_n + 1e-6f);
    if (ch <= 128) {
        float g_eff[128];
        for (int c = 0; c < ch; c++) g_eff[c] = inv * n->g[c];
        for (int f = 0; f < F; f++) {
            float *xf = x + (size_t)f * ch;
            for (int c = 0; c < ch; c++) xf[c] = (xf[c] - mean) * g_eff[c] + n->b[c];
        }
    } else {
        for (int f = 0; f < F; f++) {
            float *xf = x + (size_t)f * ch;
            for (int c = 0; c < ch; c++) xf[c] = (xf[c] - mean) * (inv * n->g[c]) + n->b[c];
        }
    }
#elif defined(SERCE_ARMV7_NEON)
    const int N = F * ch;
    const float mean = sum_f32(x, N) / (float)N;
    const float32x4_t vm = vdupq_n_f32(mean);
    float32x4_t vs = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= N; i += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(x + i), vm);
        vs = vmlaq_f32(vs, d, d);
    }
    const float32x2_t v2 = vadd_f32(vget_low_f32(vs), vget_high_f32(vs));
    float var = vget_lane_f32(vpadd_f32(v2, v2), 0);
    for (; i < N; i++) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / sqrtf(var / (float)N + 1e-6f);
    if (ch <= 128) {
        float g_eff[128];
        for (int c = 0; c < ch; c++) g_eff[c] = inv * n->g[c];
        for (int f = 0; f < F; f++) {
            float *xf = x + (size_t)f * ch;
            int c = 0;
            for (; c + 4 <= ch; c += 4)
                vst1q_f32(xf + c, vmlaq_f32(vld1q_f32(n->b + c), vsubq_f32(vld1q_f32(xf + c), vm), vld1q_f32(g_eff + c)));
            for (; c < ch; c++) xf[c] = (xf[c] - mean) * g_eff[c] + n->b[c];
        }
    } else {
        for (int f = 0; f < F; f++) {
            float *xf = x + (size_t)f * ch;
            for (int c = 0; c < ch; c++) xf[c] = (xf[c] - mean) * (inv * n->g[c]) + n->b[c];
        }
    }
#else
    const int N = F * ch;
    serce_vec_t ms = {0};
    int i = 0;
    for (; i + SERCE_VEC_W <= N; i += SERCE_VEC_W) ms += *(const serce_vec_t *)(x + i);
    float mean = hsum_vec(ms);
    for (; i < N; i++) mean += x[i];
    mean /= N;
    serce_vec_t vm;
    for (int k = 0; k < SERCE_VEC_W; k++) vm[k] = mean;
    serce_vec_t vs = {0};
    for (i = 0; i + SERCE_VEC_W <= N; i += SERCE_VEC_W) {
        const serce_vec_t d = *(const serce_vec_t *)(x + i) - vm;
        vs += d * d;
    }
    float var = hsum_vec(vs);
    for (; i < N; i++) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / sqrtf(var / N + 1e-6f);
    if (ch <= 128) {
        float g_eff[128];
        for (int c = 0; c < ch; c++) g_eff[c] = inv * n->g[c];
        for (int f = 0; f < F; f++) {
            float *xf = x + (size_t)f * ch;
            int c = 0;
            for (; c + SERCE_VEC_W <= ch; c += SERCE_VEC_W) {
                serce_vec_t *p = (serce_vec_t *)(xf + c);
                *p = (*p - vm) * *(const serce_vec_t *)(g_eff + c) + *(const serce_vec_t *)(n->b + c);
            }
            for (; c < ch; c++) xf[c] = (xf[c] - mean) * g_eff[c] + n->b[c];
        }
    } else {
        for (int f = 0; f < F; f++) {
            float *xf = x + (size_t)f * ch;
            for (int c = 0; c < ch; c++) xf[c] = (xf[c] - mean) * (inv * n->g[c]) + n->b[c];
        }
    }
#endif
}

enum {
    SERCE_REF_DW_BATCH = 4,
    SERCE_REF_CHUNK = 4,
    SERCE_REF_HALO = 6,
    SERCE_REF_RING = SERCE_REF_HALO + SERCE_REF_CHUNK,
    SERCE_REF_XENC_RING = 18 + SERCE_REF_CHUNK,
    SERCE_REF_SRC_RING = (SERCE_REF_CHUNK <= 7 ? 32 : 64),
    SERCE_REF_SRC_MASK = SERCE_REF_SRC_RING - 1
};

#ifdef SERCE_SCALAR_KERNEL
static inline void dw7_pixel_ch4_ptrs(const float *wc, const float *const *x_ptrs, int ch, int t, int f, int c,
                                      int s0, int s1, int j0, int j1, float *d, double *sum, double *sum_sq) {
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int s = s0; s < s1; s++) {
        const float *w = wc + (size_t)(s * 7 + j0) * 4;
        const float *v = x_ptrs[t + s - 3] + (size_t)(f + j0 - 3) * ch + c;
        for (int j = j0; j < j1; j++, w += 4, v += ch) {
            a0 += w[0] * v[0], a1 += w[1] * v[1], a2 += w[2] * v[2], a3 += w[3] * v[3];
        }
    }
    memcpy(d + (size_t)f * ch + c, (float[4]){a0, a1, a2, a3}, 4 * sizeof(float));
    *sum += (double)a0 + (double)a1 + (double)a2 + (double)a3;
    *sum_sq += (double)a0 * a0 + (double)a1 * a1 + (double)a2 * a2 + (double)a3 * a3;
}

static inline void strip_sum_sumsq(const float *d, int n, double *sum, double *sum_sq) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float v0 = d[i], v1 = d[i + 1], v2 = d[i + 2], v3 = d[i + 3];
        s0 += v0; s1 += v1; s2 += v2; s3 += v3;
        q0 += v0 * v0; q1 += v1 * v1; q2 += v2 * v2; q3 += v3 * v3;
    }
    for (; i < n; i++) {
        const float v = d[i];
        s0 += v;
        q0 += v * v;
    }
    *sum += (double)((s0 + s1) + (s2 + s3));
    *sum_sq += (double)((q0 + q1) + (q2 + q3));
}

/* Zero-copy f0-outer L2-tiled residual block over nb (<= 4) frames reading x_ptrs[0..W-1] directly (no x_flat). */
static void ref_block_batch_ptrs(const ref_block_t *b, const float *const *x_ptrs, int local_t0, int nb, int W, int F,
                                 float *const *y_ptrs, float *d_blk, float *x_flat) {
    (void)x_flat;
    const int ch = b->ch;
    const int N = F * ch;
    double sum[SERCE_REF_DW_BATCH] = {0}, sum_sq[SERCE_REF_DW_BATCH] = {0};
    if (F >= 7) {
        for (int f = 0; f < 3; f++) {
            for (int bi = 0; bi < nb; bi++) {
                const int t = local_t0 + bi;
                const int s0 = t < 3 ? 3 - t : 0, s1 = W - t + 3 < 7 ? W - t + 3 : 7;
                float *db = d_blk + (size_t)bi * N;
                for (int cc = 0; cc < ch; cc += 4)
                    dw7_pixel_ch4_ptrs(b->dw + (size_t)(cc / 4) * 49 * 4, x_ptrs, ch, t, f, cc, s0, s1, 3 - f, 7,
                                       db, &sum[bi], &sum_sq[bi]);
            }
        }
        int f0 = 3;
        for (; f0 < F - 3; f0 += 16) {
            const int fn = (F - 3) - f0 < 16 ? (F - 3) - f0 : 16;
            const int pairs = fn >> 1;
            const int x_base_off = (f0 - 3) * ch;
            for (int bi = 0; bi < nb; bi++) {
                const int t = local_t0 + bi;
                const int s0 = t < 3 ? 3 - t : 0, s1 = W - t + 3 < 7 ? W - t + 3 : 7;
                float *db = d_blk + (size_t)bi * N;
#if defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__)
                if (serce_vfp_vec && pairs > 0) {
                    const float *const *x_rows = x_ptrs + (t + s0 - 3);
                    for (int cc = 0; cc < ch; cc += 4) {
                        const float *wc = b->dw + (size_t)(cc / 4) * 49 * 4;
                        serce_dw7_strip2_vfpvec(wc + (size_t)s0 * 7 * 4, x_rows,
                                                (x_base_off + cc) * (int)sizeof(float), s1 - s0, pairs,
                                                ch * (int)sizeof(float), db + (size_t)f0 * ch + cc);
                    }
                    strip_sum_sumsq(db + (size_t)f0 * ch, (pairs << 1) * ch, &sum[bi], &sum_sq[bi]);
                    if (fn & 1) {
                        const int f_last = f0 + fn - 1;
                        for (int cc = 0; cc < ch; cc += 4)
                            dw7_pixel_ch4_ptrs(b->dw + (size_t)(cc / 4) * 49 * 4, x_ptrs, ch, t, f_last, cc, s0, s1,
                                               0, 7, db, &sum[bi], &sum_sq[bi]);
                    }
                } else
#else
                (void)pairs;
                (void)x_base_off;
#endif
                {
                    for (int f = f0; f < f0 + fn; f++)
                        for (int cc = 0; cc < ch; cc += 4)
                            dw7_pixel_ch4_ptrs(b->dw + (size_t)(cc / 4) * 49 * 4, x_ptrs, ch, t, f, cc, s0, s1,
                                               0, 7, db, &sum[bi], &sum_sq[bi]);
                }
            }
        }
        for (int f = F - 3; f < F; f++) {
            for (int bi = 0; bi < nb; bi++) {
                const int t = local_t0 + bi;
                const int s0 = t < 3 ? 3 - t : 0, s1 = W - t + 3 < 7 ? W - t + 3 : 7;
                float *db = d_blk + (size_t)bi * N;
                for (int cc = 0; cc < ch; cc += 4)
                    dw7_pixel_ch4_ptrs(b->dw + (size_t)(cc / 4) * 49 * 4, x_ptrs, ch, t, f, cc, s0, s1, 0,
                                       F - f + 3, db, &sum[bi], &sum_sq[bi]);
            }
        }
    } else {
        for (int bi = 0; bi < nb; bi++) {
            const int t = local_t0 + bi;
            const int s0 = t < 3 ? 3 - t : 0, s1 = W - t + 3 < 7 ? W - t + 3 : 7;
            float *db = d_blk + (size_t)bi * N;
            for (int f = 0; f < F; f++) {
                const int j0 = f < 3 ? 3 - f : 0, j1 = F - f + 3 < 7 ? F - f + 3 : 7;
                for (int cc = 0; cc < ch; cc += 4)
                    dw7_pixel_ch4_ptrs(b->dw + (size_t)(cc / 4) * 49 * 4, x_ptrs, ch, t, f, cc, s0, s1, j0, j1,
                                       db, &sum[bi], &sum_sq[bi]);
            }
        }
    }
    float g_eff[128];
    for (int bi = 0; bi < nb; bi++) {
        const double mean_d = sum[bi] / (double)N;
        double var_d = sum_sq[bi] / (double)N - mean_d * mean_d;
        if (var_d < 0.0) var_d = 0.0;
        const float mean = (float)mean_d;
        const float inv = 1.0f / sqrtf((float)var_d + 1e-6f);
        for (int c = 0; c < ch; c++) g_eff[c] = inv * b->norm.g[c];
        serce_ffn_gelu_gated(&b->up, &b->down, d_blk + (size_t)bi * N, x_ptrs[local_t0 + bi], b->gamma, mean,
                             g_eff, b->norm.b, F, y_ptrs[bi]);
    }
}
#elif defined(SERCE_ARMV7_NEON)
static inline __attribute__((always_inline)) void dw7_strip6_1f_neon(const float *restrict xp, int ch,
                                                                     const float *restrict wp, float32x4_t a[6]) {
    const float32x4_t w0 = vld1q_f32(wp + 0), w1 = vld1q_f32(wp + 4), w2 = vld1q_f32(wp + 8);
    const float32x4_t w3 = vld1q_f32(wp + 12), w4 = vld1q_f32(wp + 16), w5 = vld1q_f32(wp + 20), w6 = vld1q_f32(wp + 24);
    float32x4_t x;
    x = vld1q_f32(xp + 0 * ch);  a[0] = vmlaq_f32(a[0], x, w0);
    x = vld1q_f32(xp + 1 * ch);  a[0] = vmlaq_f32(a[0], x, w1); a[1] = vmlaq_f32(a[1], x, w0);
    x = vld1q_f32(xp + 2 * ch);  a[0] = vmlaq_f32(a[0], x, w2); a[1] = vmlaq_f32(a[1], x, w1); a[2] = vmlaq_f32(a[2], x, w0);
    x = vld1q_f32(xp + 3 * ch);  a[0] = vmlaq_f32(a[0], x, w3); a[1] = vmlaq_f32(a[1], x, w2); a[2] = vmlaq_f32(a[2], x, w1); a[3] = vmlaq_f32(a[3], x, w0);
    x = vld1q_f32(xp + 4 * ch);  a[0] = vmlaq_f32(a[0], x, w4); a[1] = vmlaq_f32(a[1], x, w3); a[2] = vmlaq_f32(a[2], x, w2); a[3] = vmlaq_f32(a[3], x, w1); a[4] = vmlaq_f32(a[4], x, w0);
    x = vld1q_f32(xp + 5 * ch);  a[0] = vmlaq_f32(a[0], x, w5); a[1] = vmlaq_f32(a[1], x, w4); a[2] = vmlaq_f32(a[2], x, w3); a[3] = vmlaq_f32(a[3], x, w2); a[4] = vmlaq_f32(a[4], x, w1); a[5] = vmlaq_f32(a[5], x, w0);
    x = vld1q_f32(xp + 6 * ch);  a[0] = vmlaq_f32(a[0], x, w6); a[1] = vmlaq_f32(a[1], x, w5); a[2] = vmlaq_f32(a[2], x, w4); a[3] = vmlaq_f32(a[3], x, w3); a[4] = vmlaq_f32(a[4], x, w2); a[5] = vmlaq_f32(a[5], x, w1);
    x = vld1q_f32(xp + 7 * ch);  a[1] = vmlaq_f32(a[1], x, w6); a[2] = vmlaq_f32(a[2], x, w5); a[3] = vmlaq_f32(a[3], x, w4); a[4] = vmlaq_f32(a[4], x, w3); a[5] = vmlaq_f32(a[5], x, w2);
    x = vld1q_f32(xp + 8 * ch);  a[2] = vmlaq_f32(a[2], x, w6); a[3] = vmlaq_f32(a[3], x, w5); a[4] = vmlaq_f32(a[4], x, w4); a[5] = vmlaq_f32(a[5], x, w3);
    x = vld1q_f32(xp + 9 * ch);  a[3] = vmlaq_f32(a[3], x, w6); a[4] = vmlaq_f32(a[4], x, w5); a[5] = vmlaq_f32(a[5], x, w4);
    x = vld1q_f32(xp + 10 * ch); a[4] = vmlaq_f32(a[4], x, w6); a[5] = vmlaq_f32(a[5], x, w5);
    x = vld1q_f32(xp + 11 * ch); a[5] = vmlaq_f32(a[5], x, w6);
}

static inline float ref_hsum_neon(float32x4_t v) {
    const float32x2_t v2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(v2, v2), 0);
}

static inline void dw7_pixel_t_neon(const ref_block_t *b, const float *const *x_ptrs, int local_t0, int nb, int ti0,
                                    int ti1, int F, int f, int j0, int j1, float *d_blk,
                                    double sum[SERCE_REF_DW_BATCH], double sum_sq[SERCE_REF_DW_BATCH]) {
    const int ch = b->ch;
    const size_t N = (size_t)F * ch;
    float px_d[SERCE_REF_DW_BATCH][128];
    for (int t_in = ti0; t_in < ti1; t_in++) {
        const int b_lo = t_in - 3 > local_t0 ? t_in - 3 - local_t0 : 0;
        const int b_hi = t_in + 3 < local_t0 + nb - 1 ? t_in + 3 - local_t0 : nb - 1;
        const float *x_pix = x_ptrs[t_in] + (size_t)(f + j0 - 3) * ch;
        for (int bi = b_lo; bi <= b_hi; bi++) {
            const int s = 3 + t_in - (local_t0 + bi);
            const int first_t = local_t0 + bi > 3 ? local_t0 + bi - 3 : 0;
            const float *ws = b->dw + (size_t)s * 7 * ch;
            float *pb = px_d[bi];
            if (t_in == first_t) {
                for (int cc = 0; cc < ch; cc += 4, ws += 28) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    const float *xp = x_pix + cc;
                    for (int j = j0; j < j1; j++, xp += ch) acc = vmlaq_f32(acc, vld1q_f32(xp), vld1q_f32(ws + j * 4));
                    vst1q_f32(pb + cc, acc);
                }
            } else {
                for (int cc = 0; cc < ch; cc += 4, ws += 28) {
                    float32x4_t acc = vld1q_f32(pb + cc);
                    const float *xp = x_pix + cc;
                    for (int j = j0; j < j1; j++, xp += ch) acc = vmlaq_f32(acc, vld1q_f32(xp), vld1q_f32(ws + j * 4));
                    vst1q_f32(pb + cc, acc);
                }
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        const float *pb = px_d[bi];
        float *dp = d_blk + (size_t)bi * N + (size_t)f * ch;
        float32x4_t sv = vdupq_n_f32(0.0f), qv = sv;
        for (int cc = 0; cc < ch; cc += 4) {
            const float32x4_t v = vld1q_f32(pb + cc);
            vst1q_f32(dp + cc, v);
            sv = vaddq_f32(sv, v);
            qv = vmlaq_f32(qv, v, v);
        }
        sum[bi] += (double)ref_hsum_neon(sv);
        sum_sq[bi] += (double)ref_hsum_neon(qv);
    }
}

/* Zero-copy multi-frame residual block over nb (<= 4) frames reading x_ptrs[0..W-1] and writing y_ptrs[0..nb-1]. */
static void ref_block_batch_ptrs(const ref_block_t *b, const float *const *x_ptrs, int local_t0, int nb, int W, int F,
                                 float *const *y_ptrs, float *d_blk, float *x_flat) {
    (void)x_flat;
    const int ch = b->ch;
    const int N = F * ch;
    const int ti0 = local_t0 > 3 ? local_t0 - 3 : 0;
    const int ti1 = local_t0 + nb + 2 < W ? local_t0 + nb + 3 : W;
    double sum[SERCE_REF_DW_BATCH] = {0}, sum_sq[SERCE_REF_DW_BATCH] = {0};
    if (ch >= 4 && ch <= 128 && (ch & 3) == 0) {
        if (F >= 7) {
            for (int f = 0; f < 3; f++)
                dw7_pixel_t_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, 3 - f, 7, d_blk, sum, sum_sq);
            float tile_d[SERCE_REF_DW_BATCH][6 * 128];
            int f0 = 3;
            for (; f0 + 6 <= F - 3; f0 += 6) {
                const size_t xoff = (size_t)(f0 - 3) * ch;
                const size_t doff = (size_t)f0 * ch;
                for (int t_in = ti0; t_in < ti1; t_in++) {
                    const int b_lo = t_in - 3 > local_t0 ? t_in - 3 - local_t0 : 0;
                    const int b_hi = t_in + 3 < local_t0 + nb - 1 ? t_in + 3 - local_t0 : nb - 1;
                    const float *x_strip = x_ptrs[t_in] + xoff;
                    for (int bi = b_lo; bi <= b_hi; bi++) {
                        const int s = 3 + t_in - (local_t0 + bi);
                        const int first_t = local_t0 + bi > 3 ? local_t0 + bi - 3 : 0;
                        const float *ws = b->dw + (size_t)s * 7 * ch;
                        float *tb = tile_d[bi];
                        if (t_in == first_t) {
                            for (int cc = 0; cc < ch; cc += 4, ws += 28, tb += 24) {
                                float32x4_t a[6] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                                    vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                                dw7_strip6_1f_neon(x_strip + cc, ch, ws, a);
                                for (int k = 0; k < 6; k++) vst1q_f32(tb + k * 4, a[k]);
                            }
                        } else {
                            for (int cc = 0; cc < ch; cc += 4, ws += 28, tb += 24) {
                                float32x4_t a[6];
                                for (int k = 0; k < 6; k++) a[k] = vld1q_f32(tb + k * 4);
                                dw7_strip6_1f_neon(x_strip + cc, ch, ws, a);
                                for (int k = 0; k < 6; k++) vst1q_f32(tb + k * 4, a[k]);
                            }
                        }
                    }
                }
                for (int bi = 0; bi < nb; bi++) {
                    const float *tb = tile_d[bi];
                    float *dp = d_blk + (size_t)bi * N + doff;
                    float32x4_t sv = vdupq_n_f32(0.0f), qv = sv;
                    for (int cc = 0; cc < ch; cc += 4, tb += 24) {
                        for (int k = 0; k < 6; k++) {
                            const float32x4_t v = vld1q_f32(tb + k * 4);
                            vst1q_f32(dp + (size_t)k * ch + cc, v);
                            sv = vaddq_f32(sv, v);
                            qv = vmlaq_f32(qv, v, v);
                        }
                    }
                    sum[bi] += (double)ref_hsum_neon(sv);
                    sum_sq[bi] += (double)ref_hsum_neon(qv);
                }
            }
            for (; f0 < F - 3; f0++)
                dw7_pixel_t_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f0, 0, 7, d_blk, sum, sum_sq);
            for (int f = F - 3; f < F; f++)
                dw7_pixel_t_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, 0, F - f + 3, d_blk, sum, sum_sq);
        } else {
            for (int f = 0; f < F; f++) {
                const int j0 = f < 3 ? 3 - f : 0, j1 = F - f + 3 < 7 ? F - f + 3 : 7;
                dw7_pixel_t_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, j0, j1, d_blk, sum, sum_sq);
            }
        }
    } else {
        for (int bi = 0; bi < nb; bi++) {
            const int t = local_t0 + bi;
            const int s0 = t < 3 ? 3 - t : 0, s1 = W - t + 3 < 7 ? W - t + 3 : 7;
            float *db = d_blk + (size_t)bi * N;
            for (int f = 0; f < F; f++) {
                const int j0 = f < 3 ? 3 - f : 0, j1 = F - f + 3 < 7 ? F - f + 3 : 7;
                float *df = db + (size_t)f * ch;
                memset(df, 0, sizeof(float) * (size_t)ch);
                for (int s = s0; s < s1; s++)
                    for (int j = j0; j < j1; j++) {
                        const float *wp = b->dw + (size_t)(s * 7 + j) * ch;
                        const float *vp = x_ptrs[t + s - 3] + (size_t)(f + j - 3) * ch;
                        for (int c = 0; c < ch; c++) df[c] += wp[c] * vp[c];
                    }
                for (int c = 0; c < ch; c++) {
                    const double v = (double)df[c];
                    sum[bi] += v;
                    sum_sq[bi] += v * v;
                }
            }
        }
    }
    float g_eff[128];
    for (int bi = 0; bi < nb; bi++) {
        const double mean_d = sum[bi] / (double)N;
        double var_d = sum_sq[bi] / (double)N - mean_d * mean_d;
        if (var_d < 0.0) var_d = 0.0;
        const float mean = (float)mean_d;
        const float inv = 1.0f / sqrtf((float)var_d + 1e-6f);
        for (int c = 0; c < ch; c++) g_eff[c] = inv * b->norm.g[c];
        serce_ffn_gelu_gated(&b->up, &b->down, d_blk + (size_t)bi * N, x_ptrs[local_t0 + bi], b->gamma, mean,
                             g_eff, b->norm.b, F, y_ptrs[bi]);
    }
}
#else
static inline __attribute__((always_inline)) void dw7_strip6_1f_vec(const float *restrict xp, int ch,
                                                                    const float *restrict wp, serce_vec_t a[6]) {
    const serce_vec_t w0 = *(const serce_vec_t *)(wp + 0 * SERCE_VEC_W);
    const serce_vec_t w1 = *(const serce_vec_t *)(wp + 1 * SERCE_VEC_W);
    const serce_vec_t w2 = *(const serce_vec_t *)(wp + 2 * SERCE_VEC_W);
    const serce_vec_t w3 = *(const serce_vec_t *)(wp + 3 * SERCE_VEC_W);
    const serce_vec_t w4 = *(const serce_vec_t *)(wp + 4 * SERCE_VEC_W);
    const serce_vec_t w5 = *(const serce_vec_t *)(wp + 5 * SERCE_VEC_W);
    const serce_vec_t w6 = *(const serce_vec_t *)(wp + 6 * SERCE_VEC_W);
    serce_vec_t x;
    x = *(const serce_vec_t *)(xp + 0 * ch);  a[0] += x * w0;
    x = *(const serce_vec_t *)(xp + 1 * ch);  a[0] += x * w1; a[1] += x * w0;
    x = *(const serce_vec_t *)(xp + 2 * ch);  a[0] += x * w2; a[1] += x * w1; a[2] += x * w0;
    x = *(const serce_vec_t *)(xp + 3 * ch);  a[0] += x * w3; a[1] += x * w2; a[2] += x * w1; a[3] += x * w0;
    x = *(const serce_vec_t *)(xp + 4 * ch);  a[0] += x * w4; a[1] += x * w3; a[2] += x * w2; a[3] += x * w1; a[4] += x * w0;
    x = *(const serce_vec_t *)(xp + 5 * ch);  a[0] += x * w5; a[1] += x * w4; a[2] += x * w3; a[3] += x * w2; a[4] += x * w1; a[5] += x * w0;
    x = *(const serce_vec_t *)(xp + 6 * ch);  a[0] += x * w6; a[1] += x * w5; a[2] += x * w4; a[3] += x * w3; a[4] += x * w2; a[5] += x * w1;
    x = *(const serce_vec_t *)(xp + 7 * ch);  a[1] += x * w6; a[2] += x * w5; a[3] += x * w4; a[4] += x * w3; a[5] += x * w2;
    x = *(const serce_vec_t *)(xp + 8 * ch);  a[2] += x * w6; a[3] += x * w5; a[4] += x * w4; a[5] += x * w3;
    x = *(const serce_vec_t *)(xp + 9 * ch);  a[3] += x * w6; a[4] += x * w5; a[5] += x * w4;
    x = *(const serce_vec_t *)(xp + 10 * ch); a[4] += x * w6; a[5] += x * w5;
    x = *(const serce_vec_t *)(xp + 11 * ch); a[5] += x * w6;
}

static inline void dw7_pixel_t_vec(const ref_block_t *b, const float *const *x_ptrs, int local_t0, int nb, int ti0,
                                   int ti1, int F, int f, int j0, int j1, float *d_blk,
                                   double sum[SERCE_REF_DW_BATCH], double sum_sq[SERCE_REF_DW_BATCH]) {
    const int ch = b->ch;
    const size_t N = (size_t)F * ch;
    float px_d[SERCE_REF_DW_BATCH][128];
    for (int t_in = ti0; t_in < ti1; t_in++) {
        const int b_lo = t_in - 3 > local_t0 ? t_in - 3 - local_t0 : 0;
        const int b_hi = t_in + 3 < local_t0 + nb - 1 ? t_in + 3 - local_t0 : nb - 1;
        const float *x_pix = x_ptrs[t_in] + (size_t)(f + j0 - 3) * ch;
        for (int bi = b_lo; bi <= b_hi; bi++) {
            const int s = 3 + t_in - (local_t0 + bi);
            const int first_t = local_t0 + bi > 3 ? local_t0 + bi - 3 : 0;
            const float *ws = b->dw + (size_t)s * 7 * ch;
            float *pb = px_d[bi];
            if (t_in == first_t) {
                for (int cc = 0; cc < ch; cc += SERCE_VEC_W, ws += 7 * SERCE_VEC_W) {
                    serce_vec_t acc = {0};
                    const float *xp = x_pix + cc;
                    for (int j = j0; j < j1; j++, xp += ch)
                        acc += *(const serce_vec_t *)xp * *(const serce_vec_t *)(ws + j * SERCE_VEC_W);
                    *(serce_vec_t *)(pb + cc) = acc;
                }
            } else {
                for (int cc = 0; cc < ch; cc += SERCE_VEC_W, ws += 7 * SERCE_VEC_W) {
                    serce_vec_t acc = *(const serce_vec_t *)(pb + cc);
                    const float *xp = x_pix + cc;
                    for (int j = j0; j < j1; j++, xp += ch)
                        acc += *(const serce_vec_t *)xp * *(const serce_vec_t *)(ws + j * SERCE_VEC_W);
                    *(serce_vec_t *)(pb + cc) = acc;
                }
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        const float *pb = px_d[bi];
        float *dp = d_blk + (size_t)bi * N + (size_t)f * ch;
        serce_vec_t sv = {0}, qv = {0};
        for (int cc = 0; cc < ch; cc += SERCE_VEC_W) {
            const serce_vec_t v = *(const serce_vec_t *)(pb + cc);
            *(serce_vec_t *)(dp + cc) = v;
            sv += v;
            qv += v * v;
        }
        sum[bi] += (double)hsum_vec(sv);
        sum_sq[bi] += (double)hsum_vec(qv);
    }
}

/* Zero-copy multi-frame residual block over nb (<= 4) frames reading x_ptrs[0..W-1] and writing y_ptrs[0..nb-1]. */
static void ref_block_batch_ptrs(const ref_block_t *b, const float *const *x_ptrs, int local_t0, int nb, int W, int F,
                                 float *const *y_ptrs, float *d_blk, float *x_flat) {
    (void)x_flat;
    const int ch = b->ch;
    const int N = F * ch;
    const int ti0 = local_t0 > 3 ? local_t0 - 3 : 0;
    const int ti1 = local_t0 + nb + 2 < W ? local_t0 + nb + 3 : W;
    double sum[SERCE_REF_DW_BATCH] = {0}, sum_sq[SERCE_REF_DW_BATCH] = {0};
    if (ch >= SERCE_VEC_W && ch <= 128 && (ch % SERCE_VEC_W) == 0) {
        if (F >= 7) {
            for (int f = 0; f < 3; f++)
                dw7_pixel_t_vec(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, 3 - f, 7, d_blk, sum, sum_sq);
            float tile_d[SERCE_REF_DW_BATCH][6 * 128];
            int f0 = 3;
            for (; f0 + 6 <= F - 3; f0 += 6) {
                const size_t xoff = (size_t)(f0 - 3) * ch;
                const size_t doff = (size_t)f0 * ch;
                for (int t_in = ti0; t_in < ti1; t_in++) {
                    const int b_lo = t_in - 3 > local_t0 ? t_in - 3 - local_t0 : 0;
                    const int b_hi = t_in + 3 < local_t0 + nb - 1 ? t_in + 3 - local_t0 : nb - 1;
                    const float *x_strip = x_ptrs[t_in] + xoff;
                    for (int bi = b_lo; bi <= b_hi; bi++) {
                        const int s = 3 + t_in - (local_t0 + bi);
                        const int first_t = local_t0 + bi > 3 ? local_t0 + bi - 3 : 0;
                        const float *ws = b->dw + (size_t)s * 7 * ch;
                        float *tb = tile_d[bi];
                        if (t_in == first_t) {
                            for (int cc = 0; cc < ch; cc += SERCE_VEC_W, ws += 7 * SERCE_VEC_W, tb += 6 * SERCE_VEC_W) {
                                serce_vec_t a[6] = {0};
                                dw7_strip6_1f_vec(x_strip + cc, ch, ws, a);
                                *(serce_vec_t *)(tb + 0 * SERCE_VEC_W) = a[0];
                                *(serce_vec_t *)(tb + 1 * SERCE_VEC_W) = a[1];
                                *(serce_vec_t *)(tb + 2 * SERCE_VEC_W) = a[2];
                                *(serce_vec_t *)(tb + 3 * SERCE_VEC_W) = a[3];
                                *(serce_vec_t *)(tb + 4 * SERCE_VEC_W) = a[4];
                                *(serce_vec_t *)(tb + 5 * SERCE_VEC_W) = a[5];
                            }
                        } else {
                            for (int cc = 0; cc < ch; cc += SERCE_VEC_W, ws += 7 * SERCE_VEC_W, tb += 6 * SERCE_VEC_W) {
                                serce_vec_t a[6] = {
                                    *(const serce_vec_t *)(tb + 0 * SERCE_VEC_W),
                                    *(const serce_vec_t *)(tb + 1 * SERCE_VEC_W),
                                    *(const serce_vec_t *)(tb + 2 * SERCE_VEC_W),
                                    *(const serce_vec_t *)(tb + 3 * SERCE_VEC_W),
                                    *(const serce_vec_t *)(tb + 4 * SERCE_VEC_W),
                                    *(const serce_vec_t *)(tb + 5 * SERCE_VEC_W)
                                };
                                dw7_strip6_1f_vec(x_strip + cc, ch, ws, a);
                                *(serce_vec_t *)(tb + 0 * SERCE_VEC_W) = a[0];
                                *(serce_vec_t *)(tb + 1 * SERCE_VEC_W) = a[1];
                                *(serce_vec_t *)(tb + 2 * SERCE_VEC_W) = a[2];
                                *(serce_vec_t *)(tb + 3 * SERCE_VEC_W) = a[3];
                                *(serce_vec_t *)(tb + 4 * SERCE_VEC_W) = a[4];
                                *(serce_vec_t *)(tb + 5 * SERCE_VEC_W) = a[5];
                            }
                        }
                    }
                }
                for (int bi = 0; bi < nb; bi++) {
                    const float *tb = tile_d[bi];
                    float *dp = d_blk + (size_t)bi * N + doff;
                    serce_vec_t sv = {0}, qv = {0};
                    for (int cc = 0; cc < ch; cc += SERCE_VEC_W, tb += 6 * SERCE_VEC_W) {
                        const serce_vec_t v0 = *(const serce_vec_t *)(tb + 0 * SERCE_VEC_W);
                        const serce_vec_t v1 = *(const serce_vec_t *)(tb + 1 * SERCE_VEC_W);
                        const serce_vec_t v2 = *(const serce_vec_t *)(tb + 2 * SERCE_VEC_W);
                        const serce_vec_t v3 = *(const serce_vec_t *)(tb + 3 * SERCE_VEC_W);
                        const serce_vec_t v4 = *(const serce_vec_t *)(tb + 4 * SERCE_VEC_W);
                        const serce_vec_t v5 = *(const serce_vec_t *)(tb + 5 * SERCE_VEC_W);
                        *(serce_vec_t *)(dp + 0 * ch + cc) = v0;
                        *(serce_vec_t *)(dp + 1 * ch + cc) = v1;
                        *(serce_vec_t *)(dp + 2 * ch + cc) = v2;
                        *(serce_vec_t *)(dp + 3 * ch + cc) = v3;
                        *(serce_vec_t *)(dp + 4 * ch + cc) = v4;
                        *(serce_vec_t *)(dp + 5 * ch + cc) = v5;
                        sv += (v0 + v1) + (v2 + v3) + (v4 + v5);
                        qv += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3) + (v4 * v4 + v5 * v5);
                    }
                    sum[bi] += (double)hsum_vec(sv);
                    sum_sq[bi] += (double)hsum_vec(qv);
                }
            }
            for (; f0 < F - 3; f0++)
                dw7_pixel_t_vec(b, x_ptrs, local_t0, nb, ti0, ti1, F, f0, 0, 7, d_blk, sum, sum_sq);
            for (int f = F - 3; f < F; f++)
                dw7_pixel_t_vec(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, 0, F - f + 3, d_blk, sum, sum_sq);
        } else {
            for (int f = 0; f < F; f++) {
                const int j0 = f < 3 ? 3 - f : 0, j1 = F - f + 3 < 7 ? F - f + 3 : 7;
                dw7_pixel_t_vec(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, j0, j1, d_blk, sum, sum_sq);
            }
        }
    } else {
        for (int bi = 0; bi < nb; bi++) {
            const int t = local_t0 + bi;
            const int s0 = t < 3 ? 3 - t : 0, s1 = W - t + 3 < 7 ? W - t + 3 : 7;
            float *db = d_blk + (size_t)bi * N;
            for (int f = 0; f < F; f++) {
                const int j0 = f < 3 ? 3 - f : 0, j1 = F - f + 3 < 7 ? F - f + 3 : 7;
                float *df = db + (size_t)f * ch;
                memset(df, 0, sizeof(float) * (size_t)ch);
                for (int s = s0; s < s1; s++)
                    for (int j = j0; j < j1; j++) {
                        const float *wp = b->dw + (size_t)(s * 7 + j) * ch;
                        const float *vp = x_ptrs[t + s - 3] + (size_t)(f + j - 3) * ch;
                        for (int c = 0; c < ch; c++) df[c] += wp[c] * vp[c];
                    }
                for (int c = 0; c < ch; c++) {
                    const double v = (double)df[c];
                    sum[bi] += v;
                    sum_sq[bi] += v * v;
                }
            }
        }
    }
    float g_eff[128];
    for (int bi = 0; bi < nb; bi++) {
        const double mean_d = sum[bi] / (double)N;
        double var_d = sum_sq[bi] / (double)N - mean_d * mean_d;
        if (var_d < 0.0) var_d = 0.0;
        const float mean = (float)mean_d;
        const float inv = 1.0f / sqrtf((float)var_d + 1e-6f);
        for (int c = 0; c < ch; c++) g_eff[c] = inv * b->norm.g[c];
        serce_ffn_gelu_gated(&b->up, &b->down, d_blk + (size_t)bi * N, x_ptrs[local_t0 + bi], b->gamma, mean,
                             g_eff, b->norm.b, F, y_ptrs[bi]);
    }
}
#endif

typedef struct {
    int n_in, n_out;
} ref_ring_st_t;

static inline int ref_ring_avail(const ref_ring_st_t *st, int n_new, int F_total) {
    if (st->n_in == F_total && st->n_out == F_total) return 0;
    const int n_tot = st->n_in + n_new;
    const int t_last = n_tot < F_total ? n_tot - 4 : F_total - 1;
    const int n_avail = t_last >= st->n_out ? t_last - st->n_out + 1 : 0;
    return n_avail > SERCE_REF_CHUNK ? SERCE_REF_CHUNK : n_avail;
}

static void ref_ring_emit_batch(const ref_block_t *b, const float *in_ring, int t0, int nb, int F_total, int F_freq,
                                float *out_ring, int out_cap, float *d_blk, float *x_flat) {
    const size_t stride = (size_t)F_freq * b->ch;
    const int ti0 = t0 > 3 ? t0 - 3 : 0;
    const int ti1 = t0 + nb + 2 < F_total ? t0 + nb + 3 : F_total;
    const int W = ti1 - ti0;
    const float *x_ptrs[SERCE_REF_HALO + SERCE_REF_DW_BATCH];
    float *y_ptrs[SERCE_REF_DW_BATCH];
    for (int u = 0; u < W; u++) x_ptrs[u] = in_ring + (size_t)((ti0 + u) % SERCE_REF_RING) * stride;
    for (int bi = 0; bi < nb; bi++)
        y_ptrs[bi] = out_cap > 0 ? out_ring + (size_t)((t0 + bi) % out_cap) * stride : out_ring + (size_t)bi * stride;
    ref_block_batch_ptrs(b, x_ptrs, t0 - ti0, nb, W, F_freq, y_ptrs, d_blk, x_flat);
}

/* Zero-copy ring step for one 7x7 residual block. Caller wrote n_new (<= CHUNK) frames into in_ring.
 * Drains up to CHUNK output frames in DW_BATCH micro-batches keeping d_blk hot in L2. */
static int ref_ring_step(ref_ring_st_t *st, const ref_block_t *b, const float *in_ring, int n_new, int F_total,
                         int F_freq, float *out_ring, int out_cap, float *d_blk, float *x_flat) {
    const int n_emit = ref_ring_avail(st, n_new, F_total);
    for (int done = 0; done < n_emit; done += SERCE_REF_DW_BATCH) {
        const int nb = n_emit - done < SERCE_REF_DW_BATCH ? n_emit - done : SERCE_REF_DW_BATCH;
        ref_ring_emit_batch(b, in_ring, st->n_out + done, nb, F_total, F_freq, out_ring, out_cap, d_blk, x_flat);
    }
    st->n_in += n_new;
    st->n_out += n_emit;
    return n_emit;
}

#if defined(SERCE_ARMV7_NEON)
static inline void serce_f32_to_bf16_neon(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint32x4_t v0 = vreinterpretq_u32_f32(vld1q_f32(src + i));
        const uint32x4_t v1 = vreinterpretq_u32_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vcombine_u16(vrshrn_n_u32(v0, 16), vrshrn_n_u32(v1, 16)));
    }
    for (; i < n; i++) dst[i] = serce_f32_to_bf16_scalar(src[i]);
}

static inline void serce_bf16_to_f32_neon(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t b = vld1q_u16(src + i);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)));
    }
    for (; i < n; i++) dst[i] = serce_bf16_to_f32_scalar(src[i]);
}

static inline __attribute__((always_inline)) void dw7_strip6_1f_bf16_neon(const uint16_t *restrict xp, int ch,
                                                                          const float *restrict wp, float32x4_t a[6]) {
    const float32x4_t w0 = vld1q_f32(wp + 0), w1 = vld1q_f32(wp + 4), w2 = vld1q_f32(wp + 8);
    const float32x4_t w3 = vld1q_f32(wp + 12), w4 = vld1q_f32(wp + 16), w5 = vld1q_f32(wp + 20), w6 = vld1q_f32(wp + 24);
    float32x4_t x;
#define LD_BF16(off) vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(xp + (off) * ch), 16))
    x = LD_BF16(0);  a[0] = vmlaq_f32(a[0], x, w0);
    x = LD_BF16(1);  a[0] = vmlaq_f32(a[0], x, w1); a[1] = vmlaq_f32(a[1], x, w0);
    x = LD_BF16(2);  a[0] = vmlaq_f32(a[0], x, w2); a[1] = vmlaq_f32(a[1], x, w1); a[2] = vmlaq_f32(a[2], x, w0);
    x = LD_BF16(3);  a[0] = vmlaq_f32(a[0], x, w3); a[1] = vmlaq_f32(a[1], x, w2); a[2] = vmlaq_f32(a[2], x, w1); a[3] = vmlaq_f32(a[3], x, w0);
    x = LD_BF16(4);  a[0] = vmlaq_f32(a[0], x, w4); a[1] = vmlaq_f32(a[1], x, w3); a[2] = vmlaq_f32(a[2], x, w2); a[3] = vmlaq_f32(a[3], x, w1); a[4] = vmlaq_f32(a[4], x, w0);
    x = LD_BF16(5);  a[0] = vmlaq_f32(a[0], x, w5); a[1] = vmlaq_f32(a[1], x, w4); a[2] = vmlaq_f32(a[2], x, w3); a[3] = vmlaq_f32(a[3], x, w2); a[4] = vmlaq_f32(a[4], x, w1); a[5] = vmlaq_f32(a[5], x, w0);
    x = LD_BF16(6);  a[0] = vmlaq_f32(a[0], x, w6); a[1] = vmlaq_f32(a[1], x, w5); a[2] = vmlaq_f32(a[2], x, w4); a[3] = vmlaq_f32(a[3], x, w3); a[4] = vmlaq_f32(a[4], x, w2); a[5] = vmlaq_f32(a[5], x, w1);
    x = LD_BF16(7);  a[1] = vmlaq_f32(a[1], x, w6); a[2] = vmlaq_f32(a[2], x, w5); a[3] = vmlaq_f32(a[3], x, w4); a[4] = vmlaq_f32(a[4], x, w3); a[5] = vmlaq_f32(a[5], x, w2);
    x = LD_BF16(8);  a[2] = vmlaq_f32(a[2], x, w6); a[3] = vmlaq_f32(a[3], x, w5); a[4] = vmlaq_f32(a[4], x, w4); a[5] = vmlaq_f32(a[5], x, w3);
    x = LD_BF16(9);  a[3] = vmlaq_f32(a[3], x, w6); a[4] = vmlaq_f32(a[4], x, w5); a[5] = vmlaq_f32(a[5], x, w4);
    x = LD_BF16(10); a[4] = vmlaq_f32(a[4], x, w6); a[5] = vmlaq_f32(a[5], x, w5);
    x = LD_BF16(11); a[5] = vmlaq_f32(a[5], x, w6);
#undef LD_BF16
}

static inline void dw7_pixel_t_bf16_neon(const ref_block_t *b, const uint16_t *const *x_ptrs, int local_t0, int nb,
                                         int ti0, int ti1, int F, int f, int j0, int j1, uint16_t *d_blk,
                                         double sum[SERCE_REF_DW_BATCH], double sum_sq[SERCE_REF_DW_BATCH]) {
    const int ch = b->ch;
    const size_t N = (size_t)F * ch;
    float px_d[SERCE_REF_DW_BATCH][128];
    for (int t_in = ti0; t_in < ti1; t_in++) {
        const int b_lo = t_in - 3 > local_t0 ? t_in - 3 - local_t0 : 0;
        const int b_hi = t_in + 3 < local_t0 + nb - 1 ? t_in + 3 - local_t0 : nb - 1;
        const uint16_t *x_pix = x_ptrs[t_in] + (size_t)(f + j0 - 3) * ch;
        for (int bi = b_lo; bi <= b_hi; bi++) {
            const int s = 3 + t_in - (local_t0 + bi);
            const int first_t = local_t0 + bi > 3 ? local_t0 + bi - 3 : 0;
            const float *ws = b->dw + (size_t)s * 7 * ch;
            float *pb = px_d[bi];
            if (t_in == first_t) {
                for (int cc = 0; cc < ch; cc += 4, ws += 28) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    const uint16_t *xp = x_pix + cc;
                    for (int j = j0; j < j1; j++, xp += ch)
                        acc = vmlaq_f32(acc, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(xp), 16)), vld1q_f32(ws + j * 4));
                    vst1q_f32(pb + cc, acc);
                }
            } else {
                for (int cc = 0; cc < ch; cc += 4, ws += 28) {
                    float32x4_t acc = vld1q_f32(pb + cc);
                    const uint16_t *xp = x_pix + cc;
                    for (int j = j0; j < j1; j++, xp += ch)
                        acc = vmlaq_f32(acc, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(xp), 16)), vld1q_f32(ws + j * 4));
                    vst1q_f32(pb + cc, acc);
                }
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        const float *pb = px_d[bi];
        uint16_t *dp = d_blk + (size_t)bi * N + (size_t)f * ch;
        float32x4_t sv = vdupq_n_f32(0.0f), qv = sv;
        for (int cc = 0; cc < ch; cc += 4) {
            const float32x4_t v = vld1q_f32(pb + cc);
            vst1_u16(dp + cc, vrshrn_n_u32(vreinterpretq_u32_f32(v), 16));
            sv = vaddq_f32(sv, v);
            qv = vmlaq_f32(qv, v, v);
        }
        sum[bi] += (double)ref_hsum_neon(sv);
        sum_sq[bi] += (double)ref_hsum_neon(qv);
    }
}

static void ref_block_batch_bf16_neon(const ref_block_t *b, const uint16_t *const *x_ptrs, int local_t0, int nb, int W,
                                      int F, uint16_t *const *y_ptrs, uint16_t *d_blk) {
    const int ch = b->ch;
    const int N = F * ch;
    const int ti0 = local_t0 > 3 ? local_t0 - 3 : 0;
    const int ti1 = local_t0 + nb + 2 < W ? local_t0 + nb + 3 : W;
    double sum[SERCE_REF_DW_BATCH] = {0}, sum_sq[SERCE_REF_DW_BATCH] = {0};
    if (F >= 7) {
        for (int f = 0; f < 3; f++)
            dw7_pixel_t_bf16_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, 3 - f, 7, d_blk, sum, sum_sq);
        float tile_d[SERCE_REF_DW_BATCH][6 * 128];
        int f0 = 3;
        for (; f0 + 6 <= F - 3; f0 += 6) {
            const size_t xoff = (size_t)(f0 - 3) * ch;
            const size_t doff = (size_t)f0 * ch;
            for (int t_in = ti0; t_in < ti1; t_in++) {
                const int b_lo = t_in - 3 > local_t0 ? t_in - 3 - local_t0 : 0;
                const int b_hi = t_in + 3 < local_t0 + nb - 1 ? t_in + 3 - local_t0 : nb - 1;
                const uint16_t *x_strip = x_ptrs[t_in] + xoff;
                for (int bi = b_lo; bi <= b_hi; bi++) {
                    const int s = 3 + t_in - (local_t0 + bi);
                    const int first_t = local_t0 + bi > 3 ? local_t0 + bi - 3 : 0;
                    const float *ws = b->dw + (size_t)s * 7 * ch;
                    float *tb = tile_d[bi];
                    if (t_in == first_t) {
                        for (int cc = 0; cc < ch; cc += 4, ws += 28, tb += 24) {
                            float32x4_t a[6] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                                vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                            dw7_strip6_1f_bf16_neon(x_strip + cc, ch, ws, a);
                            for (int k = 0; k < 6; k++) vst1q_f32(tb + k * 4, a[k]);
                        }
                    } else {
                        for (int cc = 0; cc < ch; cc += 4, ws += 28, tb += 24) {
                            float32x4_t a[6];
                            for (int k = 0; k < 6; k++) a[k] = vld1q_f32(tb + k * 4);
                            dw7_strip6_1f_bf16_neon(x_strip + cc, ch, ws, a);
                            for (int k = 0; k < 6; k++) vst1q_f32(tb + k * 4, a[k]);
                        }
                    }
                }
            }
            for (int bi = 0; bi < nb; bi++) {
                const float *tb = tile_d[bi];
                uint16_t *dp = d_blk + (size_t)bi * N + doff;
                float32x4_t sv = vdupq_n_f32(0.0f), qv = sv;
                for (int cc = 0; cc < ch; cc += 4, tb += 24) {
                    for (int k = 0; k < 6; k++) {
                        const float32x4_t v = vld1q_f32(tb + k * 4);
                        vst1_u16(dp + (size_t)k * ch + cc, vrshrn_n_u32(vreinterpretq_u32_f32(v), 16));
                        sv = vaddq_f32(sv, v);
                        qv = vmlaq_f32(qv, v, v);
                    }
                }
                sum[bi] += (double)ref_hsum_neon(sv);
                sum_sq[bi] += (double)ref_hsum_neon(qv);
            }
        }
        for (; f0 < F - 3; f0++)
            dw7_pixel_t_bf16_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f0, 0, 7, d_blk, sum, sum_sq);
        for (int f = F - 3; f < F; f++)
            dw7_pixel_t_bf16_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, 0, F - f + 3, d_blk, sum, sum_sq);
    } else {
        for (int f = 0; f < F; f++) {
            const int j0 = f < 3 ? 3 - f : 0, j1 = F - f + 3 < 7 ? F - f + 3 : 7;
            dw7_pixel_t_bf16_neon(b, x_ptrs, local_t0, nb, ti0, ti1, F, f, j0, j1, d_blk, sum, sum_sq);
        }
    }
    float g_eff[128];
    for (int bi = 0; bi < nb; bi++) {
        const double mean_d = sum[bi] / (double)N;
        double var_d = sum_sq[bi] / (double)N - mean_d * mean_d;
        if (var_d < 0.0) var_d = 0.0;
        const float mean = (float)mean_d;
        const float inv = 1.0f / sqrtf((float)var_d + 1e-6f);
        for (int c = 0; c < ch; c++) g_eff[c] = inv * b->norm.g[c];
        serce_ffn_gelu_gated_bf16_neon(&b->up, &b->down, d_blk + (size_t)bi * N, x_ptrs[local_t0 + bi], b->gamma, mean,
                                       g_eff, b->norm.b, F, y_ptrs[bi]);
    }
}

static void ref_ring_emit_batch_bf16(const ref_block_t *b, const uint16_t *in_ring, int t0, int nb, int F_total,
                                     int F_freq, uint16_t *out_ring, int out_cap, uint16_t *d_blk) {
    const size_t stride = (size_t)F_freq * b->ch;
    const int ti0 = t0 > 3 ? t0 - 3 : 0;
    const int ti1 = t0 + nb + 2 < F_total ? t0 + nb + 3 : F_total;
    const int W = ti1 - ti0;
    const uint16_t *x_ptrs[SERCE_REF_HALO + SERCE_REF_DW_BATCH];
    uint16_t *y_ptrs[SERCE_REF_DW_BATCH];
    for (int u = 0; u < W; u++) x_ptrs[u] = in_ring + (size_t)((ti0 + u) % SERCE_REF_RING) * stride;
    for (int bi = 0; bi < nb; bi++)
        y_ptrs[bi] = out_cap > 0 ? out_ring + (size_t)((t0 + bi) % out_cap) * stride : out_ring + (size_t)bi * stride;
    ref_block_batch_bf16_neon(b, x_ptrs, t0 - ti0, nb, W, F_freq, y_ptrs, d_blk);
}

static int ref_ring_step_bf16(ref_ring_st_t *st, const ref_block_t *b, const uint16_t *in_ring, int n_new, int F_total,
                              int F_freq, uint16_t *out_ring, int out_cap, uint16_t *d_blk) {
    const int n_emit = ref_ring_avail(st, n_new, F_total);
    for (int done = 0; done < n_emit; done += SERCE_REF_DW_BATCH) {
        const int nb = n_emit - done < SERCE_REF_DW_BATCH ? n_emit - done : SERCE_REF_DW_BATCH;
        ref_ring_emit_batch_bf16(b, in_ring, st->n_out + done, nb, F_total, F_freq, out_ring, out_cap, d_blk);
    }
    st->n_in += n_new;
    st->n_out += n_emit;
    return n_emit;
}
#endif

static inline float tap(const taps_t *x, const float *bands, int k) {
    return bands[x->idx[k][0]] * x->w[k][0] + bands[x->idx[k][1]] * x->w[k][1];
}

/* Frame t of torch.stft (centred, reflected at the ends) of L samples stored in a power-of-two ring buffer. */
static void stft_frame_ring(fftwf_plan fwd, const float *win, const float *ring, int mask, int L, int t, float *frame,
                            fftwf_complex *spec) {
    for (int n = 0; n < REF_FFT; n++) {
        int s = t * SERCE_HOP - REF_FFT / 2 + n;
        if (s < 0) s = -s;
        if (s >= L) s = 2 * (L - 1) - s;
        frame[n] = s >= 0 && s < L ? ring[s & mask] * win[n] : 0.0f;
    }
    fftwf_execute_dft_r2c(fwd, frame, spec);
}

static void refiner_in_frame(const refiner_t *r, const float *feat, const float *o, const float *src, int src_fft,
                             int F, int L, int t, float noise_std, float unit, int *s_gen, uint64_t *rng,
                             float *pulses_ring, float *noise_ring, int mask, float *frame, fftwf_complex *spec,
                             float *in_ring, float *src_save_ring) {
    const int head = REF_ENV + 2 + REF_APER, half = src_fft / 2;
    int need_s = t * SERCE_HOP + REF_FFT / 2 + 1;
    if (need_s > L) need_s = L;
    for (; *s_gen < need_s; (*s_gen)++) {
        const int sg = *s_gen;
        double w = 0.0;
        for (int u = sg < half ? 0 : (sg - half) / SERCE_HOP + 1; u < F && u * SERCE_HOP - half <= sg; u++) {
            const double hann = 0.5 - 0.5 * cos(2.0 * M_PI * (sg + half - u * SERCE_HOP) / src_fft);
            w += hann * hann;
        }
        pulses_ring[sg & mask] = src[sg + half] * (float)(w * 4.0 / 3.0 * 2.0 * SERCE_HOP / src_fft);
        if (rng) noise_ring[sg & mask] = noise_std * gauss(rng);
    }
    const float *ot = o + (size_t)t * head;
    float env[REF_ENV], phase[REF_BINS] = {0}, maps[REF_MAPS * REF_SPREAD], mt[REF_BINS], level = 0.0f;
    float *it = in_ring + (size_t)(t % 3) * REF_BINS * REF_IN;
    float *sv = src_save_ring + (size_t)(t & SERCE_REF_SRC_MASK) * REF_BINS * 5;
    for (int b = 0; b < REF_ENV; b++) {
        const float e = env[b] = fminf(fmaxf(ot[b], -10.0f), 6.0f), *row = r->minphase + (size_t)b * REF_BINS;
        for (int k = 0; k < REF_BINS; k++) phase[k] += e * row[k];
    }
    for (int k = 0; k < REF_BINS; k++) level += mt[k] = tap(&r->interp, env, k);
    level /= REF_BINS;
    linear(&r->cond, feat + (size_t)t * REF_FEAT, 1, maps);
    const float voiced = sigmoid(ot[REF_ENV + 1]);
    stft_frame_ring(r->fwd, r->win, pulses_ring, mask, L, t, frame, spec);
    for (int k = 0; k < REF_BINS; k++) {
        float *q = it + k * REF_IN;
        const float a_val = 1.0f - voiced * (1.0f - sigmoid(lerp_at(ot + REF_ENV + 2, REF_APER, k, REF_BINS)));
        const float coh = sqrtf(fmaxf(1.0f - a_val * a_val, 1e-6f)) / unit, c = cosf(phase[k]) * coh, s = sinf(phase[k]) * coh;
        q[0] = spec[k][0] * c - spec[k][1] * s;
        q[1] = spec[k][0] * s + spec[k][1] * c;
        q[4] = (mt[k] - level) / 2;
        q[5] = a_val;
        q[6] = -1.0f + 2.0f * k / (REF_BINS - 1);
        for (int m = 0; m < REF_MAPS; m++) q[7 + m] = tap(&r->spread, maps + m * REF_SPREAD, k);
    }
    stft_frame_ring(r->fwd, r->win, noise_ring, mask, L, t, frame, spec);
    for (int k = 0; k < REF_BINS; k++) {
        float *q = it + k * REF_IN, *sk = sv + k * 5;
        q[2] = spec[k][0] * q[5] / unit;
        q[3] = spec[k][1] * q[5] / unit;
        sk[0] = q[0], sk[1] = q[1], sk[2] = q[2], sk[3] = q[3], sk[4] = mt[k];
    }
}

static size_t ref_stream_bytes(int ch, int deep, int n_mid, int in_ch, int mid_bf16) {
    const size_t x_stride = (size_t)REF_BINS * ch;
    const size_t y_stride = (size_t)REF_LOW * deep;
    const size_t max_stride = x_stride > y_stride ? x_stride : y_stride;
    if (mid_bf16) {
        const size_t d_x = sizeof(float) * SERCE_REF_DW_BATCH * x_stride;
        const size_t d_y = sizeof(uint16_t) * SERCE_REF_DW_BATCH * y_stride;
        return serce_align64(sizeof(float) * SERCE_REF_RING * x_stride) +           /* x0_ring */
               serce_align64(sizeof(float) * SERCE_REF_XENC_RING * x_stride) +      /* x_enc_ring */
               serce_align64(sizeof(float) * SERCE_REF_RING * x_stride) +           /* x_dec_ring */
               serce_align64(sizeof(uint16_t) * SERCE_REF_RING * y_stride) * (size_t)n_mid + /* mid_ring_bf16[] */
               serce_align64(sizeof(uint16_t) * SERCE_REF_DW_BATCH * y_stride) +    /* tmp_y_bf16 */
               serce_align64(sizeof(float) * y_stride) +                            /* tmp_y (1-frame staging) */
               serce_align64(sizeof(float) * SERCE_REF_DW_BATCH * x_stride) +       /* tmp_x */
               serce_align64(d_x > d_y ? d_x : d_y) +                               /* d_blk */
               serce_align64(sizeof(float) * SERCE_REF_SRC_RING * REF_BINS * 5) +
               serce_align64(sizeof(float) * 3 * REF_BINS * in_ch);
    }
    return serce_align64(sizeof(float) * SERCE_REF_RING * x_stride) +        /* x0_ring */
           serce_align64(sizeof(float) * SERCE_REF_XENC_RING * x_stride) +   /* x_enc_ring */
           serce_align64(sizeof(float) * SERCE_REF_RING * x_stride) +        /* x_dec_ring */
           serce_align64(sizeof(float) * SERCE_REF_RING * y_stride) * (size_t)n_mid + /* mid_ring[] */
           serce_align64(sizeof(float) * SERCE_REF_DW_BATCH * y_stride) +    /* tmp_y */
           serce_align64(sizeof(float) * SERCE_REF_DW_BATCH * x_stride) +    /* tmp_x */
           serce_align64(sizeof(float) * SERCE_REF_DW_BATCH * max_stride) +  /* d_blk */
           serce_align64(sizeof(float) * SERCE_REF_SRC_RING * REF_BINS * 5) +
           serce_align64(sizeof(float) * 3 * REF_BINS * in_ch);
}

size_t refiner_arena_bytes(int F) {
    (void)F;
    return serce_align64(sizeof(float) * REF_FFT) +
           serce_align64(sizeof(fftwf_complex) * REF_BINS) +
           ref_stream_bytes(REF_CH, REF_DEEP, REF_MID, REF_IN, 0);
}

int refiner_run_arena(const refiner_t *r, const float *feat, const float *o, const float *src, int src_fft, int F, uint64_t *rng,
                      float *wav, serce_arena_t *a) {
    const int L = (F - 1) * SERCE_HOP;
    if (L <= 0) return 0;
    void *own_raw = NULL;
    serce_arena_t local = {0};
    if (!a) {
        const size_t cap = refiner_arena_bytes(F);
        own_raw = fftwf_malloc(cap + 64);
        if (!own_raw) return -1;
        local.base = (unsigned char *)(((uintptr_t)own_raw + 63u) & ~(uintptr_t)63u);
        local.cap = cap;
        a = &local;
    }
    const size_t mark = serce_arena_mark(a);
    enum { SRC_RING = 1024, SRC_MASK = SRC_RING - 1 };
    const size_t x_stride = (size_t)REF_BINS * REF_CH;
    const size_t y_stride = (size_t)REF_LOW * REF_DEEP;
    const size_t max_stride = x_stride > y_stride ? x_stride : y_stride;
    const float noise_std = (float)sqrt(0.375 / src_fft), unit = noise_std * sqrtf(REF_FFT / 2);
    float *frame = serce_arena_alloc(a, sizeof(float) * REF_FFT);
    fftwf_complex *spec = serce_arena_alloc(a, sizeof(fftwf_complex) * REF_BINS);
    float *x0_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_RING * x_stride);
    float *x_enc_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_XENC_RING * x_stride);
    float *x_dec_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_RING * x_stride);
    float *mid_ring[REF_MID];
    int ok = frame && spec && x0_ring && x_enc_ring && x_dec_ring;
    for (int i = 0; i < REF_MID; i++) {
        mid_ring[i] = serce_arena_alloc(a, sizeof(float) * SERCE_REF_RING * y_stride);
        ok = ok && mid_ring[i];
    }
    float *tmp_y = serce_arena_alloc(a, sizeof(float) * SERCE_REF_DW_BATCH * y_stride);
    float *tmp_x = serce_arena_alloc(a, sizeof(float) * SERCE_REF_DW_BATCH * x_stride);
    float *d_blk = serce_arena_alloc(a, sizeof(float) * SERCE_REF_DW_BATCH * max_stride);
    float *x_flat = NULL;
    float *src_save_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_SRC_RING * REF_BINS * 5);
    float *in_ring = serce_arena_alloc(a, sizeof(float) * 3 * REF_BINS * REF_IN);
    float pulses_ring[SRC_RING] = {0}, noise_ring[SRC_RING] = {0};
    int rc = -1;
    if (!ok || !tmp_y || !tmp_x || !d_blk || !src_save_ring || !in_ring) goto done;

    ref_ring_st_t enc_st = {0, 0}, dec_st = {0, 0}, mid_st[REF_MID] = {0};
    memset(wav, 0, sizeof(float) * (size_t)L);
    int s_gen = 0, inp_out = 0;
    refiner_in_frame(r, feat, o, src, src_fft, F, L, 0, noise_std, unit, &s_gen, rng, pulses_ring, noise_ring,
                     SRC_MASK, frame, spec, in_ring, src_save_ring);
    while (dec_st.n_out < F) {
        const int n_x0 = F - inp_out < SERCE_REF_CHUNK ? F - inp_out : SERCE_REF_CHUNK;
        for (int k = 0; k < n_x0; k++) {
            const int t = inp_out + k;
            if (t + 1 < F)
                refiner_in_frame(r, feat, o, src, src_fft, F, L, t + 1, noise_std, unit, &s_gen, rng, pulses_ring,
                                 noise_ring, SRC_MASK, frame, spec, in_ring, src_save_ring);
            float *xt = x0_ring + (size_t)(t % SERCE_REF_RING) * x_stride;
            conv2_frame_ring(&r->inp, in_ring, 3, REF_BINS * REF_IN, F, REF_BINS, t, 2, REF_BINS, xt);
            frame_norm(&r->inp_norm, xt, REF_BINS, REF_CH);
        }
        inp_out += n_x0;

        const int n_enc = ref_ring_avail(&enc_st, n_x0, F);
        for (int done = 0; done < n_enc; done += SERCE_REF_DW_BATCH) {
            const int nb = n_enc - done < SERCE_REF_DW_BATCH ? n_enc - done : SERCE_REF_DW_BATCH;
            const int t0 = enc_st.n_out + done;
            ref_ring_emit_batch(&r->enc, x0_ring, t0, nb, F, REF_BINS, x_enc_ring, SERCE_REF_XENC_RING, d_blk, x_flat);
            for (int k = 0; k < nb; k++) {
                const int t = t0 + k;
                conv2_stride2_frame(&r->low, x_enc_ring + (size_t)(t % SERCE_REF_XENC_RING) * x_stride, REF_BINS, 0, 2,
                                    REF_LOW, mid_ring[0] + (size_t)(t % SERCE_REF_RING) * y_stride);
            }
        }
        enc_st.n_in += n_x0;
        enc_st.n_out += n_enc;

        int n_cur = n_enc;
        for (int i = 0; i < REF_MID - 1; i++)
            n_cur = ref_ring_step(&mid_st[i], &r->mid[i], mid_ring[i], n_cur, F, REF_LOW, mid_ring[i + 1],
                                  SERCE_REF_RING, d_blk, x_flat);

        const int n_m5 = ref_ring_avail(&mid_st[REF_MID - 1], n_cur, F);
        for (int done = 0; done < n_m5; done += SERCE_REF_DW_BATCH) {
            const int nb = n_m5 - done < SERCE_REF_DW_BATCH ? n_m5 - done : SERCE_REF_DW_BATCH;
            const int t0 = mid_st[REF_MID - 1].n_out + done;
            ref_ring_emit_batch(&r->mid[REF_MID - 1], mid_ring[REF_MID - 1], t0, nb, F, REF_LOW, tmp_y, 0, d_blk, x_flat);
            for (int k = 0; k < nb; k++) {
                const int t = t0 + k;
                float *yk = tmp_y + (size_t)k * y_stride;
                frame_norm(&r->mid_norm, yk, REF_LOW, REF_DEEP);
                const float *skip = x_enc_ring + (size_t)(t % SERCE_REF_XENC_RING) * x_stride;
                conv2_frame_add_from_skip(&r->high, yk, REF_LOW, 1, REF_LOW, skip,
                                          x_dec_ring + (size_t)(t % SERCE_REF_RING) * x_stride, REF_BINS * REF_CH);
            }
        }
        mid_st[REF_MID - 1].n_in += n_cur;
        mid_st[REF_MID - 1].n_out += n_m5;

        const int n_dec = ref_ring_avail(&dec_st, n_m5, F);
        for (int done = 0; done < n_dec; done += SERCE_REF_DW_BATCH) {
            const int nb = n_dec - done < SERCE_REF_DW_BATCH ? n_dec - done : SERCE_REF_DW_BATCH;
            const int t0 = dec_st.n_out + done;
            ref_ring_emit_batch(&r->dec, x_dec_ring, t0, nb, F, REF_BINS, tmp_x, 0, d_blk, x_flat);
            for (int k = 0; k < nb; k++) {
                const int t = t0 + k;
                const float *sv = src_save_ring + (size_t)(t & SERCE_REF_SRC_MASK) * REF_BINS * 5;
                float *xt = tmp_x + (size_t)k * x_stride;
                frame_norm(&r->out_norm, xt, REF_BINS, REF_CH);
                conv2_frame_add(&r->out, xt, REF_BINS, 2, REF_BINS, d_blk, NULL, 0);
                for (int f = 0; f < REF_BINS; f++) {
                    const float *sk = sv + f * 5, *c = d_blk + f * 4;
                    const float gh = expf(2.0f * tanhf(c[2] / 2)), gn = expf(2.0f * tanhf(c[3] / 2)), m = expf(sk[4]) * unit / REF_FFT;
                    spec[f][0] = m * (sk[0] * gh + sk[2] * gn + c[0]);
                    spec[f][1] = m * (sk[1] * gh + sk[3] * gn + c[1]);
                }
                fftwf_execute_dft_c2r(r->inv, spec, frame);
                for (int j = 0; j < REF_FFT; j++) {
                    const int s = t * SERCE_HOP - REF_FFT / 2 + j;
                    if (s >= 0 && s < L) wav[s] += frame[j] * r->win[j];
                }
            }
        }
        dec_st.n_in += n_m5;
        dec_st.n_out += n_dec;
    }
    rc = 0;
done:
    serce_arena_reset(a, mark);
    if (own_raw) fftwf_free(own_raw);
    return rc;
}

int refiner_run(const refiner_t *r, const float *feat, const float *o, const float *src, int src_fft, int F, uint64_t *rng, float *wav) {
    return refiner_run_arena(r, feat, o, src, src_fft, F, rng, wav, NULL);
}

/* ---------------------------------------------------------------- wavehax_vocoder.py: WavehaxVocoder. Arrays are time x frequency x channels. */

__attribute__((optimize("fp-contract=off"))) static float wavehax_f0(float o0) {
    return expf(4.1f + 2.3f * sigmoid(o0)) - 1.0f;
}

void wavehax_load(loader_t *L, wavehax_t *w) {
    if (L->failed || !has_tensor(L, "wh.inp.w")) return;
    w->present = 1;
    w->prior_s = need(L, "wh.prior_s", 1, REF_BINS, 0, 0);
    w->prior_b = need(L, "wh.prior_b", 1, REF_BINS, 0, 0);
    get_taps(L, &w->mel_to_lin, "wh.mel_to_lin", MEL);
    get_taps(L, &w->spread, "wh.spread", WH_BANDS);
    get_conv(L, &w->mel_inp, "wh.mel_inp", 5, MEL, WH_MEL_DIM);
    get_norm(L, &w->mel_norm0, "wh.mel_norm0", WH_MEL_DIM);
    for (int i = 0; i < WH_MEL_BLOCKS; i++) {
        char p[64];
#define P(s) (snprintf(p, sizeof p, "wh.mel_blk.%d." s, i), p)
        get_dw(L, &w->mel_blk[i].dw, P("dw"), 7, WH_MEL_DIM);
        get_norm(L, &w->mel_blk[i].norm, P("norm"), WH_MEL_DIM);
        get_linear(L, &w->mel_blk[i].pw1, P("pw1"), WH_MEL_DIM, 2 * WH_MEL_DIM);
        get_linear(L, &w->mel_blk[i].pw2, P("pw2"), 2 * WH_MEL_DIM, WH_MEL_DIM);
        w->mel_blk[i].gamma = need(L, P("gamma"), 1, WH_MEL_DIM, 0, 0);
#undef P
    }
    get_norm(L, &w->mel_norm, "wh.mel_norm", WH_MEL_DIM);
    get_linear(L, &w->f0_head, "wh.f0_head", WH_MEL_DIM, 2);
    get_linear(L, &w->cond, "wh.cond", WH_MEL_DIM, WH_MAPS * WH_BANDS);
    get_conv2(L, &w->inp, "wh.inp", 3, 5, WH_IN, WH_CH);
    get_conv2(L, &w->low, "wh.low", 1, 4, WH_CH, WH_DEEP);
    get_conv2(L, &w->high, "wh.high", 1, 3, WH_DEEP, 2 * WH_CH);
    get_conv2(L, &w->out, "wh.out", 1, 5, WH_CH, 5);
    get_frame_norm(L, &w->inp_norm, "wh.inp_norm", WH_CH);
    get_frame_norm(L, &w->mid_norm, "wh.mid_norm", WH_DEEP);
    get_frame_norm(L, &w->out_norm, "wh.out_norm", WH_CH);
    get_block(L, &w->enc, "wh", "enc.0", WH_CH);
    get_block(L, &w->dec, "wh", "dec.0", WH_CH);
    for (int i = 0; i < WH_MID; i++) {
        char p[16];
        snprintf(p, sizeof p, "mid.%d", i);
        get_block(L, &w->mid[i], "wh", p, WH_DEEP);
    }
    for (int n = 0; n < REF_FFT; n++) w->win[n] = (float)sqrt(0.5 - 0.5 * cos(2.0 * M_PI * n / REF_FFT));
}

int wavehax_plan(wavehax_t *w) { return fft_plan_pair(&w->fwd, &w->inv); }

void wavehax_free(wavehax_t *w) {
    if (w->fwd) fftwf_destroy_plan(w->fwd);
    if (w->inv) fftwf_destroy_plan(w->inv);
}

static void wavehax_in_frame(const wavehax_t *w, const float *mel, const float *h, const float *f0_hz, const float *uv,
                             const float *cs_phi, const float *sn_phi, int F, int L, int t, double scale, double inv_sr,
                             float f_lim, float inv_unit, double *cyc, int *s_gen, uint64_t *rng,
                             float *harm_ring, float *noise_ring, int mask, float *frame, fftwf_complex *spec,
                             float *in_ring, float *src_save_ring) {
    int need_s = t * SERCE_HOP + REF_FFT / 2 + 1;
    if (need_s > L) need_s = L;
    for (; *s_gen < need_s; (*s_gen)++) {
        const int sg = *s_gen;
        const double pos = scale * (double)sg;
        int i0 = (int)pos;
        if (i0 > F - 1) i0 = F - 1;
        const int i1 = i0 < F - 1 ? i0 + 1 : i0;
        const float lam = (float)(pos - (double)i0);
        const float f = f0_hz[i0] * (1.0f - lam) + f0_hz[i1] * lam;
        const float u = uv[i0] * (1.0f - lam) + uv[i1] * lam;
        *cyc += (double)f * inv_sr;
        if (*cyc >= 1.0) *cyc -= 1.0;
        const float theta = (float)(2.0 * M_PI * *cyc);
        float s1, c1;
        sin_cos(theta, &s1, &c1);
        float ck = c1, sk = s1, sum = 0.0f;
        for (int j = 0; j < WH_HARM; j++) {
            if (f * (float)(j + 1) >= f_lim) break;
            sum += sk * cs_phi[j] + ck * sn_phi[j];
            const float nk = ck * c1 - sk * s1;
            sk = sk * c1 + ck * s1;
            ck = nk;
        }
        harm_ring[sg & mask] = sum * (0.40f * u);
        if (rng) noise_ring[sg & mask] = 0.40f * gauss(rng);
    }
    float map_t[WH_MAPS * WH_BANDS], mt[REF_BINS], level = 0.0f;
    float *it = in_ring + (size_t)(t % 3) * REF_BINS * WH_IN;
    float *sv = src_save_ring + (size_t)(t & SERCE_REF_SRC_MASK) * REF_BINS * 5;
    const float *mel_t = mel + (size_t)t * MEL;
    linear(&w->cond, h + (size_t)t * WH_MEL_DIM, 1, map_t);
    for (int k = 0; k < REF_BINS; k++) {
        const float lm = tap(&w->mel_to_lin, mel_t, k) * w->prior_s[k] + w->prior_b[k];
#ifdef SERCE_SCALAR_KERNEL
        mt[k] = lm < -10.0f ? -10.0f : lm > 6.0f ? 6.0f : lm;
#else
        mt[k] = fminf(fmaxf(lm, -10.0f), 6.0f);
#endif
        level += mt[k];
    }
    level /= REF_BINS;
    stft_frame_ring(w->fwd, w->win, harm_ring, mask, L, t, frame, spec);
    for (int k = 0; k < REF_BINS; k++) {
        float *q = it + k * WH_IN;
        q[0] = spec[k][0] * inv_unit;
        q[1] = spec[k][1] * inv_unit;
        q[4] = (mt[k] - level) * 0.5f;
        q[5] = uv[t];
        q[6] = -1.0f + 2.0f * (float)k / (float)(REF_BINS - 1);
        for (int m = 0; m < WH_MAPS; m++) q[7 + m] = tap(&w->spread, map_t + m * WH_BANDS, k);
    }
    stft_frame_ring(w->fwd, w->win, noise_ring, mask, L, t, frame, spec);
    for (int k = 0; k < REF_BINS; k++) {
        float *q = it + k * WH_IN, *sk = sv + k * 5;
        q[2] = spec[k][0] * inv_unit;
        q[3] = spec[k][1] * inv_unit;
        sk[0] = q[0], sk[1] = q[1], sk[2] = q[2], sk[3] = q[3], sk[4] = mt[k];
    }
}

static inline int wavehax_use_bf16(const wavehax_t *w) {
#if defined(SERCE_ARMV7_NEON)
    if (!w || (WH_DEEP < 8) || (WH_DEEP & 7) != 0) return 0;
    for (int i = 0; i < WH_MID; i++) {
        const ref_block_t *b = &w->mid[i];
        if (b->up.qtype != SERCE_DT_S6_COL || b->down.qtype != SERCE_DT_S6_COL ||
            (b->up.in & 7) != 0 || (b->up.out & 7) != 0 || (b->down.out & 7) != 0)
            return 0;
    }
    return 1;
#else
    (void)w;
    return 0;
#endif
}

size_t wavehax_arena_bytes(const wavehax_t *w, int F) {
    const size_t pers = serce_align64(sizeof(float) * (size_t)F) +
                        serce_align64(sizeof(float) * (size_t)F * WH_MEL_DIM) +
                        serce_align64(sizeof(float) * (size_t)F) +
                        serce_align64(sizeof(float) * REF_FFT) +
                        serce_align64(sizeof(fftwf_complex) * REF_BINS);
    const size_t stage0 = serce_align64(sizeof(float) * (size_t)F * MEL) +
                          serce_align64(sizeof(float) * (size_t)F * WH_MEL_DIM);
    const size_t stream = ref_stream_bytes(WH_CH, WH_DEEP, WH_MID, WH_IN, wavehax_use_bf16(w));
    return pers + (stage0 > stream ? stage0 : stream);
}

int wavehax_run_arena(const wavehax_t *w, const float *mel, int F, uint64_t *rng, float *wav, serce_arena_t *a) {
    if (F < 1) return -1;
    const int L = (F - 1) * SERCE_HOP;
    if (L <= 0) return 0;
    const int use_bf16 = wavehax_use_bf16(w);
    void *own_raw = NULL;
    serce_arena_t local = {0};
    if (!a) {
        const size_t cap = wavehax_arena_bytes(w, F);
        own_raw = fftwf_malloc(cap + 64);
        if (!own_raw) return -1;
        local.base = (unsigned char *)(((uintptr_t)own_raw + 63u) & ~(uintptr_t)63u);
        local.cap = cap;
        a = &local;
    }
    const size_t mark = serce_arena_mark(a);
    enum { SRC_RING = 1024, SRC_MASK = SRC_RING - 1 };
    const float unit = 0.40f * sqrtf((float)REF_FFT / 2.0f);
    const float inv_unit = 1.0f / unit;
    float *uv = serce_arena_alloc(a, sizeof(float) * (size_t)F);
    float *h = serce_arena_alloc(a, sizeof(float) * (size_t)F * WH_MEL_DIM);
    float *f0_hz = serce_arena_alloc(a, sizeof(float) * (size_t)F);
    float *frame = serce_arena_alloc(a, sizeof(float) * REF_FFT);
    fftwf_complex *spec = serce_arena_alloc(a, sizeof(fftwf_complex) * REF_BINS);
    const size_t mark_s0 = serce_arena_mark(a);
    float *mx = serce_arena_alloc(a, sizeof(float) * (size_t)F * MEL);
    float *hd = serce_arena_alloc(a, sizeof(float) * (size_t)F * WH_MEL_DIM);
    int rc = -1;
    if (!uv || !h || !f0_hz || !frame || !spec || !mx || !hd) goto done;

    /* Stage 0: 1D ConvNeXt front-end (F0/UV and conditioning features). */
    for (size_t i = 0; i < (size_t)F * MEL; i++) mx[i] = (mel[i] + 5.0f) * 0.25f;
    conv1d(&w->mel_inp, mx, F, h);
    layer_norm(&w->mel_norm0, h, F, h);
    for (int i = 0; i < WH_MEL_BLOCKS; i++) {
        dwconv(&w->mel_blk[i].dw, h, F, hd);
        layer_norm(&w->mel_blk[i].norm, hd, F, hd);
        serce_ffn_gelu_gated(&w->mel_blk[i].pw1, &w->mel_blk[i].pw2, hd, h, w->mel_blk[i].gamma, 0.0f, NULL, NULL, F, h);
    }
    layer_norm(&w->mel_norm, h, F, h);
    linear(&w->f0_head, h, F, hd);
    for (int t = 0; t < F; t++) {
        f0_hz[t] = wavehax_f0(hd[2 * t]);
        uv[t] = sigmoid(hd[2 * t + 1]);
    }
    serce_arena_reset(a, mark_s0);

    /* Stages 1..6: zero-copy O(1)-memory ring pipeline (0 halo memcpy, fits in L3 regardless of F). */
    const size_t x_stride = (size_t)REF_BINS * WH_CH;
    const size_t y_stride = (size_t)REF_LOW * WH_DEEP;
    const size_t max_stride = x_stride > y_stride ? x_stride : y_stride;
    float *x0_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_RING * x_stride);
    float *x_enc_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_XENC_RING * x_stride);
    float *x_dec_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_RING * x_stride);
    float *mid_ring[WH_MID] = {0};
    uint16_t *mid_ring_bf16[WH_MID] = {0};
    uint16_t *tmp_y_bf16 = NULL;
    float *tmp_y = NULL, *tmp_x = NULL, *d_blk = NULL;
    int ok = x0_ring && x_enc_ring && x_dec_ring;
    if (use_bf16) {
        const size_t d_x = sizeof(float) * SERCE_REF_DW_BATCH * x_stride;
        const size_t d_y = sizeof(uint16_t) * SERCE_REF_DW_BATCH * y_stride;
        for (int i = 0; i < WH_MID; i++) {
            mid_ring_bf16[i] = serce_arena_alloc(a, sizeof(uint16_t) * SERCE_REF_RING * y_stride);
            ok = ok && mid_ring_bf16[i];
        }
        tmp_y_bf16 = serce_arena_alloc(a, sizeof(uint16_t) * SERCE_REF_DW_BATCH * y_stride);
        tmp_y = serce_arena_alloc(a, sizeof(float) * y_stride);
        tmp_x = serce_arena_alloc(a, sizeof(float) * SERCE_REF_DW_BATCH * x_stride);
        d_blk = serce_arena_alloc(a, d_x > d_y ? d_x : d_y);
        ok = ok && tmp_y_bf16;
    } else {
        for (int i = 0; i < WH_MID; i++) {
            mid_ring[i] = serce_arena_alloc(a, sizeof(float) * SERCE_REF_RING * y_stride);
            ok = ok && mid_ring[i];
        }
        tmp_y = serce_arena_alloc(a, sizeof(float) * SERCE_REF_DW_BATCH * y_stride);
        tmp_x = serce_arena_alloc(a, sizeof(float) * SERCE_REF_DW_BATCH * x_stride);
        d_blk = serce_arena_alloc(a, sizeof(float) * SERCE_REF_DW_BATCH * max_stride);
    }
    float *x_flat = NULL;
    float *src_save_ring = serce_arena_alloc(a, sizeof(float) * SERCE_REF_SRC_RING * REF_BINS * 5);
    float *in_ring = serce_arena_alloc(a, sizeof(float) * 3 * REF_BINS * WH_IN);
    float harm_ring[SRC_RING] = {0}, noise_ring[SRC_RING] = {0};
    if (!ok || !tmp_y || !tmp_x || !d_blk || !src_save_ring || !in_ring) goto done;

    float cs_phi[WH_HARM], sn_phi[WH_HARM];
    for (int j = 0; j < WH_HARM; j++) {
        const double k = (double)(j + 1);
        const double phi = -M_PI * k * (k - 1.0) / (double)WH_HARM;
        const float inv = 1.0f / sqrtf((float)k);
        cs_phi[j] = (float)cos(phi) * inv;
        sn_phi[j] = (float)sin(phi) * inv;
    }
    const double scale = L > 1 ? (double)(F - 1) / (double)(L - 1) : 0.0;
    const double inv_sr = 1.0 / (double)SERCE_SR;
    const float f_lim = 0.48f * SERCE_SR;
    double cyc = 0.0;
    int s_gen = 0, inp_out = 0;
    ref_ring_st_t enc_st = {0, 0}, dec_st = {0, 0}, mid_st[WH_MID] = {0};

    memset(wav, 0, sizeof(float) * (size_t)L);
    wavehax_in_frame(w, mel, h, f0_hz, uv, cs_phi, sn_phi, F, L, 0, scale, inv_sr, f_lim, inv_unit, &cyc, &s_gen, rng,
                     harm_ring, noise_ring, SRC_MASK, frame, spec, in_ring, src_save_ring);
    while (dec_st.n_out < F) {
        const int n_x0 = F - inp_out < SERCE_REF_CHUNK ? F - inp_out : SERCE_REF_CHUNK;
        for (int k = 0; k < n_x0; k++) {
            const int t = inp_out + k;
            if (t + 1 < F)
                wavehax_in_frame(w, mel, h, f0_hz, uv, cs_phi, sn_phi, F, L, t + 1, scale, inv_sr, f_lim, inv_unit,
                                 &cyc, &s_gen, rng, harm_ring, noise_ring, SRC_MASK, frame, spec, in_ring, src_save_ring);
            float *xt = x0_ring + (size_t)(t % SERCE_REF_RING) * x_stride;
            conv2_frame_ring(&w->inp, in_ring, 3, REF_BINS * WH_IN, F, REF_BINS, t, 2, REF_BINS, xt);
            frame_norm(&w->inp_norm, xt, REF_BINS, WH_CH);
        }
        inp_out += n_x0;

        const int n_enc = ref_ring_avail(&enc_st, n_x0, F);
        for (int done = 0; done < n_enc; done += SERCE_REF_DW_BATCH) {
            const int nb = n_enc - done < SERCE_REF_DW_BATCH ? n_enc - done : SERCE_REF_DW_BATCH;
            const int t0 = enc_st.n_out + done;
            ref_ring_emit_batch(&w->enc, x0_ring, t0, nb, F, REF_BINS, x_enc_ring, SERCE_REF_XENC_RING, d_blk, x_flat);
            for (int k = 0; k < nb; k++) {
                const int t = t0 + k;
#if defined(SERCE_ARMV7_NEON)
                if (use_bf16) {
                    conv2_stride2_frame(&w->low, x_enc_ring + (size_t)(t % SERCE_REF_XENC_RING) * x_stride, REF_BINS, 0,
                                        2, REF_LOW, tmp_y);
                    serce_f32_to_bf16_neon(tmp_y, mid_ring_bf16[0] + (size_t)(t % SERCE_REF_RING) * y_stride, y_stride);
                } else
#endif
                conv2_stride2_frame(&w->low, x_enc_ring + (size_t)(t % SERCE_REF_XENC_RING) * x_stride, REF_BINS, 0, 2,
                                    REF_LOW, mid_ring[0] + (size_t)(t % SERCE_REF_RING) * y_stride);
            }
        }
        enc_st.n_in += n_x0;
        enc_st.n_out += n_enc;

        int n_cur = n_enc;
        int n_m5;
#if defined(SERCE_ARMV7_NEON)
        if (use_bf16) {
            for (int i = 0; i < WH_MID - 1; i++)
                n_cur = ref_ring_step_bf16(&mid_st[i], &w->mid[i], mid_ring_bf16[i], n_cur, F, REF_LOW,
                                           mid_ring_bf16[i + 1], SERCE_REF_RING, (uint16_t *)d_blk);
            n_m5 = ref_ring_avail(&mid_st[WH_MID - 1], n_cur, F);
            for (int done = 0; done < n_m5; done += SERCE_REF_DW_BATCH) {
                const int nb = n_m5 - done < SERCE_REF_DW_BATCH ? n_m5 - done : SERCE_REF_DW_BATCH;
                const int t0 = mid_st[WH_MID - 1].n_out + done;
                ref_ring_emit_batch_bf16(&w->mid[WH_MID - 1], mid_ring_bf16[WH_MID - 1], t0, nb, F, REF_LOW,
                                         tmp_y_bf16, 0, (uint16_t *)d_blk);
                for (int k = 0; k < nb; k++) {
                    const int t = t0 + k;
                    serce_bf16_to_f32_neon(tmp_y_bf16 + (size_t)k * y_stride, tmp_y, y_stride);
                    frame_norm(&w->mid_norm, tmp_y, REF_LOW, WH_DEEP);
                    const float *skip = x_enc_ring + (size_t)(t % SERCE_REF_XENC_RING) * x_stride;
                    conv2_frame_add_from_skip(&w->high, tmp_y, REF_LOW, 1, REF_LOW, skip,
                                              x_dec_ring + (size_t)(t % SERCE_REF_RING) * x_stride, REF_BINS * WH_CH);
                }
            }
        } else
#endif
        {
            for (int i = 0; i < WH_MID - 1; i++)
                n_cur = ref_ring_step(&mid_st[i], &w->mid[i], mid_ring[i], n_cur, F, REF_LOW, mid_ring[i + 1],
                                      SERCE_REF_RING, d_blk, x_flat);
            n_m5 = ref_ring_avail(&mid_st[WH_MID - 1], n_cur, F);
            for (int done = 0; done < n_m5; done += SERCE_REF_DW_BATCH) {
                const int nb = n_m5 - done < SERCE_REF_DW_BATCH ? n_m5 - done : SERCE_REF_DW_BATCH;
                const int t0 = mid_st[WH_MID - 1].n_out + done;
                ref_ring_emit_batch(&w->mid[WH_MID - 1], mid_ring[WH_MID - 1], t0, nb, F, REF_LOW, tmp_y, 0, d_blk, x_flat);
                for (int k = 0; k < nb; k++) {
                    const int t = t0 + k;
                    float *yk = tmp_y + (size_t)k * y_stride;
                    frame_norm(&w->mid_norm, yk, REF_LOW, WH_DEEP);
                    const float *skip = x_enc_ring + (size_t)(t % SERCE_REF_XENC_RING) * x_stride;
                    conv2_frame_add_from_skip(&w->high, yk, REF_LOW, 1, REF_LOW, skip,
                                              x_dec_ring + (size_t)(t % SERCE_REF_RING) * x_stride, REF_BINS * WH_CH);
                }
            }
        }
        mid_st[WH_MID - 1].n_in += n_cur;
        mid_st[WH_MID - 1].n_out += n_m5;

        const int n_dec = ref_ring_avail(&dec_st, n_m5, F);
        for (int done = 0; done < n_dec; done += SERCE_REF_DW_BATCH) {
            const int nb = n_dec - done < SERCE_REF_DW_BATCH ? n_dec - done : SERCE_REF_DW_BATCH;
            const int t0 = dec_st.n_out + done;
            ref_ring_emit_batch(&w->dec, x_dec_ring, t0, nb, F, REF_BINS, tmp_x, 0, d_blk, x_flat);
            for (int k = 0; k < nb; k++) {
                const int t = t0 + k;
                const float *sv = src_save_ring + (size_t)(t & SERCE_REF_SRC_MASK) * REF_BINS * 5;
                float *xt = tmp_x + (size_t)k * x_stride;
                frame_norm(&w->out_norm, xt, REF_BINS, WH_CH);
                conv2_frame_add(&w->out, xt, REF_BINS, 2, REF_BINS, d_blk, NULL, 0);
                for (int f = 0; f < REF_BINS; f++) {
                    const float *sk = sv + f * 5, *c = d_blk + f * 5;
                    float gh = softplus_nn(c[2] + 0.5f);
                    if (gh > 8.0f) gh = 8.0f;
                    float gn = softplus_nn(c[3] + 0.5f - 1.5f * uv[t]);
                    if (gn > 8.0f) gn = 8.0f;
                    float lm = sk[4] + (4.0f * sigmoid_nn(c[4]) - 2.0f);
                    lm = lm < -10.0f ? -10.0f : lm > 6.0f ? 6.0f : lm;
                    const float m = expf_nn(lm) * (1.0f / REF_FFT);
                    spec[f][0] = m * (sk[0] * gh + sk[2] * gn + c[0]);
                    spec[f][1] = m * (sk[1] * gh + sk[3] * gn + c[1]);
                }
                fftwf_execute_dft_c2r(w->inv, spec, frame);
                const int start = t * SERCE_HOP - REF_FFT / 2;
                const int n0 = start < 0 ? -start : 0;
                const int n1 = start + REF_FFT > L ? L - start : REF_FFT;
                int j = n0;
#if defined(SERCE_SCALAR_KERNEL) && defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__)
                if (serce_vfp_vec && n1 - n0 >= 8) {
                    serce_fma_vfpvec(wav + start + n0, frame + n0, w->win + n0, n1 - n0);
                    j = n0 + ((n1 - n0) & ~7);
                }
#endif
                for (; j < n1; j++) wav[start + j] += frame[j] * w->win[j];
            }
        }
        dec_st.n_in += n_m5;
        dec_st.n_out += n_dec;
    }
    rc = 0;
done:
    serce_arena_reset(a, mark);
    if (own_raw) fftwf_free(own_raw);
    return rc;
}

int wavehax_run(const wavehax_t *w, const float *mel, int F, uint64_t *rng, float *wav) {
    return wavehax_run_arena(w, mel, F, rng, wav, NULL);
}
