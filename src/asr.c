/* Speech recognizer forward pass and decoding in plain C (see asr.h). Layer by layer this follows asr.py's ASR and
 * transducer_beam for one utterance (no padding, so no masks); tests/run_tests.c checks it against PyTorch
 * references (tests/make_asr_parity.py). */
#include "asr.h"
#include "nn.h"

#include <fftw3.h>
#include <limits.h>

#include <stdint.h>

#define SR SERCE_ASR_SR
#define N_FFT 512
#define N_BINS (N_FFT / 2 + 1)
#define WIN 400
#define HOP 160
#define N_MELS 80
#define KERNEL 15
#define MAX_LOOPS 6
#define WINDOW_HALF 32 /* the looped block attends to frames within +-32 */
#define SUB 32         /* front-end channels */
#define MAX_PRED 128   /* prediction network width */
#define MAX_PRED_LOOPS 2
#define PRED_WINDOW 8
#define LOOP_KERNEL 7
#define TR_VOCAB 32
#define BI_CHAR_VOCAB 35
#define MAX_VOCAB 512
#define BEAM 8
#define MAX_SYMBOLS 5 /* pieces per 40 ms frame */
#define MAX_SAMPLES (120 * SR)

static const char *const CHARS[BI_CHAR_VOCAB] = {"",  " ", "a", "b", "c", "ç", "d", "e", "f", "g", "ğ",
                                         "h", "ı", "i", "j", "k", "l", "m", "n", "o", "ö", "p",
                                         "r", "s", "ş", "t", "u", "ü", "v", "y", "z", "'", "q", "w", "x"};

typedef struct { /* LoopedSWADecoderBlock without FiLM, its LoRA merged per loop */
    norm_t norm1, norm_c, norm2;
    dwconv_t dw;
    linear_t qkv[MAX_LOOPS], proj[MAX_LOOPS], pw[MAX_LOOPS], fc1[MAX_LOOPS], fc2[MAX_LOOPS];
} looped_t;

struct serce_asr {
    unsigned char *data; /* the weight file; every tensor points into it */
    void **owned;
    uint32_t n_owned;
    const float *mel_fb, *window, *sub1_w, *sub1_b, *sub2_w, *sub2_b, *embed;
    int mel_idx[N_BINS][2], mel_sparse;
    float mel_w[N_BINS][2];
    linear_t inp, out, inter_proj, inter_proj0, inter_proj1, enc_proj, pred_proj, tr_out;
    enc_block_t first, bridge, last;
    int d, heads, ffn, loops, pred_dim, pred_loops, vocab, inter_bottle, has_bridge;
    char *bpe_buf;
    const char *pieces[MAX_VOCAB];
    looped_t looped, pred;
    norm_t norm;
    fftwf_plan fft;
};

static void get_looped(loader_t *L, looped_t *b, const char *p, int dim, int loops) {
    char n[64];
#define P(s) (snprintf(n, sizeof n, "%s." s, p), n)
    get_norm(L, &b->norm1, P("norm1"), dim);
    get_norm(L, &b->norm_c, P("norm_c"), dim);
    get_norm(L, &b->norm2, P("norm2"), dim);
    get_dw(L, &b->dw, P("dw"), LOOP_KERNEL, dim);
#undef P
    for (int l = 0; l < loops; l++) {
#define P(s) (snprintf(n, sizeof n, "%s." s ".%d", p, l), n)
        get_linear(L, &b->qkv[l], P("qkv"), dim, 3 * dim);
        get_linear(L, &b->proj[l], P("proj"), dim, dim);
        get_linear(L, &b->pw[l], P("pw_conv"), dim, dim);
        get_linear(L, &b->fc1[l], P("fc1"), dim, 4 * dim);
        get_linear(L, &b->fc2[l], P("fc2"), 4 * dim, dim);
#undef P
    }
}

serce_asr *serce_asr_load(const char *path, char *err, size_t errlen) {
    FILE *f = fopen(path, "rb");
    if (!f) return snprintf(err, errlen, "cannot open %s", path), NULL;
    serce_asr *a = calloc(1, sizeof *a);
    loader_t L = {.err = err, .errlen = errlen};
    long len = -1;
    if (a && fseek(f, 0, SEEK_END) == 0) len = ftell(f);
    if (len > 0 && fseek(f, 0, SEEK_SET) == 0 && (a->data = malloc((size_t)len)) &&
        fread(a->data, 1, (size_t)len, f) == (size_t)len) {
        L.failed = parse_entries(&L, a->data, (size_t)len) != 0;
    } else {
        snprintf(err, errlen, "cannot read %s", path);
        L.failed = 1;
    }
    fclose(f);
    if (!a) return NULL;
    {
        const char *qe = getenv("SERCE_QUANT");
        L.quant_req = (qe && qe[0] == '1');
    }
    a->d = 144, a->heads = 6, a->ffn = 576, a->loops = 5, a->pred_dim = 96, a->pred_loops = 2;
    a->vocab = TR_VOCAB, a->inter_bottle = 0, a->has_bridge = 0;
    if (!L.failed && has_tensor(&L, "asr.cfg")) {
        const float *cfg = need(&L, "asr.cfg", 1, 8, 0, 0);
        if (cfg) {
            a->d = (int)cfg[0], a->heads = (int)cfg[1], a->ffn = (int)cfg[2], a->loops = (int)cfg[3];
            a->pred_dim = (int)cfg[4], a->pred_loops = (int)cfg[5], a->vocab = (int)cfg[6], a->inter_bottle = (int)cfg[7];
            if (a->loops < 1 || a->loops > MAX_LOOPS || a->pred_loops < 1 || a->pred_loops > MAX_PRED_LOOPS ||
                a->pred_dim < 1 || a->pred_dim > MAX_PRED || a->vocab < 1 || a->vocab > MAX_VOCAB) {
                snprintf(err, errlen, "unsupported asr.cfg dimensions");
                L.failed = 1;
            }
        }
        const entry_t *be = NULL;
        for (uint32_t i = 0; i < L.n; i++)
            if (L.e[i].name_len == strlen("bpe.bytes") && memcmp(L.e[i].name, "bpe.bytes", strlen("bpe.bytes")) == 0) {
                be = &L.e[i];
                break;
            }
        if (!L.failed && be && be->ndim == 1 && be->dims[0] > 0) {
            const size_t nb = (size_t)be->dims[0];
            a->bpe_buf = malloc(nb + 1);
            if (!a->bpe_buf) L.failed = 1;
            else {
                for (size_t i = 0; i < nb; i++) a->bpe_buf[i] = (char)(unsigned char)be->data[i];
                a->bpe_buf[nb] = 0;
                size_t pos = 0;
                for (int i = 0; i < a->vocab; i++) {
                    if (pos >= nb) { L.failed = 1; break; }
                    a->pieces[i] = a->bpe_buf + pos;
                    pos += strlen(a->pieces[i]) + 1;
                }
            }
        } else if (!L.failed) {
            snprintf(err, errlen, "missing bpe.bytes in BPE ASR weights");
            L.failed = 1;
        }
    }
    if (!L.failed && has_tensor(&L, "bridge.norm1.g")) {
        a->has_bridge = 1;
        if (!a->bpe_buf) a->vocab = BI_CHAR_VOCAB;
        get_enc_block(&L, &a->bridge, "bridge", a->d, KERNEL, a->ffn);
    }
    if (!a->bpe_buf)
        for (int i = 0; i < a->vocab && i < BI_CHAR_VOCAB; i++) a->pieces[i] = CHARS[i];
    a->mel_fb = need(&L, "mel_fb", 2, N_BINS, N_MELS, 0);
    if (!L.failed && a->mel_fb) {
        int sparse = 1;
        for (int k = 0; k < N_BINS && sparse; k++) {
            int taps = 0;
            for (int b = 0; b < N_MELS; b++) {
                const float w = a->mel_fb[(size_t)k * N_MELS + b];
                if (w != 0.0f) {
                    if (taps >= 2) {
                        sparse = 0;
                        break;
                    }
                    a->mel_idx[k][taps] = b;
                    a->mel_w[k][taps++] = w;
                }
            }
            for (; taps < 2; taps++) a->mel_idx[k][taps] = 0, a->mel_w[k][taps] = 0.0f;
        }
        a->mel_sparse = sparse;
    }
    a->window = need(&L, "mel_window", 1, WIN, 0, 0);
    a->sub1_w = need(&L, "sub1.w", 3, 9, 1, SUB), a->sub1_b = need(&L, "sub1.b", 1, SUB, 0, 0); /* (kh * kw, in, out) */
    float *sub2_w = need(&L, "sub2.w", 3, 9, SUB, SUB);
    if (!L.failed && sub2_w && pack_w_inplace(sub2_w, 9 * SUB, SUB) != 0) {
        snprintf(L.err, L.errlen, "out of memory");
        L.failed = 1;
    }
    a->sub2_w = sub2_w;
    a->sub2_b = need(&L, "sub2.b", 1, SUB, 0, 0);
    get_linear(&L, &a->inp, "inp", SUB * 20, a->d);
    get_enc_block(&L, &a->first, "first", a->d, KERNEL, a->ffn);
    get_looped(&L, &a->looped, "looped", a->d, a->loops);
    get_enc_block(&L, &a->last, "last", a->d, KERNEL, a->ffn);
    get_norm(&L, &a->norm, "norm", a->d);
    get_linear(&L, &a->out, "out", a->d, a->vocab);
    if (a->inter_bottle) {
        get_linear(&L, &a->inter_proj0, "inter_proj0", a->vocab, a->inter_bottle);
        get_linear(&L, &a->inter_proj1, "inter_proj1", a->inter_bottle, a->d);
    } else {
        get_linear(&L, &a->inter_proj, "inter_proj", a->vocab, a->d);
    }
    a->embed = need(&L, "tr.embed", 2, a->vocab, a->pred_dim, 0);
    get_looped(&L, &a->pred, "tr.net", a->pred_dim, a->pred_loops);
    get_linear(&L, &a->enc_proj, "tr.enc_proj", a->d, a->pred_dim);
    get_linear(&L, &a->pred_proj, "tr.pred_proj", a->pred_dim, a->pred_dim);
    get_linear(&L, &a->tr_out, "tr.out", a->pred_dim, a->vocab);
    free(L.e);
    a->owned = L.owned;
    a->n_owned = L.n_owned;
    if (L.failed) return serce_asr_free(a), NULL;
    float *frame = fftwf_malloc(sizeof(float) * N_FFT);
    fftwf_complex *spec = fftwf_malloc(sizeof(float) * 2 * N_BINS);
    if (frame && spec) a->fft = fftwf_plan_dft_r2c_1d(N_FFT, frame, spec, FFTW_ESTIMATE);
    fftwf_free(frame), fftwf_free(spec);
    if (!a->fft) return snprintf(err, errlen, "cannot set up the FFT"), serce_asr_free(a), NULL;
    return a;
}

void serce_asr_free(serce_asr *a) {
    if (!a) return;
    if (a->fft) fftwf_destroy_plan(a->fft);
    free(a->bpe_buf);
    serce_free_owned(a->owned, a->n_owned);
    free(a->data);
    free(a);
}

int serce_asr_bilingual(const serce_asr *a) { return a && a->has_bridge != 0; }

/* ---------------------------------------------------------------- features */

/* ASR.features for one utterance: power spectrogram (512-point frames centered on every 160th sample, reflect
 * padding, the 400-sample window centered in the frame, 256 zeros appended to the audio first), HTK mel bands,
 * log(mel + 1e-6), then each band normalized over the utterance. feats: F x 80, F = n / 160 + 1. */
static int features(const serce_asr *a, const float *pcm, size_t n, int F, float *feats) {
    float *frame = fftwf_malloc(sizeof(float) * N_FFT);
    fftwf_complex *spec = fftwf_malloc(sizeof(fftwf_complex) * N_BINS);
    if (!frame || !spec) return fftwf_free(frame), fftwf_free(spec), -1;
    const long L = (long)n + 256; /* the zero-extended signal; reflect padding mirrors it at both ends */
    float scale = 1.0f;
    if (a->inter_bottle && n) { /* ASR.features: gain normalization is part of the BPE model's training. */
        double ss = 0.0;
        for (size_t i = 0; i < n; i++) ss += (double)pcm[i] * pcm[i];
        const float rms = (float)sqrt(ss / (double)n);
        if (rms > 1e-5f) scale = fminf(0.1f / rms, 100.0f);
    }
    for (int t = 0; t < F; t++) {
        memset(frame, 0, sizeof(float) * N_FFT);
        for (int i = 0; i < WIN; i++) {
            long p = (long)t * HOP - N_FFT / 2 + (N_FFT - WIN) / 2 + i;
            if (p < 0) p = -p;
            if (p >= L) p = 2 * (L - 1) - p;
            frame[(N_FFT - WIN) / 2 + i] = (p < (long)n ? pcm[p] * scale : 0.0f) * a->window[i];
        }
        fftwf_execute_dft_r2c(a->fft, frame, spec);
        float *m = feats + (size_t)t * N_MELS;
        memset(m, 0, sizeof(float) * N_MELS);
        if (a->mel_sparse) {
            for (int k = 0; k < N_BINS; k++) {
                const float pw = spec[k][0] * spec[k][0] + spec[k][1] * spec[k][1];
                m[a->mel_idx[k][0]] += pw * a->mel_w[k][0];
                m[a->mel_idx[k][1]] += pw * a->mel_w[k][1];
            }
        } else {
            for (int k = 0; k < N_BINS; k++) {
                const float pw = spec[k][0] * spec[k][0] + spec[k][1] * spec[k][1], *fb = a->mel_fb + (size_t)k * N_MELS;
                for (int b = 0; b < N_MELS; b++) m[b] += pw * fb[b];
            }
        }
        for (int b = 0; b < N_MELS; b++) m[b] = logf(m[b] + 1e-6f);
    }
    fftwf_free(frame), fftwf_free(spec);
    for (int b = 0; b < N_MELS; b++) {
        double mean = 0.0, var = 0.0;
        for (int t = 0; t < F; t++) mean += feats[(size_t)t * N_MELS + b];
        mean /= F;
        for (int t = 0; t < F; t++) var += (feats[(size_t)t * N_MELS + b] - mean) * (feats[(size_t)t * N_MELS + b] - mean);
        float sd = (float)sqrt(var / F);
        if (sd < 1e-3f) sd = 1e-3f;
        for (int t = 0; t < F; t++) feats[(size_t)t * N_MELS + b] = (feats[(size_t)t * N_MELS + b] - (float)mean) / sd;
    }
    return 0;
}

/* ---------------------------------------------------------------- network */

/* The two GELU'd 3x3 convolutions (stride 2 in time and frequency, then 2 in frequency) and the input projection:
 * feats (F x 80) -> x (T x D), T = (F - 1) / 2 + 1. s1: T x 40 x SUB, s2: T x SUB*20 (channel-major per frame). */
static void front_end(const serce_asr *a, const float *feats, int F, int T, float *s1, float *s2, float *x) {
    for (int t = 0; t < T; t++)
        for (int f = 0; f < 40; f++) {
            float *y = s1 + ((size_t)t * 40 + f) * SUB;
            memcpy(y, a->sub1_b, sizeof(float) * SUB);
            for (int kh = 0; kh < 3; kh++) {
                const int r = 2 * t + kh - 1;
                if (r < 0 || r >= F) continue;
                for (int kw = 0; kw < 3; kw++) {
                    const int c = 2 * f + kw - 1;
                    if (c < 0 || c >= N_MELS) continue;
                    const float v = feats[(size_t)r * N_MELS + c], *w = a->sub1_w + (kh * 3 + kw) * SUB;
                    for (int o = 0; o < SUB; o++) y[o] += v * w[o];
                }
            }
        }
    gelu_all(s1, (size_t)T * 40 * SUB);
    enum { SUB2_IN = 9 * SUB, SUB2_BLK = 2 };
    float *patch = malloc(sizeof(float) * SUB2_BLK * 20 * SUB2_IN);
    float *acc = malloc(sizeof(float) * SUB2_BLK * 20 * SUB);
    if (patch && acc) {
        for (int t0 = 0; t0 < T; t0 += SUB2_BLK) {
            const int bn = T - t0 < SUB2_BLK ? T - t0 : SUB2_BLK;
            const int rows = bn * 20;
            for (int b = 0; b < bn; b++) {
                const int t = t0 + b;
                for (int f = 0; f < 20; f++) {
                    float *dst = patch + (size_t)(b * 20 + f) * SUB2_IN;
                    for (int kh = 0; kh < 3; kh++) {
                        const int r = t + kh - 1;
                        float *dk = dst + kh * 3 * SUB;
                        if (r < 0 || r >= T) {
                            memset(dk, 0, sizeof(float) * 3 * SUB);
                            continue;
                        }
                        const float *sr = s1 + (size_t)r * 40 * SUB;
                        const int c0 = 2 * f - 1;
                        if (c0 >= 0 && c0 + 3 <= 40) {
                            memcpy(dk, sr + (size_t)c0 * SUB, sizeof(float) * 3 * SUB);
                        } else {
                            for (int kw = 0; kw < 3; kw++) {
                                const int c = c0 + kw;
                                if (c >= 0 && c < 40)
                                    memcpy(dk + kw * SUB, sr + (size_t)c * SUB, sizeof(float) * SUB);
                                else
                                    memset(dk + kw * SUB, 0, sizeof(float) * SUB);
                            }
                        }
                    }
                }
            }
            linear_packed_add(a->sub2_w, SUB2_IN, 0, SUB2_IN, SUB, patch, rows, acc, a->sub2_b, 0);
            gelu_all(acc, (size_t)rows * SUB);
            for (int b = 0; b < bn; b++) {
                float *dst = s2 + (size_t)(t0 + b) * SUB * 20;
                for (int f = 0; f < 20; f++) {
                    const float *ar = acc + (size_t)(b * 20 + f) * SUB;
                    for (int o = 0; o < SUB; o++) dst[o * 20 + f] = ar[o];
                }
            }
        }
    } else {
        float row[SUB2_IN], out[SUB];
        for (int t = 0; t < T; t++)
            for (int f = 0; f < 20; f++) {
                for (int kh = 0; kh < 3; kh++) {
                    const int r = t + kh - 1;
                    float *dk = row + kh * 3 * SUB;
                    if (r < 0 || r >= T) {
                        memset(dk, 0, sizeof(float) * 3 * SUB);
                        continue;
                    }
                    const float *sr = s1 + (size_t)r * 40 * SUB;
                    for (int kw = 0; kw < 3; kw++) {
                        const int c = 2 * f + kw - 1;
                        if (c >= 0 && c < 40)
                            memcpy(dk + kw * SUB, sr + (size_t)c * SUB, sizeof(float) * SUB);
                        else
                            memset(dk + kw * SUB, 0, sizeof(float) * SUB);
                    }
                }
                linear_packed_add(a->sub2_w, SUB2_IN, 0, SUB2_IN, SUB, row, 1, out, a->sub2_b, 0);
                gelu_all(out, SUB);
                for (int o = 0; o < SUB; o++) s2[(size_t)t * SUB * 20 + o * 20 + f] = out[o];
            }
    }
    free(patch), free(acc);
    linear(&a->inp, s2, T, x);
}

/* The causal predictor only needs one new row per piece. Keep the unrotated projections and convolution
 * inputs of each loop. Rotary attention depends only on relative positions, so the window may start at zero. */
typedef struct {
    float qkv[PRED_WINDOW * 3 * MAX_PRED], conv[LOOP_KERNEL * MAX_PRED];
} history_t;

/* Add the newest row of scratch to the history, then put the whole current window in scratch. */
static int window_push(float *history, float *scratch, int length, int cap, int dim) {
    const size_t row = sizeof(float) * dim;
    if (length > cap) {
        memmove(history, history + dim, (cap - 1) * row);
        length = cap;
    }
    memcpy(history + (length - 1) * dim, scratch, row);
    memcpy(scratch, history, length * row);
    return length;
}

/* Encoder: all length rows. Predictor: only the newest row, with its causal history. */
static void looped_step(const looped_t *b, int l, int heads, float *x, int length, history_t *past, scratch_t *s) {
    const int dim = b->norm1.dim, T = past ? 1 : length;
    const size_t n = (size_t)T * dim;
    layer_norm(&b->norm1, x, T, s->h);
    linear(&b->qkv[l], s->h, T, s->qkv);
    const int w = past ? window_push(past->qkv, s->qkv, length, PRED_WINDOW, 3 * dim) : T;
    rope_qk(s->qkv, w, 3 * dim, dim, heads);
    attention(s->qkv, w, dim, heads, past ? PRED_WINDOW - 1 : WINDOW_HALF, past ? 0 : WINDOW_HALF, s->att, s->scores, NULL);
    linear(&b->proj[l], s->att + (w - T) * dim, T, s->tmp);
    add(x, s->tmp, n);

    layer_norm(&b->norm_c, x, T, s->h);
    const int k = past ? window_push(past->conv, s->h, length, LOOP_KERNEL, dim) : T;
    dwconv_pad(&b->dw, s->h, k, past ? LOOP_KERNEL - 1 : LOOP_KERNEL / 2, s->att);
    float *conv = s->att + (k - T) * dim;
    gelu_all(conv, n);
    linear(&b->pw[l], conv, T, s->tmp);
    add(x, s->tmp, n);

    layer_norm(&b->norm2, x, T, s->h);
    serce_ffn_gelu_gated(&b->fc1[l], &b->fc2[l], s->h, x, NULL, 0.0f, NULL, NULL, T, x);
}

/* ASR.forward: x (T x D, the front end's output) -> normalized encoder output in place. */
static void encoder(const serce_asr *a, float *x, int T, scratch_t *s) {
    enc_block(&a->first, x, T, a->heads, s);
    for (int l = 0; l < a->loops; l++) {
        looped_step(&a->looped, l, a->heads, x, T, NULL, s);
        if ((l % 2 == 1) && (l < a->loops - 1)) { /* self-conditioning: x += inter_proj(softmax(CTC logits)) */
            layer_norm(&a->norm, x, T, s->h);
            linear(&a->out, s->h, T, s->big);
            for (int t = 0; t < T; t++) {
                float *p = s->big + (size_t)t * a->vocab;
#ifdef SERCE_SCALAR_KERNEL
                float best = p[0], sum = 0.0f;
                for (int k = 1; k < a->vocab; k++) best = p[k] > best ? p[k] : best;
                for (int k = 0; k < a->vocab; k++) sum += (p[k] = expf_nn(p[k] - best));
                const float inv_sum = 1.0f / sum;
#else
                const float best = max_f32(p, a->vocab);
                for (int k = 0; k < a->vocab; k++) p[k] = expf_neg_nn(p[k] - best);
                const float inv_sum = 1.0f / sum_f32(p, a->vocab);
#endif
                for (int k = 0; k < a->vocab; k++) p[k] *= inv_sum;
            }
            if (a->inter_bottle) {
                linear(&a->inter_proj0, s->big, T, s->qkv);
                linear(&a->inter_proj1, s->qkv, T, s->tmp);
            } else {
                linear(&a->inter_proj, s->big, T, s->tmp);
            }
            add(x, s->tmp, (size_t)T * a->d);
        }
    }
    if (a->has_bridge) enc_block(&a->bridge, x, T, a->heads, s);
    enc_block(&a->last, x, T, a->heads, s);
    layer_norm(&a->norm, x, T, x);
}

static int argmax(const float *v, int n) {
    int k = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[k]) k = i;
    return k;
}

typedef struct {
    char *s;
    size_t len, cap;
} str_t;

static int str_add(str_t *b, const char *p) {
    const size_t n = strlen(p);
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 256;
        while (cap < b->len + n + 1) cap *= 2;
        char *g = realloc(b->s, cap);
        if (!g) return -1;
        b->s = g, b->cap = cap;
    }
    memcpy(b->s + b->len, p, n + 1);
    b->len += n;
    return 0;
}

typedef struct {
    history_t past[MAX_PRED_LOOPS];
    float pred[MAX_PRED], score;
    uint16_t *ids;
    int len, frame, emitted; /* pieces in the prefix, current 40 ms frame, pieces on this frame */
} hypothesis_t;

static void predict(const serce_asr *a, hypothesis_t *h, int id, scratch_t *s) {
    float x[MAX_PRED];
    memcpy(x, a->embed + (size_t)id * a->pred_dim, sizeof(float) * a->pred_dim);
    for (int l = 0; l < a->pred_loops; l++) looped_step(&a->pred, l, a->heads, x, h->len + 1, &h->past[l], s);
    linear(&a->pred_proj, x, 1, h->pred);
}

/* All active paths have consumed the same number of frames plus pieces. Two can yield the same next prefix
 * only by emitting the last piece on one and a blank on the other. Sum their probabilities before pruning. */
static void merge_prefixes(const hypothesis_t *beam, int count, int vocab, float *scores) {
    for (int i = 0; i < count; i++)
        for (int j = 0; j < count; j++) {
            const hypothesis_t *a = &beam[i], *b = &beam[j];
            if (a->len + 1 != b->len || a->frame != b->frame + 1 || memcmp(a->ids, b->ids, (size_t)a->len * sizeof(uint16_t))) continue;
            float *extend = &scores[i * vocab + b->ids[a->len]], *blank = &scores[j * vocab];
            if (!isfinite(*extend)) continue;
            *blank = fmaxf(*blank, *extend) + log1pf(expf(-fabsf(*blank - *extend)));
            *extend = -INFINITY;
        }
}

/* Alignment-length synchronous transducer search. The blank advances time, a piece advances the predictor.
 * Completed paths remain in the beam without accumulating further cost. All state belongs to this utterance. */
static int transducer(const serce_asr *a, const float *enc, int T, scratch_t *s, str_t *out) {
    const int P = a->pred_dim, frames = (T + 1) / 2, cap = frames * MAX_SYMBOLS;
    float *e = malloc(sizeof(float) * (size_t)T * P);
    float *scores = malloc(sizeof(float) * BEAM * (size_t)a->vocab);
    float *logits = malloc(sizeof(float) * BEAM * (size_t)a->vocab);
    hypothesis_t *paths = calloc(2 * BEAM, sizeof *paths);
    uint16_t *ids = malloc(2 * BEAM * (size_t)cap * sizeof(uint16_t));
    if (!e || !scores || !logits || !paths || !ids) return free(e), free(scores), free(logits), free(paths), free(ids), -1;
    linear(&a->enc_proj, enc, T, e);
    for (int t = 0; t < frames; t++) /* average pairs in place, zero padding an odd final frame */
        for (int c = 0; c < P; c++)
            e[t * P + c] = (e[2 * t * P + c] + (2 * t + 1 < T ? e[(2 * t + 1) * P + c] : 0)) * 0.5f;

    hypothesis_t *cur = paths, *next = paths + BEAM;
    int count = 1;
    cur->ids = ids;
    predict(a, cur, 0, s); /* blank is the start symbol */
    for (int step = 0; step < frames + cap; step++) {
        int active = 0, act_idx[BEAM];
        float H[BEAM * MAX_PRED];
        for (int i = 0; i < count; i++) {
            const hypothesis_t *b = &cur[i];
            float *v = scores + i * a->vocab;
            if (b->frame == frames) {
                v[0] = b->score;
                for (int j = 1; j < a->vocab; j++) v[j] = -INFINITY;
                continue;
            }
            float *h = H + (size_t)active * P;
            const float *ef = e + (size_t)b->frame * P;
            for (int c = 0; c < P; c++) h[c] = tanhf(ef[c] + b->pred[c]);
            act_idx[active++] = i;
        }
        if (!active) break;
        linear(&a->tr_out, H, active, logits);
        for (int k = 0; k < active; k++) {
            const int i = act_idx[k];
            const hypothesis_t *b = &cur[i];
            float *lv = logits + (size_t)k * a->vocab, *v = scores + (size_t)i * a->vocab;
#ifdef SERCE_SCALAR_KERNEL
            float peak = lv[0], sum = 0.0f;
            for (int j = 1; j < a->vocab; j++)
                if (lv[j] > peak) peak = lv[j];
            for (int j = 0; j < a->vocab; j++) sum += (v[j] = expf_nn(lv[j] - peak));
#else
            const float peak = max_f32(lv, a->vocab);
            for (int j = 0; j < a->vocab; j++) v[j] = expf_neg_nn(lv[j] - peak);
            const float sum = sum_f32(v, a->vocab);
#endif
            const float norm = peak + logf(sum);
            for (int j = 0; j < a->vocab; j++)
                v[j] = j && b->emitted == MAX_SYMBOLS ? -INFINITY : b->score + (lv[j] - norm);
        }
        merge_prefixes(cur, count, a->vocab, scores);
        float top_val[BEAM];
        int top_idx[BEAM], kept = 0;
        const int total = count * a->vocab;
        float cutoff = -INFINITY;
        for (int idx = 0; idx < total; idx++) {
            const float val = scores[idx];
            if (!isfinite(val)) continue;
            if (kept == BEAM && val <= cutoff) continue;
            int pos = kept < BEAM ? kept++ : BEAM - 1;
            while (pos > 0 && val > top_val[pos - 1]) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                pos--;
            }
            top_val[pos] = val;
            top_idx[pos] = idx;
            if (kept == BEAM) cutoff = top_val[BEAM - 1];
        }
        for (int k = 0; k < kept; k++) {
            const int best = top_idx[k], id = best % a->vocab;
            hypothesis_t *b = &next[k];
            *b = cur[best / a->vocab];
            uint16_t *dst = ids + (size_t)(b - paths) * cap;
            memcpy(dst, b->ids, (size_t)b->len * sizeof(uint16_t));
            b->ids = dst;
            b->score = top_val[k];
            if (id) {
                b->ids[b->len++] = (uint16_t)id;
                b->emitted++;
                predict(a, b, id, s);
            } else if (b->frame < frames) {
                b->frame++;
                b->emitted = 0;
            }
        }
        if (!kept) return free(e), free(scores), free(logits), free(paths), free(ids), -1;
        count = kept;
        hypothesis_t *tmp = cur;
        cur = next, next = tmp;
    }
    int rc = 0;
    for (int i = 0; i < cur->len && !rc; i++) {
        const char *piece = a->pieces[cur->ids[i]];
        if (a->bpe_buf && out->len == 0 && piece[0] == ' ') piece++;
        rc = str_add(out, piece);
    }
    free(e), free(scores), free(logits), free(paths), free(ids);
    return rc;
}

char *serce_asr_recognize(const serce_asr *a, const float *pcm, size_t n, serce_asr_debug *dbg) {
    fast_floats();
    if (n > MAX_SAMPLES || (n && !pcm)) return NULL;
    /* The language model can emit words on a completely silent piece of a long recording. */
    size_t first = 0;
    while (first < n && pcm[first] == 0) first++;
    if (first == n && !dbg) return calloc(1, 1);
    const int F = (int)(n / HOP) + 1, T = (F - 1) / 2 + 1;
    const int wd = a->d > a->pred_dim ? a->d : a->pred_dim;
    int wb = 4 * wd;
    if (a->ffn > wb) wb = a->ffn;
    if (a->vocab > wb) wb = a->vocab;
    const size_t rows = T > PRED_WINDOW ? (size_t)T : PRED_WINDOW;
    const size_t fe_bytes = (dbg ? 0 : serce_align64(sizeof(float) * (size_t)F * N_MELS)) +
                            serce_align64(sizeof(float) * (size_t)T * 40 * SUB) +
                            serce_align64(sizeof(float) * (size_t)T * SUB * 20);
    const size_t att_n = 4 * (size_t)T * (size_t)(a->d / a->heads) + (size_t)T * (size_t)T;
    const size_t enc_bytes = serce_align64(sizeof(float) * rows * wd) +
                             serce_align64(sizeof(float) * rows * 3 * wd) +
                             serce_align64(sizeof(float) * rows * wd) +
                             serce_align64(sizeof(float) * rows * wb) +
                             serce_align64(sizeof(float) * rows * wd) +
                             serce_align64(sizeof(float) * rows) +
                             serce_align64(sizeof(float) * att_n);
    const size_t pers_bytes = dbg ? 0 : serce_align64(sizeof(float) * (size_t)T * a->d);
    const size_t arena_cap = pers_bytes + (fe_bytes > enc_bytes ? fe_bytes : enc_bytes);
    void *arena_raw = fftwf_malloc(arena_cap + 64);
    serce_arena_t arena = {
        .base = arena_raw ? (unsigned char *)(((uintptr_t)arena_raw + 63u) & ~(uintptr_t)63u) : NULL,
        .used = 0,
        .cap = arena_cap,
    };
    float *x = dbg ? malloc(sizeof(float) * (size_t)T * a->d)
                   : serce_arena_alloc(&arena, sizeof(float) * (size_t)T * a->d);
    const size_t work_mark = serce_arena_mark(&arena);
    float *feats = dbg ? malloc(sizeof(float) * (size_t)F * N_MELS)
                       : serce_arena_alloc(&arena, sizeof(float) * (size_t)F * N_MELS);
    float *s1 = serce_arena_alloc(&arena, sizeof(float) * (size_t)T * 40 * SUB);
    float *s2 = serce_arena_alloc(&arena, sizeof(float) * (size_t)T * SUB * 20);
    str_t text = {0}, ctc = {0};
    int ok = arena_raw && feats && x && s1 && s2 && !str_add(&text, "") && features(a, pcm, n, F, feats) == 0;
    if (ok) {
        front_end(a, feats, F, T, s1, s2, x);
        serce_arena_reset(&arena, work_mark);
        scratch_t s = {
            serce_arena_alloc(&arena, sizeof(float) * rows * wd),
            serce_arena_alloc(&arena, sizeof(float) * rows * 3 * wd),
            serce_arena_alloc(&arena, sizeof(float) * rows * wd),
            serce_arena_alloc(&arena, sizeof(float) * rows * wb),
            serce_arena_alloc(&arena, sizeof(float) * rows * wd),
            serce_arena_alloc(&arena, sizeof(float) * rows),
            serce_arena_alloc(&arena, sizeof(float) * att_n),
        };
        ok = s.h && s.qkv && s.att && s.big && s.tmp && s.scores && s.att_work;
        if (ok) {
            encoder(a, x, T, &s);
            if (first < n) ok = transducer(a, x, T, &s, &text) == 0;
        }
        if (ok && dbg) {
            linear(&a->out, x, T, s.big); /* CTC best path: merge repeats, drop blanks */
            ok = !str_add(&ctc, "");
            for (int t = 0, prev = 0; ok && first < n && t < T; t++) {
                const int id = argmax(s.big + (size_t)t * a->vocab, a->vocab);
                if (id != prev && id != 0) {
                    const char *piece = a->pieces[id];
                    if (a->bpe_buf && ctc.len == 0 && piece[0] == ' ') piece++;
                    ok = !str_add(&ctc, piece);
                }
                prev = id;
            }
            dbg->feats = feats, dbg->frames = F, feats = NULL;
            dbg->enc = x, dbg->enc_frames = T, x = NULL;
            dbg->ctc = ctc.s, ctc.s = NULL;
        }
    }
    if (dbg) free(feats), free(x);
    free(ctc.s);
    fftwf_free(arena_raw);
    if (!ok) return free(text.s), NULL;
    return text.s;
}

/* ---------------------------------------------------------------- long audio */

long serce_asr_transcribe(const serce_asr *a, const float *pcm, size_t n, serce_asr_piece **pieces) {
    const size_t win = SR / 5, step = SR / 100;
    long cap = 4, count = 0;
    serce_asr_piece *p = malloc(sizeof *p * cap);
    for (size_t start = 0; p && (start < n || count == 0);) {
        size_t end = n;
        if (n - start > SERCE_ASR_MAX_PIECE) { /* k pieces of `ideal` would fit: cut within 40% of that */
            const size_t rest = n - start, k = (rest + SERCE_ASR_MAX_PIECE - 1) / SERCE_ASR_MAX_PIECE, ideal = rest / k;
            const size_t hi = start + (ideal * 14 / 10 < SERCE_ASR_MAX_PIECE ? ideal * 14 / 10 : SERCE_ASR_MAX_PIECE);
            double best = INFINITY;
            end = hi;
            for (size_t c = start + ideal * 6 / 10; c + win / 2 <= hi; c += step) {
                double e = 0.0;
                for (size_t i = c - win / 2; i < c + win / 2; i++) e += (double)pcm[i] * pcm[i];
                if (e < best) best = e, end = c;
            }
        }
        if (count == cap) {
            serce_asr_piece *g = realloc(p, sizeof *p * (cap *= 2));
            if (!g) break;
            p = g;
        }
        p[count] = (serce_asr_piece){start, end, serce_asr_recognize(a, pcm + start, end - start, NULL)};
        if (!p[count++].text) return serce_asr_pieces_free(p, count), -1;
        start = end;
    }
    if (!p || (count && p[count - 1].end != n) || !count) return serce_asr_pieces_free(p, count), -1;
    *pieces = p;
    return count;
}

void serce_asr_pieces_free(serce_asr_piece *p, long n) {
    for (long i = 0; p && i < n; i++) free(p[i].text);
    free(p);
}

char *serce_asr_join(const serce_asr_piece *p, long n) {
    str_t s = {0};
    if (str_add(&s, "")) return NULL;
    for (long i = 0; i < n; i++)
        if (*p[i].text && ((s.len && str_add(&s, " ")) || str_add(&s, p[i].text))) return free(s.s), NULL;
    return s.s;
}

/* ---------------------------------------------------------------- live endpointing (see serce_listener_new) */

#define FRAME (SR / 50)  /* 20 ms */
#define PREROLL 15       /* frames kept from before the start */
#define START 3          /* speech frames that start an utterance */
#define END 35           /* non-speech frames that end it */
#define TAIL 10          /* non-speech frames kept at its end */
#define MIN_SPEECH 10    /* speech frames an utterance needs to be recognized */
#define PARTIAL_EVERY 25 /* frames between partial results, or 1/8 of the utterance: a partial recognizes all of it,
                          * so they take under 1/5 of a core at any length */
#define START_DB 12.0f   /* above the noise floor: starts an utterance */
#define KEEP_DB 6.0f     /* keeps it going */
#define GATE_DB -55.0f   /* and above this level */
#define FLOOR_FRAMES 150 /* the noise floor: the quietest of the last 3 s of frames */
#define SILENT_DB -85.0f /* digital silence (zeros, 1-2 bit dither) is no noise level: left out of the floor */

struct serce_listener {
    const serce_asr *asr;
    serce_text_fn fn;
    void *ctx;
    int partials, failed, partial_due;
    float levels[FLOOR_FRAMES]; /* dB of the last non-silent frames, a ring */
    int n_levels, at_level;
    int in_speech, run, quiet, speech;
    float *buf; /* the utterance so far, or the pre-roll */
    size_t len, cap, partial_at;
    float frame[FRAME]; /* input not yet a whole frame */
    int pending;
};

/* Recognizes the utterance (its trailing silence cut to TAIL frames) and reports it; back to waiting. */
static void finish(serce_listener *L) {
    const size_t cut = L->quiet > TAIL ? (size_t)(L->quiet - TAIL) * FRAME : 0;
    char *text = L->speech >= MIN_SPEECH ? serce_asr_recognize(L->asr, L->buf, L->len - (cut < L->len ? cut : 0), NULL)
                                         : calloc(1, 1);
    if (!text) L->failed = 1;
    else L->fn(L->ctx, text, 1);
    free(text);
    L->in_speech = L->run = L->quiet = L->speech = L->partial_due = 0;
    L->len = 0;
}

static int feed_frame(serce_listener *L, const float *x) {
    double e = 0.0;
    for (int i = 0; i < FRAME; i++) e += (double)x[i] * x[i];
    const float db = (float)(10.0 * log10(e / FRAME + 1e-10));
    float floor_db = INFINITY; /* nothing heard yet: nothing is speech */
    for (int i = 0; i < L->n_levels; i++) floor_db = fminf(floor_db, L->levels[i]);
    const int speech = db > floor_db + (L->in_speech ? KEEP_DB : START_DB) && db > GATE_DB;
    if (db > SILENT_DB) { /* speech has quiet frames within 3 s, so the floor follows rising noise even mid-speech */
        L->levels[L->at_level] = db, L->at_level = (L->at_level + 1) % FLOOR_FRAMES;
        if (L->n_levels < FLOOR_FRAMES) L->n_levels++;
    }
    if (L->len + FRAME > L->cap) {
        float *g = realloc(L->buf, sizeof(float) * (L->len + FRAME) * 2);
        if (!g) return -1;
        L->buf = g, L->cap = (L->len + FRAME) * 2;
    }
    memcpy(L->buf + L->len, x, sizeof(float) * FRAME);
    L->len += FRAME;
    if (!L->in_speech) {
        L->run = speech ? L->run + 1 : 0;
        if (L->run >= START) {
            L->in_speech = 1, L->speech = L->run, L->partial_at = L->len;
        } else if (L->len > (size_t)(PREROLL + START - 1) * FRAME) { /* PREROLL frames before the START ones */
            memmove(L->buf, L->buf + FRAME, sizeof(float) * (L->len - FRAME));
            L->len -= FRAME;
        }
        return 0;
    }
    if (speech) L->quiet = 0, L->speech++;
    else L->quiet++;
    if (L->quiet >= END || L->len + FRAME > SERCE_ASR_MAX_PIECE) finish(L);
    else if (L->partials && L->len - L->partial_at >= (size_t)PARTIAL_EVERY * FRAME && L->len - L->partial_at >= L->len / 8)
        L->partial_due = 1;
    return L->failed ? -1 : 0;
}

serce_listener *serce_listener_new(const serce_asr *a, int partials, serce_text_fn fn, void *ctx) {
    serce_listener *L = calloc(1, sizeof *L);
    if (L) L->asr = a, L->partials = partials, L->fn = fn, L->ctx = ctx;
    return L;
}

int serce_listener_feed(serce_listener *L, const float *pcm, size_t n) {
    for (size_t i = 0; i < n && !L->failed;) {
        const size_t k = n - i < (size_t)(FRAME - L->pending) ? n - i : (size_t)(FRAME - L->pending);
        memcpy(L->frame + L->pending, pcm + i, sizeof(float) * k);
        L->pending += (int)k, i += k;
        if (L->pending == FRAME && feed_frame(L, L->frame)) L->failed = 1;
        if (L->pending == FRAME) L->pending = 0;
    }
    if (L->partial_due && !L->failed) { /* one per call: behind, the caller feeds bigger blocks, so fewer of them */
        char *text = serce_asr_recognize(L->asr, L->buf, L->len, NULL);
        if (text) L->fn(L->ctx, text, 0);
        free(text);
        L->partial_at = L->len, L->partial_due = 0;
    }
    return L->failed ? -1 : 0;
}

int serce_listener_end(serce_listener *L) {
    if (L->in_speech && !L->failed) finish(L);
    return L->failed ? -1 : 0;
}

void serce_listener_free(serce_listener *L) {
    if (L) free(L->buf), free(L);
}


/* ---------------------------------------------------------------- resampling */

/* torchaudio's _get_sinc_resample_kernel is w phases of 2 * width + o taps convolved with stride o over the
 * zero-padded input. Phase j is zero outside |i - c_j| < width (c_j = width + j * o / w), so only those taps are kept:
 * phase j reads input k * o + lo[j] - width + t for t < span. Taps are computed in double from torch's float32 phase
 * offsets -j / w (torch computes all of it in float32 for float32 input: common rates agree to ~2e-5, the oddest
 * ratios to ~3e-3). */
struct serce_resampler {
    long o, w, width, span; /* w outputs per o inputs; o == w: the input unchanged, as torchaudio returns it */
    long *lo;
    float *kern; /* w x span */
    float *x;    /* input from absolute sample x0 on */
    size_t xlen, xcap;
    long long x0, n_in, k; /* k: the next block of w outputs */
    float *out;
    size_t len, cap;
};

static long gcd(long x, long y) {
    while (y) {
        const long r = x % y;
        x = y, y = r;
    }
    return x;
}

static int grow(float **p, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t c = *cap ? *cap : 4096;
    while (c < need) c *= 2;
    float *g = realloc(*p, sizeof(float) * c);
    if (!g) return -1;
    return *p = g, *cap = c, 0;
}

serce_resampler *serce_resampler_new(int sr_in, int sr_out) {
    if (sr_in <= 0 || sr_out <= 0) return NULL;
    const long g = gcd(sr_in, sr_out), o = sr_in / g, w = sr_out / g;
    if (o > 100000 || w > 100000) return NULL; /* coprime odd rates: as many phases */
    serce_resampler *r = calloc(1, sizeof *r);
    if (!r || o == w) return r ? (r->o = r->w = 1, r) : NULL;
    const double base = (double)(o < w ? o : w) * 0.99, scale = base / (double)o;
    r->o = o, r->w = w, r->width = (long)ceil(6.0 * (double)o / base), r->span = 2 * r->width + 2;
    r->lo = malloc(sizeof(long) * (size_t)w);
    r->kern = malloc(sizeof(float) * (size_t)(w * r->span));
    if (!r->lo || !r->kern) return serce_resampler_free(r), NULL;
    for (long j = 0; j < w; j++) {
        const double f = (double)((float)-j / (float)w);
        r->lo[j] = (long)floor((double)r->width - f * (double)o) - r->width;
        for (long t = 0; t < r->span; t++) {
            double x = (f + (double)(r->lo[j] + t - r->width) / (double)o) * base;
            x = x < -6.0 ? -6.0 : x > 6.0 ? 6.0 : x;
            const double c = cos(x * M_PI / 6.0 / 2.0), win = c * c, xp = x * M_PI;
            r->kern[j * r->span + t] = (float)((xp == 0.0 ? 1.0 : sin(xp) / xp) * (win * scale));
        }
    }
    return r;
}

/* torchaudio's output length: ceil(w * n / o) taken in float32 (so a sample off past 2^24, or for ratios with a
 * fraction under float32's resolution), at most what the convolution makes. */
static long long resampled_length(long long n, long o, long w) {
    const long long t = (long long)ceilf((float)((double)(w * n) / (double)o)), most = (n / o + 1) * w;
    return t < most ? t : most;
}

/* Every block whose input is all here (or, at the end, every output torchaudio makes), then drops spent input. */
static int resampler_run(serce_resampler *r, int last) {
    const long long target = last ? resampled_length(r->n_in, r->o, r->w) : LLONG_MAX;
    const long long reach = r->lo[r->w - 1] + r->span - r->width; /* input past a block's start that it reads */
    for (; r->k * r->w < target && (last || r->k * r->o + reach <= r->n_in); r->k++) {
        if (grow(&r->out, &r->cap, r->len + (size_t)r->w)) return -1;
        for (long j = 0; j < r->w && r->k * r->w + j < target; j++) {
            const float *kj = r->kern + j * r->span;
            const long long s0 = r->k * r->o + r->lo[j] - r->width;
            float acc = 0.0f;
            for (long t = 0; t < r->span; t++)
                if (s0 + t >= 0 && s0 + t < r->n_in) acc += r->x[s0 + t - r->x0] * kj[t];
            r->out[r->len++] = acc;
        }
    }
    if (last && (long long)r->len > target) r->len = (size_t)target; /* float32 rounding can land below what's made */
    const long long keep = r->k * r->o + r->lo[0] - r->width; /* where the next block starts reading */
    if (keep > r->x0) {
        const size_t d = (size_t)(keep - r->x0) < r->xlen ? (size_t)(keep - r->x0) : r->xlen;
        memmove(r->x, r->x + d, sizeof(float) * (r->xlen - d));
        r->x0 += (long long)d, r->xlen -= d;
    }
    return 0;
}

int serce_resampler_push(serce_resampler *r, const float *in, size_t n) {
    if (!n) return 0;
    if (r->o == r->w) {
        if (grow(&r->out, &r->cap, r->len + n)) return -1;
        memcpy(r->out + r->len, in, sizeof(float) * n);
        return r->len += n, 0;
    }
    if (grow(&r->x, &r->xcap, r->xlen + n)) return -1;
    memcpy(r->x + r->xlen, in, sizeof(float) * n);
    r->xlen += n, r->n_in += (long long)n;
    return resampler_run(r, 0);
}

int serce_resampler_finish(serce_resampler *r, float **out, size_t *n_out) {
    if ((r->o != r->w && resampler_run(r, 1)) || grow(&r->out, &r->cap, 1)) return -1;
    *out = r->out, *n_out = r->len;
    r->out = NULL, r->len = r->cap = 0;
    return 0;
}

void serce_resampler_free(serce_resampler *r) {
    if (r) free(r->lo), free(r->kern), free(r->x), free(r->out), free(r);
}

int serce_resample(const float *in, size_t n, int sr_in, int sr_out, float **out, size_t *n_out) {
    serce_resampler *r = serce_resampler_new(sr_in, sr_out);
    const int rc = !r || serce_resampler_push(r, in, n) || serce_resampler_finish(r, out, n_out) ? -1 : 0;
    serce_resampler_free(r);
    return rc;
}
