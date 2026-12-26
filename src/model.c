/* Serce forward pass in plain C (see model.h). Layer by layer this follows main.py: ConformerLiteBlock,
 * VariancePredictor, LoopedSWADecoderBlock (LoRA merged per loop by the exporter), ConvNeXtISTFTVocoder with the
 * v5.2 minimum-phase harmonic source. The STFT/iSTFT pair is exactly a 1200-point rfft/irfft with Hann windows, so
 * it runs on FFTW instead of the PyTorch model's (2F x 1200) basis matrices. tests/run_tests.c checks the output
 * against PyTorch references (tests/make_parity.py). */
#include "generator.h"
#include "language.h"
#include "model.h"
#include "nn.h"
#include "text.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fftw3.h>

#define ENC 96
#define DEC 120
#define HEADS 4
#define SPK_BN_MAX 96
#define VOC 96
#define N_FFT 1200
#define N_FREQ (N_FFT / 2 + 1)
#define N_ENV 128
#define N_APER 16
#define VOC_OUT (N_ENV + 2 + N_APER)
#define LOOPS 4
#define WINDOW_HALF 8 /* decoder attends to frames within +-8 */
#define MAX_FRAMES 60000 /* 12.5 minutes per chunk: far beyond any real chunk, but bounds memory */
#define HARMONIC_NORM 4381.780460041329f /* sqrt(N_FFT * SR / 1.5) */
/* flow predictors (pitch_flow.py FlowPitchPredictor: pitch alone, optional; mel_flow.py Prosody: rhythm and pitch,
 * bilingual), sampled with 8 Euler steps, no guidance */
#define FLOW_DIM 64
#define FLOW_FFN 192
#define FLOW_LAYERS 3
#define FLOW_K 5
#define FLOW_T 32               /* time embedding width */
#define FLOW_COND (ENC + 3)     /* encoder output, deterministic pitch - 5.2, voiced probability, log1p(duration) */
#define FLOW_STEPS 8
#define TEMPO 0.93f /* mel_flow.py: drawn lengths come out 7% short of real speech */

typedef struct {
    conv_t conv1, conv2;
    norm_t norm1, norm2;
    linear_t out;
} var_pred_t;

typedef struct {
    dwconv_t dw;
    norm_t norm;
    linear_t pw1, pw2;
    const float *gamma;
} cnx_block_t;

typedef struct {
    linear_t adaln, qkv, proj, pw1, pw2, ffn1, ffn2;
    dwconv_t dw;
} flow_block_t;

typedef struct {
    int channels; /* 0: not in the weights; 1: pitch; 2: log duration, pitch */
    float mean, scale[2]; /* the residuals' standardization */
    linear_t t1, t2, in, out_adaln, out;
    flow_block_t blk[FLOW_LAYERS];
} flow_t;

struct serce_model {
    unsigned char *data; /* the weight file; every tensor points into it */
    serce_lexicon *lexicon; /* bilingual models, with the network that tells the languages apart */
    serce_language language;
    flow_t flow;
    float rhythm_temp, pitch_temp;
    int steady_switches;
    int word_gap_frames;
    linear_t mel_to_latent[2]; /* bilingual models: speech generator and last stage */
    mel_flow_t mel;
    refiner_t refiner;
    wavehax_t wavehax;
    const float *embed;
    int vocab;
    enc_block_t enc[3];
    linear_t spk_enc_proj, spk_bn, dec_film[LOOPS], enc_to_dec;
    var_pred_t dur, f0;
    norm_t dec_norm1, dec_norm_c, dec_norm2;
    dwconv_t dec_dw;
    linear_t dec_qkv[LOOPS], dec_proj[LOOPS], dec_pw[LOOPS], dec_fc1[LOOPS], dec_fc2[LOOPS];
    conv_t voc_inp;
    linear_t voc_film, voc_out;
    cnx_block_t cnx[3];
    norm_t voc_norm;
    int env_idx[N_FREQ][2]; /* mel-band interpolation: two (band, weight) taps per FFT bin */
    float env_w[N_FREQ][2];
    const float *env_minphase; /* (N_ENV, N_FREQ): log-envelope bands -> minimum phase per bin */
    float win_analysis[N_FFT];  /* Hann * 4/3 */
    float win_synthesis[N_FFT]; /* Hann * 2 hop / n_fft, with irfft's 1/n_fft folded in */
    fftwf_plan fwd, inv;        /* real 1200-point FFT and its inverse, run on per-call buffers */
};

static void get_cnx(loader_t *L, cnx_block_t *b, const char *part, int i, int dim) {
    char p[64];
#define P(s) (snprintf(p, sizeof p, "%s.blk.%d." s, part, i), p)
    get_dw(L, &b->dw, P("dw"), 7, dim);
    get_norm(L, &b->norm, P("norm"), dim);
    get_linear(L, &b->pw1, P("pw1"), dim, 3 * dim);
    get_linear(L, &b->pw2, P("pw2"), 3 * dim, dim);
    b->gamma = need(L, P("gamma"), 1, dim, 0, 0);
#undef P
}

static void get_flow(loader_t *L, flow_t *fl, const char *name, int channels) {
    char p[64];
#define P(s) (snprintf(p, sizeof p, "%s." s, name), p)
    fl->channels = channels;
    get_linear(L, &fl->t1, P("t1"), FLOW_T, FLOW_DIM);
    get_linear(L, &fl->t2, P("t2"), FLOW_DIM, FLOW_T);
    get_linear(L, &fl->in, P("in"), channels + FLOW_COND, FLOW_DIM);
    get_linear(L, &fl->out_adaln, P("out_adaln"), FLOW_T, 2 * FLOW_DIM);
    get_linear(L, &fl->out, P("out"), FLOW_DIM, channels);
#undef P
    for (int i = 0; i < FLOW_LAYERS; i++) {
        flow_block_t *b = &fl->blk[i];
#define P(s) (snprintf(p, sizeof p, "%s.blk.%d." s, name, i), p)
        get_linear(L, &b->adaln, P("adaln"), FLOW_T, 9 * FLOW_DIM);
        get_linear(L, &b->qkv, P("qkv"), FLOW_DIM, 3 * FLOW_DIM);
        get_linear(L, &b->proj, P("proj"), FLOW_DIM, FLOW_DIM);
        get_linear(L, &b->pw1, P("pw1"), FLOW_DIM, 2 * FLOW_DIM);
        get_dw(L, &b->dw, P("dw"), FLOW_K, FLOW_DIM);
        get_linear(L, &b->pw2, P("pw2"), FLOW_DIM, FLOW_DIM);
        get_linear(L, &b->ffn1, P("ffn1"), FLOW_DIM, FLOW_FFN);
        get_linear(L, &b->ffn2, P("ffn2"), FLOW_FFN, FLOW_DIM);
#undef P
    }
}

serce_model *serce_load(const char *path, char *err, size_t errlen) {
    const uint32_t one = 1;
    if (*(const unsigned char *)&one != 1) {
        snprintf(err, errlen, "big-endian hosts are not supported");
        return NULL;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "cannot open %s", path);
        return NULL;
    }
    serce_model *m = calloc(1, sizeof *m);
    loader_t L = {.err = err, .errlen = errlen};
    long len = -1;
    if (m && fseek(f, 0, SEEK_END) == 0) len = ftell(f);
    if (len > 0 && fseek(f, 0, SEEK_SET) == 0 && (m->data = malloc((size_t)len)) &&
        fread(m->data, 1, (size_t)len, f) == (size_t)len) {
        L.failed = parse_entries(&L, m->data, (size_t)len) != 0;
    } else {
        snprintf(err, errlen, "cannot read %s", path);
        L.failed = 1;
    }
    fclose(f);
    if (!m) return NULL;

    for (uint32_t i = 0; !L.failed && i < L.n; i++) {
        if (L.e[i].name_len == 5 && memcmp(L.e[i].name, "embed", 5) == 0) {
            if (L.e[i].ndim != 2 || L.e[i].dims[0] == 0 || L.e[i].dims[0] > 100000) {
                snprintf(err, errlen, "invalid embed shape");
                L.failed = 1;
            } else {
                m->vocab = (int)L.e[i].dims[0];
            }
            break;
        }
    }
    m->embed = need(&L, "embed", 2, m->vocab, ENC, 0);
    char p[64];
    for (int i = 0; i < 3; i++) {
        snprintf(p, sizeof p, "enc.%d", i);
        get_enc_block(&L, &m->enc[i], p, ENC, 7, 3 * ENC);
    }
    get_linear(&L, &m->spk_enc_proj, "spk_enc_proj", SERCE_SPK_DIM, ENC);
    const int speaker_dim = m->vocab == SERCE_BILINGUAL_VOCAB ? SPK_BN_MAX : 40;
    get_linear(&L, &m->spk_bn, "spk_bn", SERCE_SPK_DIM, speaker_dim);
    for (int i = 0; i < LOOPS; i++) {
        snprintf(p, sizeof p, "dec_film.%d", i);
        get_linear(&L, &m->dec_film[i], p, speaker_dim, 2 * DEC);
    }
    var_pred_t *vp[2] = {&m->dur, &m->f0};
    const char *vname[2] = {"dur", "f0"};
    for (int i = 0; i < 2; i++) {
#define P(s) (snprintf(p, sizeof p, "%s." s, vname[i]), p)
        get_conv(&L, &vp[i]->conv1, P("conv1"), 3, ENC, 64);
        get_norm(&L, &vp[i]->norm1, P("norm1"), 64);
        get_conv(&L, &vp[i]->conv2, P("conv2"), 3, 64, 64);
        get_norm(&L, &vp[i]->norm2, P("norm2"), 64);
        get_linear(&L, &vp[i]->out, P("out"), 64, i == 0 ? 1 : 2);
#undef P
    }
    get_linear(&L, &m->enc_to_dec, "enc_to_dec", ENC + 2, DEC);
    get_norm(&L, &m->dec_norm1, "dec.norm1", DEC);
    get_norm(&L, &m->dec_norm_c, "dec.norm_c", DEC);
    get_norm(&L, &m->dec_norm2, "dec.norm2", DEC);
    get_dw(&L, &m->dec_dw, "dec.dw", 7, DEC);
    for (int l = 0; l < LOOPS; l++) {
#define P(s) (snprintf(p, sizeof p, "dec." s ".%d", l), p)
        get_linear(&L, &m->dec_qkv[l], P("qkv"), DEC, 3 * DEC);
        get_linear(&L, &m->dec_proj[l], P("proj"), DEC, DEC);
        get_linear(&L, &m->dec_pw[l], P("pw_conv"), DEC, DEC);
        get_linear(&L, &m->dec_fc1[l], P("fc1"), DEC, 4 * DEC);
        get_linear(&L, &m->dec_fc2[l], P("fc2"), 4 * DEC, DEC);
#undef P
    }
    wavehax_load(&L, &m->wavehax);
    const float *interp = NULL;
    if (!m->wavehax.present) {
        get_conv(&L, &m->voc_inp, "voc.inp", 3, DEC, VOC);
        get_linear(&L, &m->voc_film, "voc.film", speaker_dim, 2 * VOC);
        for (int i = 0; i < 3; i++) get_cnx(&L, &m->cnx[i], "voc", i, VOC);
        get_norm(&L, &m->voc_norm, "voc.norm", VOC);
        get_linear(&L, &m->voc_out, "voc.out", VOC, VOC_OUT);
        interp = need(&L, "voc.env_interp", 2, N_FREQ, N_ENV, 0);
        m->env_minphase = need(&L, "voc.env_minphase", 2, N_ENV, N_FREQ, 0);
    }
    mel_flow_load(&L, &m->mel);
    if (!m->wavehax.present) refiner_load(&L, &m->refiner);
    m->rhythm_temp = 0.6f, m->pitch_temp = 1.0f;
    if (m->mel.present) {
        if (!m->wavehax.present) {
            get_linear(&L, &m->mel_to_latent[0], "mel_to_latent.0", MEL, DEC);
            get_linear(&L, &m->mel_to_latent[1], "mel_to_latent.1", DEC, DEC);
        }
        const float *scale = need(&L, "prosody.scale", 1, 2, 0, 0);
        get_flow(&L, &m->flow, "prosody", 2);
        if (scale) m->flow.scale[0] = scale[0], m->flow.scale[1] = scale[1];
        m->pitch_temp = 0.75f;
        if (!L.failed && (speaker_dim != SPK_BN_BI || (!m->refiner.present && !m->wavehax.present))) {
            snprintf(err, errlen, "the speech generator needs a bilingual model with its last stage");
            L.failed = 1;
        }
    } else if (!L.failed && has_tensor(&L, "flow.pitch")) { /* export_weights.py with a pitch flow checkpoint */
        const float *st = need(&L, "flow.pitch", 1, 2, 0, 0);
        get_flow(&L, &m->flow, "flow", 1);
        if (st) m->flow.mean = st[0], m->flow.scale[0] = st[1];
    }
    if (m->vocab == SERCE_BILINGUAL_VOCAB) language_load(&L, &m->language);
    free(L.e);
    if (L.failed || (m->vocab == SERCE_BILINGUAL_VOCAB && !(m->lexicon = serce_lexicon_load(path, &m->language, err, errlen)))) {
        serce_free(m);
        return NULL;
    }
    if (m->wavehax.present) {
        if (wavehax_plan(&m->wavehax)) {
            snprintf(err, errlen, "cannot set up the FFT");
            serce_free(m);
            return NULL;
        }
        return m;
    }
    for (int k = 0; k < N_FREQ; k++) { /* each row has at most two nonzero weights */
        int taps = 0;
        for (int b = 0; b < N_ENV && taps < 2; b++)
            if (interp[k * N_ENV + b] != 0.0f) {
                m->env_idx[k][taps] = b;
                m->env_w[k][taps++] = interp[k * N_ENV + b];
            }
        for (; taps < 2; taps++) m->env_idx[k][taps] = taps ? m->env_idx[k][0] : 0, m->env_w[k][taps] = 0.0f;
    }
    for (int n = 0; n < N_FFT; n++) {
        double hann = 0.5 - 0.5 * cos(2.0 * M_PI * n / N_FFT);
        m->win_analysis[n] = (float)(hann * 4.0 / 3.0);
        m->win_synthesis[n] = (float)(hann * (2.0 * SERCE_HOP / N_FFT) / N_FFT);
    }
    /* Planning is not thread-safe, so it happens here; executing a plan on new buffers (fftwf_malloc'd, so equally
     * aligned) is, which lets one model serve several threads. */
    float *frame = fftwf_malloc(sizeof(float) * N_FFT);
    fftwf_complex *spec = fftwf_malloc(sizeof(fftwf_complex) * N_FREQ);
    if (frame && spec) {
        m->fwd = fftwf_plan_dft_r2c_1d(N_FFT, frame, spec, FFTW_ESTIMATE);
        m->inv = fftwf_plan_dft_c2r_1d(N_FFT, spec, frame, FFTW_ESTIMATE);
    }
    fftwf_free(frame), fftwf_free(spec);
    if (!m->fwd || !m->inv || (m->refiner.present && refiner_plan(&m->refiner))) {
        snprintf(err, errlen, "cannot set up the FFT");
        serce_free(m);
        return NULL;
    }
    return m;
}

const serce_lexicon *serce_model_lexicon(const serce_model *m) { return m->lexicon; }

void serce_free(serce_model *m) {
    if (!m) return;
    serce_lexicon_free(m->lexicon);
    if (m->fwd) fftwf_destroy_plan(m->fwd);
    if (m->inv) fftwf_destroy_plan(m->inv);
    refiner_free(&m->refiner);
    wavehax_free(&m->wavehax);
    free(m->data);
    free(m);
}

static void var_pred(const var_pred_t *v, const float *x, int T, float *out, scratch_t *s) {
    conv1d(&v->conv1, x, T, s->h);
    layer_norm(&v->norm1, s->h, T, s->h);
    gelu_all(s->h, (size_t)T * 64);
    conv1d(&v->conv2, s->h, T, s->tmp);
    layer_norm(&v->norm2, s->tmp, T, s->tmp);
    gelu_all(s->tmp, (size_t)T * 64);
    linear(&v->out, s->tmp, T, out);
}

static void dec_loop(const serce_model *m, int l, const float *spk_bn, float *x, int F, scratch_t *s) {
    const size_t n = (size_t)F * DEC;
    float film[2 * DEC];
    linear(&m->dec_film[l], spk_bn, 1, film);
    layer_norm(&m->dec_norm1, x, F, s->h);
    for (int t = 0; t < F; t++)
        for (int c = 0; c < DEC; c++) s->h[t * DEC + c] = s->h[t * DEC + c] * (1.0f + film[c]) + film[DEC + c];
    linear(&m->dec_qkv[l], s->h, F, s->qkv);
    rope(s->qkv, F, 3 * DEC, DEC, HEADS);
    rope(s->qkv + DEC, F, 3 * DEC, DEC, HEADS);
    attention(s->qkv, F, DEC, HEADS, WINDOW_HALF, WINDOW_HALF, s->att, s->scores);
    linear(&m->dec_proj[l], s->att, F, s->tmp);
    add(x, s->tmp, n);

    layer_norm(&m->dec_norm_c, x, F, s->h);
    dwconv(&m->dec_dw, s->h, F, s->att);
    gelu_all(s->att, n);
    linear(&m->dec_pw[l], s->att, F, s->tmp);
    add(x, s->tmp, n);

    layer_norm(&m->dec_norm2, x, F, s->h);
    linear(&m->dec_fc1[l], s->h, F, s->big);
    gelu_all(s->big, (size_t)F * 4 * DEC);
    linear(&m->dec_fc2[l], s->big, F, s->tmp);
    add(x, s->tmp, n);
}

/* ---------------------------------------------------------------- flow pitch predictor (pitch_flow.py) */

/* Speaker FiLM on h, then n ConvNeXt blocks of width dim; d is scratch. */
static void cnx_stack(const linear_t *film, const cnx_block_t *blocks, int n, int dim, const float *spk_bn, float *h, float *d,
                      int F, scratch_t *s) {
    float g[2 * VOC];
    linear(film, spk_bn, 1, g);
    for (int t = 0; t < F; t++)
        for (int c = 0; c < dim; c++) h[t * dim + c] = h[t * dim + c] * (1.0f + g[c]) + g[dim + c];
    for (int i = 0; i < n; i++) {
        const cnx_block_t *b = &blocks[i];
        dwconv(&b->dw, h, F, d);
        layer_norm(&b->norm, d, F, d);
        linear(&b->pw1, d, F, s->big);
        gelu_all(s->big, (size_t)F * 3 * dim);
        linear(&b->pw2, s->big, F, d);
        for (int t = 0; t < F; t++)
            for (int c = 0; c < dim; c++) h[t * dim + c] += b->gamma[c] * d[t * dim + c];
    }
}

/* Vocoder trunk: latents (F, DEC) -> head output o (F, VOC_OUT); its last features (F, VOC) stay in s->tmp. */
static void vocoder_head(const serce_model *m, const float *latents, const float *spk_bn, int F, float *o, scratch_t *s) {
    float *h = s->h, *d = s->tmp;
    conv1d(&m->voc_inp, latents, F, h);
    cnx_stack(&m->voc_film, m->cnx, 3, VOC, spk_bn, h, d, F, s);
    layer_norm(&m->voc_norm, h, F, d);
    linear(&m->voc_out, d, F, o);
}

static void add_gated(float *x, const float *gate, const float *y, int T) {
    for (int t = 0; t < T; t++)
        for (int c = 0; c < FLOW_DIM; c++) x[(size_t)t * FLOW_DIM + c] += gate[c] * y[(size_t)t * FLOW_DIM + c];
}

/* FlowPitchPredictor.forward for one chunk: v = field(z, t | cond). cond: T x FLOW_COND; z, v: T x channels; h: T x FLOW_DIM. */
static void flow_velocity(const flow_t *f, const float *cond, const float *z, float t, int T, float *h, float *v,
                          scratch_t *s) {
    const int half = FLOW_T / 2, D = FLOW_DIM, C = f->channels;
    float e[FLOW_T], hid[FLOW_DIM], temb[FLOW_T], mod[9 * FLOW_DIM];
    for (int i = 0; i < half; i++) { /* sinusoidal_time_emb */
        const float ang = t * expf((float)i * (float)(-log(10000.0) / (half - 1))) * 100.0f;
        e[i] = sinf(ang), e[half + i] = cosf(ang);
    }
    linear(&f->t1, e, 1, hid);
    for (int c = 0; c < D; c++) hid[c] = silu(hid[c]);
    linear(&f->t2, hid, 1, temb);
    for (int c = 0; c < FLOW_T; c++) temb[c] = silu(temb[c]); /* every AdaLN reads SiLU(t_emb) */
    for (int i = 0; i < T; i++) {
        float in[2 + FLOW_COND];
        memcpy(in, z + (size_t)i * C, sizeof(float) * C);
        memcpy(in + C, cond + (size_t)i * FLOW_COND, sizeof(float) * FLOW_COND);
        linear(&f->in, in, 1, h + (size_t)i * D);
    }
    for (int l = 0; l < FLOW_LAYERS; l++) { /* AdaLNConformerBlock; mod = shift/scale/gate for attn, conv, ffn */
        const flow_block_t *b = &f->blk[l];
        linear(&b->adaln, temb, 1, mod);
        adaln_norm(h, T, D, mod, mod + D, s->h);
        linear(&b->qkv, s->h, T, s->qkv);
        rope(s->qkv, T, 3 * D, D, HEADS);
        rope(s->qkv + D, T, 3 * D, D, HEADS);
        attention(s->qkv, T, D, HEADS, -1, -1, s->att, s->scores);
        linear(&b->proj, s->att, T, s->tmp);
        add_gated(h, mod + 2 * D, s->tmp, T);

        adaln_norm(h, T, D, mod + 3 * D, mod + 4 * D, s->h);
        linear(&b->pw1, s->h, T, s->big); /* GLU: u * sigmoid(g) */
        for (int t2 = 0; t2 < T; t2++)
            for (int c = 0; c < D; c++) s->h[t2 * D + c] = s->big[t2 * 2 * D + c] * sigmoid(s->big[t2 * 2 * D + D + c]);
        dwconv(&b->dw, s->h, T, s->att);
        gelu_all(s->att, (size_t)T * D);
        linear(&b->pw2, s->att, T, s->tmp);
        add_gated(h, mod + 5 * D, s->tmp, T);

        adaln_norm(h, T, D, mod + 6 * D, mod + 7 * D, s->h);
        linear(&b->ffn1, s->h, T, s->big);
        gelu_all(s->big, (size_t)T * FLOW_FFN);
        linear(&b->ffn2, s->big, T, s->tmp);
        add_gated(h, mod + 8 * D, s->tmp, T);
    }
    linear(&f->out_adaln, temb, 1, mod);
    adaln_norm(h, T, D, mod, mod + D, s->h);
    linear(&f->out, s->h, T, v);
}

/* Noise (temperature x N(0, 1); 0 when rng is NULL) carried to residuals z (T x channels) by Euler steps. enc: T x ENC;
 * pred: the f0 predictor's (pitch, voiced logit) per token; log_dur: log1p(frames), T. */
static int flow_sample(const serce_model *m, const float *enc, const float *pred, const float *log_dur, int T, uint64_t *rng, float *z,
                       scratch_t *s) {
    const flow_t *f = &m->flow;
    const int C = f->channels;
    float *cond = malloc(sizeof(float) * T * FLOW_COND), *h = malloc(sizeof(float) * T * FLOW_DIM), *v = malloc(sizeof(float) * T * C);
    int rc = -1;
    if (!cond || !h || !v) goto done;
    for (int i = 0; i < T; i++) {
        float *c = cond + (size_t)i * FLOW_COND;
        memcpy(c, enc + (size_t)i * ENC, sizeof(float) * ENC);
        c[ENC] = pred[i * 2] - 5.2f;
        c[ENC + 1] = sigmoid(pred[i * 2 + 1]);
        c[ENC + 2] = log_dur[i];
    }
    for (int i = 0; i < T * C; i++) z[i] = rng ? (i % C == C - 1 ? m->pitch_temp : m->rhythm_temp) * gauss(rng) : 0.0f;
    const float dt = 1.0f / FLOW_STEPS;
    for (int k = 0; k < FLOW_STEPS; k++) {
        flow_velocity(f, cond, z, (float)k * dt, T, h, v, s);
        for (int i = 0; i < T * C; i++) z[i] += dt * v[i];
    }
    rc = 0;
done:
    free(cond), free(h), free(v);
    return rc;
}

int serce_set_pitch_temp(serce_model *m, float temp) {
    m->pitch_temp = temp;
    return m->flow.channels > 0;
}

int serce_set_rhythm_temp(serce_model *m, float temp) {
    m->rhythm_temp = temp;
    return m->flow.channels == 2;
}

int serce_set_steady_switches(serce_model *m, int enabled) {
    m->steady_switches = enabled;
    return m->mel.present;
}

int serce_set_word_gap(serce_model *m, int milliseconds) {
    if (!m->mel.present || milliseconds < 0 || milliseconds > 100) return 0;
    m->word_gap_frames = (milliseconds * SERCE_SR + 1000 * SERCE_HOP - 1) / (1000 * SERCE_HOP);
    return 1;
}

int serce_bilingual(const serce_model *m) { return m->lexicon != NULL; }

/* Band-limited pulse train following the per-frame F0 sample by sample (harmonic_source in main.py), over the
 * padded span frames need: (F - 1) * hop + 1 interpolated samples, replicated n_fft/2 left and n_fft/2 - 1 right. */
static void harmonic_source(const float *f0, int F, float *src) {
    const int L = (F - 1) * SERCE_HOP + 1, P = L + N_FFT - 1;
    const float scale = L > 1 ? (float)(F - 1) / (float)(L - 1) : 0.0f; /* align_corners=True */
    const float two_pi = (float)(2.0 * M_PI);
    double cyc = 0.0;
    for (int s = 0; s < P; s++) {
        int u = s - N_FFT / 2;
        u = u < 0 ? 0 : u > L - 1 ? L - 1 : u;
        const float pos = scale * (float)u;
        int i0 = (int)pos;
        if (i0 > F - 1) i0 = F - 1;
        const int i1 = i0 < F - 1 ? i0 + 1 : i0;
        const float lam = pos - (float)i0, f = f0[i0] * (1.0f - lam) + f0[i1] * lam;
        cyc += (double)(f / (float)SERCE_SR); /* phase accumulated in double */
        const float theta = two_pi * (float)(cyc - nearbyint(cyc));
        float n_h = fminf(11500.0f / f, 0.5f * SERCE_SR / f - 1.0f);
        n_h = n_h < 1.0f ? 1.0f : n_h;
        const float top = floorf(n_h), den = 2.0f * sinf(0.5f * theta);
        const float pulses = fabsf(den) > 1e-4f ? sinf((top + 0.5f) * theta) / den - 0.5f
                                                : top - theta * theta * top * (top + 1.0f) * (2.0f * top + 1.0f) / 12.0f;
        src[s] = (pulses + (n_h - top) * cosf((top + 1.0f) * theta)) * sqrtf(f) / HARMONIC_NORM;
    }
}

/* A frame's F0 in Hz. Not fused into one multiply-add: rounding otherwise than PyTorch adds up in the pulses' phase. */
__attribute__((optimize("fp-contract=off"))) static float frame_f0(const float *head) {
    return expf(4.1f + 2.3f * sigmoid(head[N_ENV])) - 1.0f;
}

/* Head output -> waveform ((F - 1) * hop samples): harmonic source shaped by the envelope and its minimum phase,
 * mixed with random-phase noise by the aperiodic share, inverse FFT, overlap-add. */
int serce_vocode(const serce_model *m, const float *o, int F, uint64_t *rng, float *wav) {
    if (m->wavehax.present || F < 1 || F > MAX_FRAMES) return -1;
    const int n_out = (F - 1) * SERCE_HOP;
    float *f0 = malloc(sizeof(float) * F), *src = malloc(sizeof(float) * ((size_t)F * SERCE_HOP + N_FFT));
    float *frame = fftwf_malloc(sizeof(float) * N_FFT);
    fftwf_complex *spec = fftwf_malloc(sizeof(fftwf_complex) * N_FREQ);
    if (!f0 || !src || !frame || !spec) {
        free(f0), free(src), fftwf_free(frame), fftwf_free(spec);
        return -1;
    }
    for (int t = 0; t < F; t++) f0[t] = frame_f0(o + (size_t)t * VOC_OUT);
    harmonic_source(f0, F, src);
    if (n_out > 0) memset(wav, 0, sizeof(float) * (size_t)n_out);
    float log_env[N_ENV], phi[N_FREQ], aper[N_FREQ];
    for (int t = 0; t < F; t++) {
        const float *ot = o + (size_t)t * VOC_OUT;
        for (int n = 0; n < N_FFT; n++) frame[n] = src[(size_t)t * SERCE_HOP + n] * m->win_analysis[n];
        fftwf_execute_dft_r2c(m->fwd, frame, spec);
        for (int b = 0; b < N_ENV; b++) log_env[b] = fminf(fmaxf(ot[b], -10.0f), 6.0f);
        memset(phi, 0, sizeof phi);
        for (int b = 0; b < N_ENV; b++) {
            const float e = log_env[b], *row = m->env_minphase + (size_t)b * N_FREQ;
            for (int k = 0; k < N_FREQ; k++) phi[k] += e * row[k];
        }
        for (int k = 0; k < N_FREQ; k++) aper[k] = sigmoid(lerp_at(ot + N_ENV + 2, N_APER, k, N_FREQ));
        const float voiced = sigmoid(ot[N_ENV + 1]);
        for (int k = 0; k < N_FREQ; k++) {
            const float mag = expf(log_env[m->env_idx[k][0]] * m->env_w[k][0] + log_env[m->env_idx[k][1]] * m->env_w[k][1]);
            const float c = cosf(phi[k]), sn = sinf(phi[k]);
            const float h_re = spec[k][0] * c - spec[k][1] * sn, h_im = spec[k][0] * sn + spec[k][1] * c;
            const float a = 1.0f - voiced * (1.0f - aper[k]);
            const float coh = sqrtf(fmaxf(1.0f - a * a, 1e-6f));
            float n_re = 1.0f, n_im = 0.0f;
            if (rng) {
                const float ph = 2.0f * (float)M_PI * rand01(rng);
                n_re = cosf(ph);
                n_im = sinf(ph);
            }
            spec[k][0] = mag * (coh * h_re + a * n_re);
            spec[k][1] = mag * (coh * h_im + a * n_im);
        }
        fftwf_execute_dft_c2r(m->inv, spec, frame);
        const int start = t * SERCE_HOP - N_FFT / 2;
        for (int n = 0; n < N_FFT; n++) {
            const int s = start + n;
            if (s >= 0 && s < n_out) wav[s] += frame[n] * m->win_synthesis[n];
        }
    }
    free(f0), free(src), fftwf_free(frame), fftwf_free(spec);
    return 0;
}

/* ---------------------------------------------------------------- forward_inference */

/* Same neighborhood as mel_flow.py: nearby letters or phones, plus one token on either side. */
static int mark_switches(const int *tokens, int n, unsigned char *near) {
    int previous = 0, prev_lang = -1, found = 0;
    for (int i = 0; i < n; i++) {
        const int lang = serce_token_language(tokens[i]);
        if (lang < 0) continue;
        if (prev_lang >= 0 && lang != prev_lang && i - previous <= 2) {
            for (int j = previous > 0 ? previous - 1 : 0; j < n && j <= i + 1; j++) near[j] = 1;
            found = 1;
        }
        previous = i, prev_lang = lang;
    }
    return found;
}

int serce_synth(const serce_model *m, const int *tokens, int T, const float *spk, int n_ref, float dur_scale, uint64_t *rng, float **wav_out,
                int *n_out, serce_debug *dbg) {
    *wav_out = NULL;
    *n_out = 0;
    if (T < 1 || T > MAX_FRAMES || !isfinite(dur_scale) || dur_scale <= 0.0f) return -1;
    for (int t = 0; t < T; t++)
        if (tokens[t] < 0 || tokens[t] >= m->vocab) return -1;
    int rc = -1, F = 0;
    float *x = malloc(sizeof(float) * T * ENC), *pred = malloc(sizeof(float) * T * 2), *tok_in = NULL;
    int *durs = malloc(sizeof(int) * T);
    int *original_durs = m->word_gap_frames ? malloc(sizeof(int) * T) : NULL;
    float *lat = NULL, *o = NULL, *wav = NULL, *pitch = NULL, *log_dur = NULL, *z = NULL, *mel = NULL, *src = NULL, *frames = NULL;
    float *center = NULL;
    unsigned char *near = NULL;
    scratch_t s = {0};
    /* text-length scratch; regrown for frames below */
    s.h = malloc(sizeof(float) * T * 3 * DEC), s.qkv = malloc(sizeof(float) * T * 3 * DEC);
    s.att = malloc(sizeof(float) * T * DEC), s.big = malloc(sizeof(float) * T * 4 * DEC);
    s.tmp = malloc(sizeof(float) * T * 3 * DEC), s.scores = malloc(sizeof(float) * T);
    if (!x || !pred || !durs || !s.h || !s.qkv || !s.att || !s.big || !s.tmp || !s.scores) goto done;
    if (m->word_gap_frames && !original_durs) goto done;

    float spk_proj[ENC], spk_bn[SPK_BN_MAX];
    linear(&m->spk_enc_proj, spk, 1, spk_proj);
    linear(&m->spk_bn, spk, 1, spk_bn);
    for (int c = 0; c < m->spk_bn.out; c++) spk_bn[c] = gelu(spk_bn[c]);
    for (int t = 0; t < T; t++)
        for (int c = 0; c < ENC; c++) x[t * ENC + c] = m->embed[(size_t)tokens[t] * ENC + c] + spk_proj[c];
    for (int i = 0; i < 3; i++) enc_block(&m->enc[i], x, T, HEADS, &s);

    log_dur = malloc(sizeof(float) * T), z = malloc(sizeof(float) * T * 2);
    tok_in = malloc(sizeof(float) * T * DEC), pitch = malloc(sizeof(float) * T);
    if (!log_dur || !z || !tok_in || !pitch) goto done;
    var_pred(&m->dur, x, T, log_dur, &s);
    var_pred(&m->f0, x, T, pred, &s);
    if (m->mel.present) { /* mel_flow.py Prosody.draw */
        if (flow_sample(m, x, pred, log_dur, T, rng, z, &s)) goto done;
        if (m->steady_switches && rng && (m->rhythm_temp > 0.0f || m->pitch_temp > 0.0f)) {
            near = calloc((size_t)T, sizeof *near);
            if (!near) goto done;
            if (mark_switches(tokens, T, near)) {
                center = malloc(sizeof(float) * T * 2);
                if (!center || flow_sample(m, x, pred, log_dur, T, NULL, center, &s)) goto done;
            }
        }
        for (int t = 0; t < T; t++) {
            float drawn = rintf(expf(log_dur[t] + z[2 * t] * m->flow.scale[0]) - 1.0f);
            drawn = fminf(fmaxf(drawn, 1.0f), 200.0f);
            if (center && near[t]) {
                const float mid = rintf(expf(log_dur[t] + center[2 * t] * m->flow.scale[0]) - 1.0f);
                drawn = 0.50f * (drawn + fminf(fmaxf(mid, 1.0f), 200.0f));
            }
            log_dur[t] = drawn * dur_scale / TEMPO;
            z[t] = z[2 * t + 1];
        }
    } else {
        for (int t = 0; t < T; t++) log_dur[t] = (expf(fminf(fmaxf(log_dur[t], 0.0f), 6.0f)) - 1.0f) * dur_scale;
    }
    for (int t = 0; t < T; t++) {
        const float frames = rintf(log_dur[t]);
        if (!isfinite(frames)) goto done;
        durs[t] = frames < 1.0f ? 1 : frames > MAX_FRAMES ? MAX_FRAMES : (int)frames;
        if (original_durs) {
            original_durs[t] = durs[t];
            if (t > 0 && t + 1 < T && durs[t] < m->word_gap_frames && serce_word_boundary(tokens[t-1], tokens[t], tokens[t+1]))
                durs[t] = m->word_gap_frames;
        }
        F += durs[t];
        if (F > MAX_FRAMES) goto done;
        log_dur[t] = log1pf((float)durs[t]);
    }
    /* One pitch and voiced fraction per character; voiced snapped to whole frames (k / duration). */
    if (m->flow.channels == 1 && flow_sample(m, x, pred, log_dur, T, rng, z, &s)) goto done;
    for (int t = 0; t < T; t++) {
        const float residual = m->flow.channels ? m->flow.mean + z[t] * m->flow.scale[m->flow.channels - 1] : 0.0f;
        pitch[t] = fminf(fmaxf(pred[t * 2] + residual, 4.1f), 6.4f);
        if (center && near[t]) {
            const float delta = m->flow.mean + center[2 * t + 1] * m->flow.scale[1];
            const float mid = fminf(fmaxf(pred[t * 2] + delta, 4.1f), 6.4f);
            pitch[t] = mid + 0.60f * (pitch[t] - mid);
        }
    }
    for (int t = 0; t < T; t++) {
        float v[ENC + 2];
        memcpy(v, x + (size_t)t * ENC, sizeof(float) * ENC);
        const float n = (float)durs[t];
        v[ENC] = pitch[t];
        const float voiced_len = original_durs ? (float)original_durs[t] : n;
        v[ENC + 1] = rintf(sigmoid(pred[t * 2 + 1]) * voiced_len) / n;
        linear(&m->enc_to_dec, v, 1, tok_in + (size_t)t * DEC);
    }

    lat = malloc(sizeof(float) * F * DEC);
    o = m->wavehax.present ? NULL : malloc(sizeof(float) * F * VOC_OUT);
    free(s.h), free(s.qkv), free(s.att), free(s.big), free(s.tmp), free(s.scores);
    s.h = malloc(sizeof(float) * F * GEN), s.qkv = malloc(sizeof(float) * F * 3 * DEC);
    s.att = malloc(sizeof(float) * F * DEC), s.big = malloc(sizeof(float) * F * 4 * DEC);
    s.tmp = malloc(sizeof(float) * F * GEN), s.scores = malloc(sizeof(float) * F);
    if (!lat || (!m->wavehax.present && !o) || !s.h || !s.qkv || !s.att || !s.big || !s.tmp || !s.scores) goto done;
    for (int t = 0, f = 0; t < T; t++)
        for (int r = 0; r < durs[t]; r++, f++) memcpy(lat + (size_t)f * DEC, tok_in + (size_t)t * DEC, sizeof(float) * DEC);
    if (m->mel.present && !(frames = malloc(sizeof(float) * F * DEC))) goto done;
    if (frames) memcpy(frames, lat, sizeof(float) * F * DEC); /* the decoder's input, which it overwrites */
    for (int l = 0; l < LOOPS; l++) dec_loop(m, l, spk_bn, lat, F, &s);

    const int n = (F - 1) * SERCE_HOP;
    if (!(wav = malloc(sizeof(float) * (n > 0 ? n : 1)))) goto done;
    if (m->mel.present) {
        mel = malloc(sizeof(float) * F * MEL);
        if (!mel || mel_flow_sample(&m->mel, lat, frames, spk_bn, spk + SERCE_SPK_DIM, n_ref, F, rng, mel)) goto done;
        if (m->wavehax.present) {
            if (wavehax_run(&m->wavehax, mel, F, rng, wav)) goto done;
        } else {
            src = malloc(sizeof(float) * ((size_t)F * SERCE_HOP + N_FFT));
            if (!src) goto done;
            linear(&m->mel_to_latent[0], mel, F, s.att);
            gelu_all(s.att, (size_t)F * DEC);
            linear(&m->mel_to_latent[1], s.att, F, frames); /* what a recording's mels would give the vocoder */
            vocoder_head(m, frames, spk_bn, F, o, &s);
            for (int t = 0; t < F; t++) s.scores[t] = frame_f0(o + (size_t)t * VOC_OUT);
            harmonic_source(s.scores, F, src);
            if (refiner_run(&m->refiner, s.tmp, o, src, N_FFT, F, rng, wav)) goto done;
        }
    } else {
        vocoder_head(m, lat, spk_bn, F, o, &s);
        if (serce_vocode(m, o, F, rng, wav)) goto done;
    }
    *wav_out = wav, *n_out = n, wav = NULL, rc = 0;
    if (dbg) {
        dbg->frames = F;
        dbg->enc = x, x = NULL;
        dbg->durs = durs, durs = NULL;
        dbg->latents = lat, lat = NULL;
        dbg->voc_o = o, o = NULL;
        dbg->mel = mel, mel = NULL;
    }
done:
    free(x), free(pred), free(durs), free(tok_in), free(lat), free(o), free(wav), free(pitch);
    free(center), free(near);
    free(original_durs);
    free(log_dur), free(z), free(mel), free(src), free(frames);
    free(s.h), free(s.qkv), free(s.att), free(s.big), free(s.tmp), free(s.scores);
    return rc;
}

/* ---------------------------------------------------------------- learned text-norm tagger */

struct serce_tn {
    unsigned char *data;
    const float *embed;
    int vocab, n_tags;
    enc_block_t blk[2];
    norm_t norm;
    linear_t head;
};

serce_tn *serce_tn_load(const char *path, char *err, size_t errlen) {
    const uint32_t one = 1;
    if (*(const unsigned char *)&one != 1) {
        snprintf(err, errlen, "big-endian hosts are not supported");
        return NULL;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "cannot open %s", path);
        return NULL;
    }
    serce_tn *tn = calloc(1, sizeof *tn);
    loader_t L = {.err = err, .errlen = errlen};
    long len = -1;
    if (tn && fseek(f, 0, SEEK_END) == 0) len = ftell(f);
    if (len > 0 && fseek(f, 0, SEEK_SET) == 0 && (tn->data = malloc((size_t)len)) &&
        fread(tn->data, 1, (size_t)len, f) == (size_t)len) {
        L.failed = parse_entries(&L, tn->data, (size_t)len) != 0;
    } else {
        snprintf(err, errlen, "cannot read %s", path);
        L.failed = 1;
    }
    fclose(f);
    if (!tn) return NULL;
    for (uint32_t i = 0; !L.failed && i < L.n; i++) {
        if (L.e[i].name_len == 5 && memcmp(L.e[i].name, "embed", 5) == 0 && L.e[i].ndim == 2 && L.e[i].dims[0] > 0 &&
            L.e[i].dims[0] <= 100000)
            tn->vocab = (int)L.e[i].dims[0];
        if (L.e[i].name_len == 6 && memcmp(L.e[i].name, "head.b", 6) == 0 && L.e[i].ndim == 1 && L.e[i].dims[0] > 0 &&
            L.e[i].dims[0] <= 1024)
            tn->n_tags = (int)L.e[i].dims[0];
    }
    if (!L.failed && (tn->vocab <= 0 || tn->n_tags <= 0)) {
        snprintf(err, errlen, "invalid text-norm embed or head shape");
        L.failed = 1;
    }
    tn->embed = need(&L, "embed", 2, tn->vocab, ENC, 0);
    char p[64];
    for (int i = 0; i < 2; i++) {
        snprintf(p, sizeof p, "blk.%d", i);
        get_enc_block(&L, &tn->blk[i], p, ENC, 7, 3 * ENC);
    }
    get_norm(&L, &tn->norm, "norm", ENC);
    get_linear(&L, &tn->head, "head", ENC, tn->n_tags);
    free(L.e);
    if (L.failed) {
        serce_tn_free(tn);
        return NULL;
    }
    return tn;
}

void serce_tn_free(serce_tn *tn) {
    if (!tn) return;
    free(tn->data);
    free(tn);
}

int serce_tn_score(const serce_tn *tn, const int *char_ids, int T, const int *starts, const int *ends, int n_spans,
                   float *logits_out) {
    if (!tn || !char_ids || T <= 0 || T > MAX_FRAMES || n_spans < 0 || (n_spans > 0 && (!starts || !ends || !logits_out)))
        return -1;
    if (n_spans == 0) return 0;
    for (int t = 0; t < T; t++)
        if (char_ids[t] < 0 || char_ids[t] >= tn->vocab) return -1;
    for (int i = 0; i < n_spans; i++)
        if (starts[i] < 0 || ends[i] <= starts[i] || ends[i] > T) return -1;
    int rc = -1;
    float *x = malloc(sizeof(float) * (size_t)T * ENC);
    scratch_t s = {
        .h = malloc(sizeof(float) * (size_t)T * ENC),
        .qkv = malloc(sizeof(float) * (size_t)T * 3 * ENC),
        .att = malloc(sizeof(float) * (size_t)T * ENC),
        .big = malloc(sizeof(float) * (size_t)T * 3 * ENC),
        .tmp = malloc(sizeof(float) * (size_t)T * ENC),
        .scores = malloc(sizeof(float) * (size_t)T),
    };
    if (!x || !s.h || !s.qkv || !s.att || !s.big || !s.tmp || !s.scores) goto done;
    for (int t = 0; t < T; t++) memcpy(x + (size_t)t * ENC, tn->embed + (size_t)char_ids[t] * ENC, sizeof(float) * ENC);
    for (int i = 0; i < 2; i++) enc_block(&tn->blk[i], x, T, HEADS, &s);
    layer_norm(&tn->norm, x, T, x);
    for (int i = 0; i < n_spans; i++) {
        float pooled[ENC] = {0};
        const int a = starts[i], b = ends[i];
        const float inv = 1.0f / (float)(b - a);
        for (int t = a; t < b; t++)
            for (int c = 0; c < ENC; c++) pooled[c] += x[(size_t)t * ENC + c];
        for (int c = 0; c < ENC; c++) pooled[c] *= inv;
        linear(&tn->head, pooled, 1, logits_out + (size_t)i * tn->n_tags);
    }
    rc = 0;
done:
    free(x), free(s.h), free(s.qkv), free(s.att), free(s.big), free(s.tmp), free(s.scores);
    return rc;
}
