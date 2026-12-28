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
#if defined(SERCE_SCALAR_KERNEL) && defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__) && defined(__linux__)
#include <sys/auxv.h>
#endif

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

#ifdef SERCE_SCALAR_KERNEL
float serce_sin_table[SIN_STEPS * 5 / 4 + 1];
float serce_exp2_table[256][2], serce_sigmoid_table[SIG_END * SIG_STEPS + 1];
float serce_softplus_table[(SP_HI - SP_LO) * SP_STEPS + 1];
int serce_vfp_vec = 0;

__attribute__((constructor)) static void fill_tables(void) {
    for (int i = 0; i <= SIN_STEPS * 5 / 4; i++) serce_sin_table[i] = (float)sin(2.0 * M_PI * i / SIN_STEPS);
    for (int i = 0; i < 256; i++) {
        const double v0 = exp2((double)i / 256.0), v1 = exp2((double)(i + 1) / 256.0);
        serce_exp2_table[i][0] = (float)v0;
        serce_exp2_table[i][1] = (float)(v1 - v0);
    }
    for (int i = 0; i <= SIG_END * SIG_STEPS; i++) serce_sigmoid_table[i] = (float)(1.0 / (1.0 + exp(-(double)i / SIG_STEPS)));
    for (int i = 0; i <= (SP_HI - SP_LO) * SP_STEPS; i++) {
        const double x = (double)SP_LO + (double)i / SP_STEPS;
        serce_softplus_table[i] = (float)log1p(exp(x));
    }
#if defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__) && defined(__linux__)
    const unsigned long hw = getauxval(AT_HWCAP);
    /* Enable VFPv2 short-vector mode only when VFP is present and VFPv3/NEON are absent (Pi 1 / Zero, ARM1176JZF-S). */
    serce_vfp_vec = (hw & (1ul << 6)) && !(hw & ((1ul << 12) | (1ul << 13) | (1ul << 14) | (1ul << 19)));
#endif
}

#if defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__)
/* ARM1176JZF-S VFPv2 short-vector (LEN=4, STRIDE=1) 4x4 panel micro-kernel with optional init vector.
 * Caller must have RunFast active. */
__attribute__((noinline)) void serce_mul_panel_4x4_vfpvec(const float *restrict xp, const float *restrict w, int n,
                                                          float *restrict y, int y_stride_bytes, int groups,
                                                          const float *restrict init) {
    if (n <= 0 || groups <= 0) return;
    uint32_t saved;
    const float *wp;
    float *yp;
    int k;
    __asm__ __volatile__(
        "vmrs       %[saved], fpscr\n\t"
        "bic        %[k], %[saved], #0x00370000\n\t"
        "orr        %[k], %[k], #0x00030000\n\t"
        "vmsr       fpscr, %[k]\n\t"
        "0:\n\t"
        "cmp        %[init], #0\n\t"
        "bne        5f\n\t"
        "mov        %[yp], %[y]\n\t"
        "vldmia.32  %[yp], {s16-s19}\n\t"
        "add        %[yp], %[yp], %[ystr]\n\t"
        "vldmia.32  %[yp], {s20-s23}\n\t"
        "add        %[yp], %[yp], %[ystr]\n\t"
        "vldmia.32  %[yp], {s24-s27}\n\t"
        "add        %[yp], %[yp], %[ystr]\n\t"
        "vldmia.32  %[yp], {s28-s31}\n\t"
        "b          6f\n\t"
        "5:\n\t"
        "vldmia.32  %[init], {s16-s19}\n\t"
        "vldmia.32  %[init], {s20-s23}\n\t"
        "vldmia.32  %[init], {s24-s27}\n\t"
        "vldmia.32  %[init], {s28-s31}\n\t"
        "6:\n\t"
        "mov        %[wp], %[w]\n\t"
        "subs       %[k], %[n], #2\n\t"
        "blt        2f\n\t"
        "vldmia.32  %[xp]!, {s0-s3}\n\t"
        "vldmia.32  %[wp]!, {s8-s11}\n\t"
        "1:\n\t"
        "vmla.f32   s16, s8, s0\n\t"
        "vldmia.32  %[xp]!, {s4-s7}\n\t"
        "vmla.f32   s20, s8, s1\n\t"
        "vldmia.32  %[wp]!, {s12-s15}\n\t"
        "vmla.f32   s24, s8, s2\n\t"
        "pld        [%[wp], #64]\n\t"
        "vmla.f32   s28, s8, s3\n\t"
        "subs       %[k], %[k], #2\n\t"
        "blt        3f\n\t"
        "vmla.f32   s16, s12, s4\n\t"
        "vldmia.32  %[xp]!, {s0-s3}\n\t"
        "vmla.f32   s20, s12, s5\n\t"
        "vldmia.32  %[wp]!, {s8-s11}\n\t"
        "vmla.f32   s24, s12, s6\n\t"
        "pld        [%[xp], #64]\n\t"
        "vmla.f32   s28, s12, s7\n\t"
        "b          1b\n\t"
        "3:\n\t"
        "vmla.f32   s16, s12, s4\n\t"
        "mov        r0, r0\n\t"
        "vmla.f32   s20, s12, s5\n\t"
        "mov        r0, r0\n\t"
        "vmla.f32   s24, s12, s6\n\t"
        "mov        r0, r0\n\t"
        "vmla.f32   s28, s12, s7\n\t"
        "cmn        %[k], #1\n\t"
        "bne        4f\n\t"
        "2:\n\t"
        "vldmia.32  %[xp]!, {s0-s3}\n\t"
        "vldmia.32  %[wp]!, {s8-s11}\n\t"
        "vmla.f32   s16, s8, s0\n\t"
        "mov        r0, r0\n\t"
        "vmla.f32   s20, s8, s1\n\t"
        "mov        r0, r0\n\t"
        "vmla.f32   s24, s8, s2\n\t"
        "mov        r0, r0\n\t"
        "vmla.f32   s28, s8, s3\n\t"
        "4:\n\t"
        "vstmia.32  %[y], {s16-s19}\n\t"
        "add        %[y], %[y], %[ystr]\n\t"
        "vstmia.32  %[y], {s20-s23}\n\t"
        "add        %[y], %[y], %[ystr]\n\t"
        "vstmia.32  %[y], {s24-s27}\n\t"
        "add        %[y], %[y], %[ystr]\n\t"
        "vstmia.32  %[y], {s28-s31}\n\t"
        "add        %[y], %[y], %[ystr]\n\t"
        "subs       %[groups], %[groups], #1\n\t"
        "bne        0b\n\t"
        "vmsr       fpscr, %[saved]\n\t"
        : [xp] "+r"(xp), [y] "+r"(y), [groups] "+r"(groups),
          [saved] "=&r"(saved), [wp] "=&r"(wp), [yp] "=&r"(yp), [k] "=&r"(k)
        : [w] "r"(w), [n] "r"(n), [ystr] "r"(y_stride_bytes), [init] "r"(init)
        : "cc", "memory",
          "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7",
          "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=8, STRIDE=1) interior row kernel for depthwise convolution. */
__attribute__((noinline)) void serce_dwconv_row_vfpvec(const float *b, const float *w, const float *x, int K, int C,
                                                       int x_stride_bytes, float *y) {
    int n8 = C >> 3;
    if (n8 <= 0 || K <= 0) return;
    const int c_stride_bytes = C * (int)sizeof(float);
    uint32_t saved = 0;
    const float *wp, *xp;
    int j;
    __asm__ __volatile__(
        "vmrs       %[j], fpscr\n\t"
        "str        %[j], %[saved]\n\t"
        "bic        %[j], %[j], #0x00370000\n\t"
        "orr        %[j], %[j], #0x00070000\n\t"
        "vmsr       fpscr, %[j]\n\t"
        "0:\n\t"
        "vldmia.32  %[b]!, {s16-s23}\n\t"
        "mov        %[wp], %[w]\n\t"
        "mov        %[xp], %[x]\n\t"
        "mov        %[j], %[K]\n\t"
        "1:\n\t"
        "vldmia.32  %[wp], {s8-s15}\n\t"
        "vldmia.32  %[xp], {s24-s31}\n\t"
        "vmla.f32   s16, s8, s24\n\t"
        "add        %[wp], %[wp], %[cstr]\n\t"
        "add        %[xp], %[xp], %[xstr]\n\t"
        "subs       %[j], %[j], #1\n\t"
        "bne        1b\n\t"
        "vstmia.32  %[y]!, {s16-s23}\n\t"
        "add        %[w], %[w], #32\n\t"
        "add        %[x], %[x], #32\n\t"
        "subs       %[n8], %[n8], #1\n\t"
        "bne        0b\n\t"
        "ldr        %[j], %[saved]\n\t"
        "vmsr       fpscr, %[j]\n\t"
        : [b] "+r"(b), [w] "+r"(w), [x] "+r"(x), [y] "+r"(y), [n8] "+r"(n8),
          [saved] "+m"(saved), [wp] "=&r"(wp), [xp] "=&r"(xp), [j] "=&r"(j)
        : [K] "r"(K), [cstr] "r"(c_stride_bytes), [xstr] "r"(x_stride_bytes)
        : "cc", "memory",
          "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=8, STRIDE=1) LayerNorm/AdaLN kernel. Requires dim >= 8 and (dim & 7) == 0. */
__attribute__((noinline)) void serce_norm_vfpvec(const float *x, int T, int dim, const float *g, const float *b, float *y) {
    const int n8 = dim >> 3;
    const float inv_dim = 1.0f / (float)dim;
    _Alignas(8) float acc[8];
    const float zero = 0.0f;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * dim;
        const float *xp = xt;
        int c = n8;
        uint32_t saved = 0, tmp;
        __asm__ __volatile__(
            "vldr.32    s0, [%[z]]\n\t"
            "vmrs       %[tmp], fpscr\n\t"
            "str        %[tmp], %[saved]\n\t"
            "bic        %[tmp], %[tmp], #0x00370000\n\t"
            "orr        %[tmp], %[tmp], #0x00070000\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vmov.f32   s16, s0\n\t"
            "mov        r0, r0\n\t"
            "1:\n\t"
            "vldmia.32  %[xp]!, {s8-s15}\n\t"
            "vadd.f32   s16, s16, s8\n\t"
            "subs       %[c], %[c], #1\n\t"
            "bne        1b\n\t"
            "ldr        %[tmp], %[saved]\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vstmia.32  %[acc], {s16-s23}\n\t"
            : [xp] "+r"(xp), [c] "+r"(c), [saved] "+m"(saved), [tmp] "=&r"(tmp)
            : [z] "r"(&zero), [acc] "r"(acc)
            : "cc", "memory", "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11"
        );
        const float mean = ((acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7])) * inv_dim;
        const float neg_mean = -mean;
        xp = xt;
        c = n8;
        __asm__ __volatile__(
            "vldr.32    s0, [%[z]]\n\t"
            "vldr.32    s1, [%[nm]]\n\t"
            "vmrs       %[tmp], fpscr\n\t"
            "str        %[tmp], %[saved]\n\t"
            "bic        %[tmp], %[tmp], #0x00370000\n\t"
            "orr        %[tmp], %[tmp], #0x00070000\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vmov.f32   s16, s0\n\t"
            "mov        r0, r0\n\t"
            "1:\n\t"
            "vldmia.32  %[xp]!, {s8-s15}\n\t"
            "vadd.f32   s24, s8, s1\n\t"
            "subs       %[c], %[c], #1\n\t"
            "vmla.f32   s16, s24, s24\n\t"
            "bne        1b\n\t"
            "ldr        %[tmp], %[saved]\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vstmia.32  %[acc], {s16-s23}\n\t"
            : [xp] "+r"(xp), [c] "+r"(c), [saved] "+m"(saved), [tmp] "=&r"(tmp)
            : [z] "r"(&zero), [nm] "r"(&neg_mean), [acc] "r"(acc)
            : "cc", "memory", "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
        );
        const float var = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
        const float inv = 1.0f / sqrtf(var * inv_dim + 1e-5f);
        xp = xt;
        const float *gp = g, *bp = b;
        float *yp = y + (size_t)t * dim;
        c = n8;
        __asm__ __volatile__(
            "vldr.32    s0, [%[nm]]\n\t"
            "vldr.32    s1, [%[inv]]\n\t"
            "vmrs       %[tmp], fpscr\n\t"
            "str        %[tmp], %[saved]\n\t"
            "bic        %[tmp], %[tmp], #0x00370000\n\t"
            "orr        %[tmp], %[tmp], #0x00070000\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "1:\n\t"
            "vldmia.32  %[xp]!, {s8-s15}\n\t"
            "vldmia.32  %[gp]!, {s24-s31}\n\t"
            "vldmia.32  %[bp]!, {s16-s23}\n\t"
            "vadd.f32   s8, s8, s0\n\t"
            "mov        r0, r0\n\t"
            "vmul.f32   s8, s8, s1\n\t"
            "subs       %[c], %[c], #1\n\t"
            "vmla.f32   s16, s8, s24\n\t"
            "vstmia.32  %[yp]!, {s16-s23}\n\t"
            "bne        1b\n\t"
            "ldr        %[tmp], %[saved]\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            : [xp] "+r"(xp), [gp] "+r"(gp), [bp] "+r"(bp), [yp] "+r"(yp), [c] "+r"(c),
              [saved] "+m"(saved), [tmp] "=&r"(tmp)
            : [nm] "r"(&neg_mean), [inv] "r"(&inv)
            : "cc", "memory", "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
        );
    }
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=4, STRIDE=1) attention P@V accumulator. */
__attribute__((noinline)) void serce_attn_av_vfpvec(const float *p, const float *v, int v_stride_bytes, int n, int hd,
                                                    float *out) {
    if (n <= 0) {
        if (hd > 0) memset(out, 0, sizeof(float) * (size_t)hd);
        return;
    }
    const float zero = 0.0f;
    uint32_t saved = 0, tmp;
    int d = 0;
    for (; d + 16 <= hd; d += 16) {
        const float *pp = p, *vp = v + d;
        int j = n;
        const int vskip = v_stride_bytes - 48;
        __asm__ __volatile__(
            "vldr.32    s0, [%[z]]\n\t"
            "vmrs       %[tmp], fpscr\n\t"
            "str        %[tmp], %[saved]\n\t"
            "bic        %[tmp], %[tmp], #0x00370000\n\t"
            "orr        %[tmp], %[tmp], #0x00030000\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vmov.f32   s16, s0\n\t"
            "mov        r0, r0\n\t"
            "vmov.f32   s20, s0\n\t"
            "mov        r0, r0\n\t"
            "vmov.f32   s24, s0\n\t"
            "mov        r0, r0\n\t"
            "vmov.f32   s28, s0\n\t"
            "1:\n\t"
            "vldmia.32  %[pp]!, {s0}\n\t"
            "vldmia.32  %[vp]!, {s8-s11}\n\t"
            "vmla.f32   s16, s8, s0\n\t"
            "vldmia.32  %[vp]!, {s12-s15}\n\t"
            "vmla.f32   s20, s12, s0\n\t"
            "vldmia.32  %[vp]!, {s8-s11}\n\t"
            "vmla.f32   s24, s8, s0\n\t"
            "vldmia.32  %[vp],  {s12-s15}\n\t"
            "vmla.f32   s28, s12, s0\n\t"
            "add        %[vp], %[vp], %[vskip]\n\t"
            "subs       %[j], %[j], #1\n\t"
            "bne        1b\n\t"
            "ldr        %[tmp], %[saved]\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vstmia.32  %[out], {s16-s31}\n\t"
            : [pp] "+r"(pp), [vp] "+r"(vp), [j] "+r"(j), [saved] "+m"(saved), [tmp] "=&r"(tmp)
            : [z] "r"(&zero), [vskip] "r"(vskip), [out] "r"(out + d)
            : "cc", "memory",
              "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
        );
    }
    for (; d + 4 <= hd; d += 4) {
        const float *pp = p, *vp = v + d;
        int j = n;
        __asm__ __volatile__(
            "vldr.32    s0, [%[z]]\n\t"
            "vmrs       %[tmp], fpscr\n\t"
            "str        %[tmp], %[saved]\n\t"
            "bic        %[tmp], %[tmp], #0x00370000\n\t"
            "orr        %[tmp], %[tmp], #0x00030000\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vmov.f32   s16, s0\n\t"
            "mov        r0, r0\n\t"
            "1:\n\t"
            "vldmia.32  %[pp]!, {s0}\n\t"
            "vldmia.32  %[vp], {s8-s11}\n\t"
            "vmla.f32   s16, s8, s0\n\t"
            "add        %[vp], %[vp], %[vstr]\n\t"
            "subs       %[j], %[j], #1\n\t"
            "bne        1b\n\t"
            "ldr        %[tmp], %[saved]\n\t"
            "vmsr       fpscr, %[tmp]\n\t"
            "vstmia.32  %[out], {s16-s19}\n\t"
            : [pp] "+r"(pp), [vp] "+r"(vp), [j] "+r"(j), [saved] "+m"(saved), [tmp] "=&r"(tmp)
            : [z] "r"(&zero), [vstr] "r"(v_stride_bytes), [out] "r"(out + d)
            : "cc", "memory", "d0", "d4", "d5", "d8", "d9"
        );
    }
    const int v_stride = v_stride_bytes / (int)sizeof(float);
    for (; d < hd; d++) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += p[j] * v[(size_t)j * v_stride + d];
        out[d] = acc;
    }
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=4, STRIDE=1) 2-pixel sliding-window 7x7 depthwise strip kernel, 4 channels.
 * Zero-copy: reads frame pointers from x_rows[0..s_cnt-1] at offset x_off_bytes. Caller must have RunFast active. */
__attribute__((noinline)) void serce_dw7_strip2_vfpvec(const float *w_s0, const float *const *x_rows, int x_off_bytes,
                                                       int s_cnt, int pair_cnt, int ch_bytes, float *d_base) {
    if (s_cnt <= 0 || pair_cnt <= 0) return;
    uint32_t saved = 0;
    const float *const *row_x;
    const float *xp, *wp;
    int s;
    __asm__ __volatile__(
        "mov        %[s], #0\n\t"
        "vmov       s0, %[s]\n\t"
        "vmrs       %[s], fpscr\n\t"
        "str        %[s], %[saved]\n\t"
        "bic        %[s], %[s], #0x00370000\n\t"
        "orr        %[s], %[s], #0x00030000\n\t"
        "vmsr       fpscr, %[s]\n\t"
        "0:\n\t"
        "vmov.f32   s16, s0\n\t"
        "ldr        %[row_x], %[x_rows]\n\t"
        "vmov.f32   s20, s0\n\t"
        "ldr        %[wp], %[w_s0]\n\t"
        "ldr        %[s], %[s_cnt]\n\t"
        "1:\n\t"
        "ldr        %[xp], [%[row_x]], #4\n\t"
        "add        %[xp], %[xp], %[x_off]\n\t"
        "vldmia.32  %[xp], {s24-s27}\n\t"
        "add        %[xp], %[xp], %[ch_b]\n\t"
        "vldmia.32  %[wp]!, {s8-s11}\n\t"
        "vldmia.32  %[xp], {s28-s31}\n\t"
        "add        %[xp], %[xp], %[ch_b]\n\t"
        /* j = 0 */
        "vmla.f32   s16, s8, s24\n\t"
        "vldmia.32  %[wp]!, {s12-s15}\n\t"
        "vmla.f32   s20, s8, s28\n\t"
        "vldmia.32  %[xp], {s24-s27}\n\t"
        "add        %[xp], %[xp], %[ch_b]\n\t"
        /* j = 1 */
        "vmla.f32   s16, s12, s28\n\t"
        "vldmia.32  %[wp]!, {s8-s11}\n\t"
        "vmla.f32   s20, s12, s24\n\t"
        "vldmia.32  %[xp], {s28-s31}\n\t"
        "add        %[xp], %[xp], %[ch_b]\n\t"
        /* j = 2 */
        "vmla.f32   s16, s8, s24\n\t"
        "vldmia.32  %[wp]!, {s12-s15}\n\t"
        "vmla.f32   s20, s8, s28\n\t"
        "vldmia.32  %[xp], {s24-s27}\n\t"
        "add        %[xp], %[xp], %[ch_b]\n\t"
        /* j = 3 */
        "vmla.f32   s16, s12, s28\n\t"
        "vldmia.32  %[wp]!, {s8-s11}\n\t"
        "vmla.f32   s20, s12, s24\n\t"
        "vldmia.32  %[xp], {s28-s31}\n\t"
        "add        %[xp], %[xp], %[ch_b]\n\t"
        /* j = 4 */
        "vmla.f32   s16, s8, s24\n\t"
        "vldmia.32  %[wp]!, {s12-s15}\n\t"
        "vmla.f32   s20, s8, s28\n\t"
        "vldmia.32  %[xp], {s24-s27}\n\t"
        "add        %[xp], %[xp], %[ch_b]\n\t"
        /* j = 5 */
        "vmla.f32   s16, s12, s28\n\t"
        "vldmia.32  %[wp]!, {s8-s11}\n\t"
        "vmla.f32   s20, s12, s24\n\t"
        "vldmia.32  %[xp], {s28-s31}\n\t"
        "pld        [%[xp], %[ch_b]]\n\t"
        /* j = 6 */
        "vmla.f32   s16, s8, s24\n\t"
        "pld        [%[wp], #64]\n\t"
        "vmla.f32   s20, s8, s28\n\t"
        "subs       %[s], %[s], #1\n\t"
        "bne        1b\n\t"
        "vstmia.32  %[d_base], {s16-s19}\n\t"
        "add        %[d_base], %[d_base], %[ch_b]\n\t"
        "vstmia.32  %[d_base], {s20-s23}\n\t"
        "add        %[d_base], %[d_base], %[ch_b]\n\t"
        "add        %[x_off], %[x_off], %[ch_b], lsl #1\n\t"
        "subs       %[pair_cnt], %[pair_cnt], #1\n\t"
        "bne        0b\n\t"
        "ldr        %[s], %[saved]\n\t"
        "vmsr       fpscr, %[s]\n\t"
        : [x_off] "+r"(x_off_bytes), [pair_cnt] "+r"(pair_cnt), [d_base] "+r"(d_base),
          [row_x] "=&r"(row_x), [xp] "=&r"(xp), [wp] "=&r"(wp), [s] "=&r"(s),
          [saved] "+m"(saved)
        : [w_s0] "m"(w_s0), [x_rows] "m"(x_rows), [s_cnt] "m"(s_cnt), [ch_b] "r"(ch_bytes)
        : "cc", "memory",
          "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=8, STRIDE=1) FrameNorm (eps=1e-6f). Requires F>=1, ch>=8, (ch&7)==0, ch<=128. */
__attribute__((noinline)) void serce_frame_norm_vfpvec(float *x, int F, int ch, const float *g, const float *b) {
    if (F <= 0 || ch < 8 || (ch & 7) != 0 || ch > 128) return;
    const int n8 = (F * ch) >> 3, ch8 = ch >> 3;
    const float inv_n = 1.0f / (float)(F * ch), zero = 0.0f;
    _Alignas(8) float acc[8];
    const float *xp = x;
    int c = n8;
    uint32_t saved = 0, tmp;
    __asm__ __volatile__(
        "vldr.32    s0, [%[z]]\n\t"
        "vmrs       %[tmp], fpscr\n\t"
        "str        %[tmp], %[saved]\n\t"
        "bic        %[tmp], %[tmp], #0x00370000\n\t"
        "orr        %[tmp], %[tmp], #0x00070000\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "vmov.f32   s16, s0\n\t"
        "mov        r0, r0\n\t"
        "1:\n\t"
        "vldmia.32  %[xp]!, {s8-s15}\n\t"
        "vadd.f32   s16, s16, s8\n\t"
        "subs       %[c], %[c], #1\n\t"
        "bne        1b\n\t"
        "ldr        %[tmp], %[saved]\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "vstmia.32  %[acc], {s16-s23}\n\t"
        : [xp] "+r"(xp), [c] "+r"(c), [saved] "+m"(saved), [tmp] "=&r"(tmp)
        : [z] "r"(&zero), [acc] "r"(acc)
        : "cc", "memory", "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11"
    );
    const float mean = ((acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7])) * inv_n;
    const float neg_mean = -mean;
    xp = x;
    c = n8;
    __asm__ __volatile__(
        "vldr.32    s0, [%[z]]\n\t"
        "vldr.32    s1, [%[nm]]\n\t"
        "vmrs       %[tmp], fpscr\n\t"
        "str        %[tmp], %[saved]\n\t"
        "bic        %[tmp], %[tmp], #0x00370000\n\t"
        "orr        %[tmp], %[tmp], #0x00070000\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "vmov.f32   s16, s0\n\t"
        "mov        r0, r0\n\t"
        "1:\n\t"
        "vldmia.32  %[xp]!, {s8-s15}\n\t"
        "vadd.f32   s24, s8, s1\n\t"
        "subs       %[c], %[c], #1\n\t"
        "vmla.f32   s16, s24, s24\n\t"
        "bne        1b\n\t"
        "ldr        %[tmp], %[saved]\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "vstmia.32  %[acc], {s16-s23}\n\t"
        : [xp] "+r"(xp), [c] "+r"(c), [saved] "+m"(saved), [tmp] "=&r"(tmp)
        : [z] "r"(&zero), [nm] "r"(&neg_mean), [acc] "r"(acc)
        : "cc", "memory", "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
    const float var = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    const float inv = 1.0f / sqrtf(var * inv_n + 1e-6f);
    float g_eff[128];
    for (int i = 0; i < ch; i++) g_eff[i] = inv * g[i];
    const float *g_eff_ptr = g_eff;
    float *yp = x;
    const float *gp, *bp;
    int rows = F;
    __asm__ __volatile__(
        "vldr.32    s0, [%[nm]]\n\t"
        "vmrs       %[tmp], fpscr\n\t"
        "str        %[tmp], %[saved]\n\t"
        "bic        %[tmp], %[tmp], #0x00370000\n\t"
        "orr        %[tmp], %[tmp], #0x00070000\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "0:\n\t"
        "ldr        %[gp], %[g_ptr]\n\t"
        "ldr        %[bp], %[b_ptr]\n\t"
        "ldr        %[c], %[ch8_m]\n\t"
        "1:\n\t"
        "vldmia.32  %[yp], {s8-s15}\n\t"
        "vldmia.32  %[gp]!, {s24-s31}\n\t"
        "vldmia.32  %[bp]!, {s16-s23}\n\t"
        "vadd.f32   s8, s8, s0\n\t"
        "subs       %[c], %[c], #1\n\t"
        "vmla.f32   s16, s8, s24\n\t"
        "vstmia.32  %[yp]!, {s16-s23}\n\t"
        "bne        1b\n\t"
        "subs       %[rows], %[rows], #1\n\t"
        "bne        0b\n\t"
        "ldr        %[tmp], %[saved]\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        : [yp] "+r"(yp), [rows] "+r"(rows), [gp] "=&r"(gp), [bp] "=&r"(bp), [c] "=&r"(c),
          [saved] "+m"(saved), [tmp] "=&r"(tmp)
        : [nm] "r"(&neg_mean), [g_ptr] "m"(g_eff_ptr), [b_ptr] "m"(b), [ch8_m] "m"(ch8)
        : "cc", "memory", "d0", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=4, STRIDE=1) gated residual: y[f, c] = x[f, c] + g[c] * d[f, c] for 8*(ch>>3)
 * channels. Safe when y == x. */
__attribute__((noinline)) void serce_add_gated_vfpvec(float *y, const float *x, const float *d, const float *g, int F,
                                                      int ch) {
    const int ch8 = ch >> 3, rem = (ch & 7) * (int)sizeof(float);
    if (ch8 <= 0 || F <= 0) return;
    uint32_t saved = 0;
    const float *gp;
    int c;
    __asm__ __volatile__(
        "vmrs       %[c], fpscr\n\t"
        "str        %[c], %[saved]\n\t"
        "bic        %[c], %[c], #0x00370000\n\t"
        "orr        %[c], %[c], #0x00030000\n\t"
        "vmsr       fpscr, %[c]\n\t"
        "0:\n\t"
        "ldr        %[gp], %[g_ptr]\n\t"
        "ldr        %[c], %[ch8_m]\n\t"
        "1:\n\t"
        "vldmia.32  %[x]!, {s16-s19}\n\t"
        "vldmia.32  %[d]!, {s8-s11}\n\t"
        "vldmia.32  %[gp]!, {s24-s27}\n\t"
        "vmla.f32   s16, s8, s24\n\t"
        "vldmia.32  %[x]!, {s20-s23}\n\t"
        "vldmia.32  %[d]!, {s12-s15}\n\t"
        "vldmia.32  %[gp]!, {s28-s31}\n\t"
        "vmla.f32   s20, s12, s28\n\t"
        "vstmia.32  %[y]!, {s16-s23}\n\t"
        "subs       %[c], %[c], #1\n\t"
        "bne        1b\n\t"
        "add        %[x], %[x], %[rem]\n\t"
        "add        %[d], %[d], %[rem]\n\t"
        "add        %[y], %[y], %[rem]\n\t"
        "subs       %[F], %[F], #1\n\t"
        "bne        0b\n\t"
        "ldr        %[c], %[saved]\n\t"
        "vmsr       fpscr, %[c]\n\t"
        : [y] "+r"(y), [x] "+r"(x), [d] "+r"(d), [F] "+r"(F),
          [gp] "=&r"(gp), [c] "=&r"(c), [saved] "+m"(saved)
        : [g_ptr] "m"(g), [ch8_m] "m"(ch8), [rem] "r"(rem)
        : "cc", "memory",
          "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=8, STRIDE=1) branchless GELU: ReLU(x) - t2 * Q_deg5(t2)^8 (max err 1.88e-6). */
__attribute__((noinline)) void serce_gelu_vfpvec(float *x, size_t n) {
    size_t n8 = n >> 3;
    if (!n8) return;
    static const float gc[8] = {
        5.199999809e+00f,  /* s0: C */
        5.000000000e-01f,  /* s1: 0.5 */
        -5.521781986e-06f, /* s2: c5 */
        1.119504959e-04f,  /* s3: c4 */
        -1.314688998e-04f, /* s4: c3 */
        -7.261062972e-03f, /* s5: c2 */
        -4.196080938e-02f, /* s6: c1 */
        8.409001231e-01f   /* s7: c0 */
    };
    const float *gcp = gc;
    uint32_t saved = 0, tmp;
    __asm__ __volatile__(
        "vldmia.32  %[gc], {s0-s7}\n\t"
        "vmrs       %[tmp], fpscr\n\t"
        "str        %[tmp], %[saved]\n\t"
        "bic        %[tmp], %[tmp], #0x00370000\n\t"
        "orr        %[tmp], %[tmp], #0x00070000\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "1:\n\t"
        "vldmia.32  %[x], {s8-s15}\n\t"
        "vabs.f32   s16, s8\n\t"
        "pld        [%[x], #64]\n\t"
        "vsub.f32   s24, s16, s0\n\t"
        "vadd.f32   s8, s8, s16\n\t"
        "vabs.f32   s24, s24\n\t"
        "vadd.f32   s16, s16, s0\n\t"
        "vmul.f32   s8, s8, s1\n\t"
        "vsub.f32   s16, s16, s24\n\t"
        "vstmia.32  %[x], {s8-s15}\n\t"
        "vmov.f32   s24, s3\n\t"
        "vmla.f32   s24, s16, s2\n\t"
        "vmov.f32   s8, s4\n\t"
        "vmla.f32   s8, s24, s16\n\t"
        "vmov.f32   s24, s5\n\t"
        "vmla.f32   s24, s8, s16\n\t"
        "vmov.f32   s8, s6\n\t"
        "vmla.f32   s8, s24, s16\n\t"
        "vmov.f32   s24, s7\n\t"
        "vmla.f32   s24, s8, s16\n\t"
        "vmul.f32   s24, s24, s24\n\t"
        "vldmia.32  %[x], {s8-s15}\n\t"
        "vmul.f32   s24, s24, s24\n\t"
        "vmul.f32   s24, s24, s24\n\t"
        "vmls.f32   s8, s24, s16\n\t"
        "subs       %[n8], %[n8], #1\n\t"
        "vstmia.32  %[x]!, {s8-s15}\n\t"
        "bne        1b\n\t"
        "ldr        %[tmp], %[saved]\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        : [x] "+r"(x), [n8] "+r"(n8), [saved] "+m"(saved), [tmp] "=&r"(tmp)
        : [gc] "r"(gcp)
        : "cc", "memory",
          "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7",
          "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}

/* Pure ARM integer 2-column burst transpose: packs 4 rows x n cols into n x 4. Safe without VFP vector mode. */
__asm__(
    ".text\n\t"
    ".align 2\n\t"
    ".global serce_pack_x4_arm\n\t"
    ".type serce_pack_x4_arm, %function\n\t"
    "serce_pack_x4_arm:\n\t"
    "push {r4-r11, lr}\n\t"
    "ldr lr, [sp, #36]\n\t"
    "ldr r12, [sp, #40]\n\t"
    "subs lr, lr, #2\n\t"
    "blt 2f\n\t"
    "1:\n\t"
    "ldmia r0!, {r4, r5}\n\t"
    "ldmia r1!, {r6, r7}\n\t"
    "ldmia r2!, {r8, r9}\n\t"
    "ldmia r3!, {r10, r11}\n\t"
    "stmia r12!, {r4, r6, r8, r10}\n\t"
    "stmia r12!, {r5, r7, r9, r11}\n\t"
    "subs lr, lr, #2\n\t"
    "bge 1b\n\t"
    "2:\n\t"
    "cmn lr, #1\n\t"
    "bne 3f\n\t"
    "ldr r4, [r0]\n\t"
    "ldr r6, [r1]\n\t"
    "ldr r8, [r2]\n\t"
    "ldr r10, [r3]\n\t"
    "stmia r12!, {r4, r6, r8, r10}\n\t"
    "3:\n\t"
    "pop {r4-r11, pc}\n\t"
    ".size serce_pack_x4_arm, .-serce_pack_x4_arm\n\t"
);
#endif

#if SERCE_ARMV6_SMLAD
/* ARMv6 SMLAD 3x2 integer GEMM inner kernel, 4x unrolled (42 insns / 48 MACs, 0 stack spills).
 * r0=xp (groups*k2*3 u32 packed s16x2), r1=wp (k2 u32 {w_c0_k0,w_c1_k0,w_c0_k1,w_c1_k1}),
 * r2=k2, r3=out (int32*), [sp+0]=out_stride_bytes, [sp+4]=groups. */
__asm__(
    ".text\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_3x2_smlad\n\t"
    ".type serce_qgemm_3x2_smlad, %function\n\t"
    "serce_qgemm_3x2_smlad:\n\t"
    "cmp r2, #0\n\t"
    "bxle lr\n\t"
    "push {r4-r11, lr}\n\t"
    "ldr r12, [sp, #40]\n\t"
    "cmp r12, #0\n\t"
    "ble 5f\n\t"
    "ldr r14, [sp, #36]\n\t"
    "sub sp, sp, #20\n\t"
    "str r1, [sp, #0]\n\t"
    "str r2, [sp, #4]\n\t"
    "str r3, [sp, #8]\n\t"
    "str r14, [sp, #12]\n\t"
    "str r12, [sp, #16]\n\t"
    "0:\n\t"
    "ldr r1, [sp, #0]\n\t"
    "ldr r2, [sp, #4]\n\t"
    "mov r4, #0\n\t"
    "mov r5, #0\n\t"
    "mov r6, #0\n\t"
    "mov r7, #0\n\t"
    "mov r8, #0\n\t"
    "mov r9, #0\n\t"
    "lsrs r2, r2, #2\n\t"
    "beq 2f\n\t"
    "1:\n\t"
    "ldr r3, [r1], #4\n\t"
    "ldmia r0!, {r10, r11, r12}\n\t"
    "sxtb16 lr, r3\n\t"
    "sxtb16 r3, r3, ror #8\n\t"
    "smlad r4, r10, lr, r4\n\t"
    "smlad r6, r11, lr, r6\n\t"
    "smlad r8, r12, lr, r8\n\t"
    "smlad r5, r10, r3, r5\n\t"
    "smlad r7, r11, r3, r7\n\t"
    "smlad r9, r12, r3, r9\n\t"
    "ldr r3, [r1], #4\n\t"
    "ldmia r0!, {r10, r11, r12}\n\t"
    "sxtb16 lr, r3\n\t"
    "sxtb16 r3, r3, ror #8\n\t"
    "smlad r4, r10, lr, r4\n\t"
    "smlad r6, r11, lr, r6\n\t"
    "smlad r8, r12, lr, r8\n\t"
    "smlad r5, r10, r3, r5\n\t"
    "smlad r7, r11, r3, r7\n\t"
    "smlad r9, r12, r3, r9\n\t"
    "ldr r3, [r1], #4\n\t"
    "ldmia r0!, {r10, r11, r12}\n\t"
    "sxtb16 lr, r3\n\t"
    "sxtb16 r3, r3, ror #8\n\t"
    "smlad r4, r10, lr, r4\n\t"
    "smlad r6, r11, lr, r6\n\t"
    "smlad r8, r12, lr, r8\n\t"
    "smlad r5, r10, r3, r5\n\t"
    "smlad r7, r11, r3, r7\n\t"
    "smlad r9, r12, r3, r9\n\t"
    "ldr r3, [r1], #4\n\t"
    "ldmia r0!, {r10, r11, r12}\n\t"
    "sxtb16 lr, r3\n\t"
    "sxtb16 r3, r3, ror #8\n\t"
    "smlad r4, r10, lr, r4\n\t"
    "smlad r6, r11, lr, r6\n\t"
    "smlad r8, r12, lr, r8\n\t"
    "smlad r5, r10, r3, r5\n\t"
    "smlad r7, r11, r3, r7\n\t"
    "smlad r9, r12, r3, r9\n\t"
    "subs r2, r2, #1\n\t"
    "bne 1b\n\t"
    "2:\n\t"
    "ldr r2, [sp, #4]\n\t"
    "ands r2, r2, #3\n\t"
    "beq 4f\n\t"
    "3:\n\t"
    "ldr r3, [r1], #4\n\t"
    "ldmia r0!, {r10, r11, r12}\n\t"
    "sxtb16 lr, r3\n\t"
    "sxtb16 r3, r3, ror #8\n\t"
    "smlad r4, r10, lr, r4\n\t"
    "smlad r6, r11, lr, r6\n\t"
    "smlad r8, r12, lr, r8\n\t"
    "smlad r5, r10, r3, r5\n\t"
    "smlad r7, r11, r3, r7\n\t"
    "smlad r9, r12, r3, r9\n\t"
    "subs r2, r2, #1\n\t"
    "bne 3b\n\t"
    "4:\n\t"
    "ldr r3, [sp, #8]\n\t"
    "ldr r14, [sp, #12]\n\t"
    "stmia r3, {r4, r5}\n\t"
    "add r3, r3, r14\n\t"
    "stmia r3, {r6, r7}\n\t"
    "add r3, r3, r14\n\t"
    "stmia r3, {r8, r9}\n\t"
    "add r3, r3, r14\n\t"
    "str r3, [sp, #8]\n\t"
    "ldr r12, [sp, #16]\n\t"
    "subs r12, r12, #1\n\t"
    "str r12, [sp, #16]\n\t"
    "bne 0b\n\t"
    "add sp, sp, #20\n\t"
    "5:\n\t"
    "pop {r4-r11, pc}\n\t"
    ".size serce_qgemm_3x2_smlad, .-serce_qgemm_3x2_smlad\n\t"
);
#endif
#if defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__)

/* ARM1176JZF-S VFPv2 short-vector (LEN=8, STRIDE=1): x[i] += y[i] for 8*(n>>3) elements. */
__attribute__((noinline)) void serce_add_vfpvec(float *x, const float *y, size_t n) {
    size_t n8 = n >> 3;
    if (!n8) return;
    uint32_t saved = 0, tmp;
    __asm__ __volatile__(
        "vmrs       %[tmp], fpscr\n\t"
        "str        %[tmp], %[saved]\n\t"
        "bic        %[tmp], %[tmp], #0x00370000\n\t"
        "orr        %[tmp], %[tmp], #0x00070000\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "1:\n\t"
        "vldmia.32  %[x], {s16-s23}\n\t"
        "vldmia.32  %[y]!, {s8-s15}\n\t"
        "pld        [%[y], #64]\n\t"
        "vadd.f32   s16, s16, s8\n\t"
        "subs       %[n8], %[n8], #1\n\t"
        "vstmia.32  %[x]!, {s16-s23}\n\t"
        "bne        1b\n\t"
        "ldr        %[tmp], %[saved]\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        : [x] "+r"(x), [y] "+r"(y), [n8] "+r"(n8), [saved] "+m"(saved), [tmp] "=&r"(tmp)
        :
        : "cc", "memory", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11"
    );
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=8, STRIDE=1): dst[i] = a[i] * b[i] for 8*(n>>3) elements. */
__attribute__((noinline)) void serce_mul_vfpvec(float *dst, const float *a, const float *b, int n) {
    int n8 = n >> 3;
    if (n8 <= 0) return;
    uint32_t saved = 0, tmp;
    __asm__ __volatile__(
        "vmrs       %[tmp], fpscr\n\t"
        "str        %[tmp], %[saved]\n\t"
        "bic        %[tmp], %[tmp], #0x00370000\n\t"
        "orr        %[tmp], %[tmp], #0x00070000\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "1:\n\t"
        "vldmia.32  %[a]!, {s8-s15}\n\t"
        "vldmia.32  %[b]!, {s24-s31}\n\t"
        "vmul.f32   s16, s8, s24\n\t"
        "subs       %[n8], %[n8], #1\n\t"
        "vstmia.32  %[dst]!, {s16-s23}\n\t"
        "bne        1b\n\t"
        "ldr        %[tmp], %[saved]\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        : [dst] "+r"(dst), [a] "+r"(a), [b] "+r"(b), [n8] "+r"(n8), [saved] "+m"(saved), [tmp] "=&r"(tmp)
        :
        : "cc", "memory",
          "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}

/* ARM1176JZF-S VFPv2 short-vector (LEN=8, STRIDE=1): dst[i] += a[i] * b[i] for 8*(n>>3) elements. */
__attribute__((noinline)) void serce_fma_vfpvec(float *dst, const float *a, const float *b, int n) {
    int n8 = n >> 3;
    if (n8 <= 0) return;
    uint32_t saved = 0, tmp;
    __asm__ __volatile__(
        "vmrs       %[tmp], fpscr\n\t"
        "str        %[tmp], %[saved]\n\t"
        "bic        %[tmp], %[tmp], #0x00370000\n\t"
        "orr        %[tmp], %[tmp], #0x00070000\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        "1:\n\t"
        "vldmia.32  %[dst], {s16-s23}\n\t"
        "vldmia.32  %[a]!, {s8-s15}\n\t"
        "vldmia.32  %[b]!, {s24-s31}\n\t"
        "vmla.f32   s16, s8, s24\n\t"
        "subs       %[n8], %[n8], #1\n\t"
        "vstmia.32  %[dst]!, {s16-s23}\n\t"
        "bne        1b\n\t"
        "ldr        %[tmp], %[saved]\n\t"
        "vmsr       fpscr, %[tmp]\n\t"
        : [dst] "+r"(dst), [a] "+r"(a), [b] "+r"(b), [n8] "+r"(n8), [saved] "+m"(saved), [tmp] "=&r"(tmp)
        :
        : "cc", "memory",
          "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"
    );
}
#endif
#endif

#if defined(SERCE_ARMV7_NEON)
/* ARMv7 NEON zero-spill 4x8 quantized GEMM microkernels (0.30 insns/MAC for S6, 0.39 for S8).
 * Works in ARM mode (callable from Thumb-2 via blx).
 * Args: r0=x0, r1=x1, r2=x2, r3=x3, [sp+0]=wp, [sp+4]=k8/k2, [sp+8]=acc (int32[4][8]). */
__asm__(
    ".text\n\t"
    ".syntax unified\n\t"
    ".arm\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_s6_4x8_neon\n\t"
    ".type serce_qgemm_s6_4x8_neon, %function\n\t"
    "serce_qgemm_s6_4x8_neon:\n\t"
    "push {r4, r5, r6, lr}\n\t"
    "vpush {d8-d15}\n\t"
    "ldr r4, [sp, #80]\n\t"
    "ldr r5, [sp, #84]\n\t"
    "ldr r6, [sp, #88]\n\t"
    "vmov.i32 q0, #0\n\t"
    "vmov.i32 q1, #0\n\t"
    "vmov.i32 q2, #0\n\t"
    "vmov.i32 q3, #0\n\t"
    "vmov.i32 q4, #0\n\t"
    "vmov.i32 q5, #0\n\t"
    "vmov.i32 q6, #0\n\t"
    "vmov.i32 q7, #0\n\t"
    "cmp r5, #0\n\t"
    "ble 2f\n\t"
    "1:\n\t"
    "vld1.8 {d24-d27}, [r4]!\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vld1.8 {d24-d27}, [r4]!\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d24, d28\n\t"
    "vmlal.s8 q9,  d24, d29\n\t"
    "vmlal.s8 q10, d24, d30\n\t"
    "vmlal.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "subs r5, r5, #1\n\t"
    "bne 1b\n\t"
    "2:\n\t"
    "vst1.32 {d0-d3},   [r6]!\n\t"
    "vst1.32 {d4-d7},   [r6]!\n\t"
    "vst1.32 {d8-d11},  [r6]!\n\t"
    "vst1.32 {d12-d15}, [r6]!\n\t"
    "vpop {d8-d15}\n\t"
    "pop {r4, r5, r6, pc}\n\t"
    ".size serce_qgemm_s6_4x8_neon, .-serce_qgemm_s6_4x8_neon\n\t"
    "\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_s8_4x8_neon\n\t"
    ".type serce_qgemm_s8_4x8_neon, %function\n\t"
    "serce_qgemm_s8_4x8_neon:\n\t"
    "push {r4, r5, r6, lr}\n\t"
    "vpush {d8-d15}\n\t"
    "ldr r4, [sp, #80]\n\t"
    "ldr r5, [sp, #84]\n\t"
    "ldr r6, [sp, #88]\n\t"
    "vmov.i32 q0, #0\n\t"
    "vmov.i32 q1, #0\n\t"
    "vmov.i32 q2, #0\n\t"
    "vmov.i32 q3, #0\n\t"
    "vmov.i32 q4, #0\n\t"
    "vmov.i32 q5, #0\n\t"
    "vmov.i32 q6, #0\n\t"
    "vmov.i32 q7, #0\n\t"
    "cmp r5, #0\n\t"
    "ble 3f\n\t"
    "lsrs r12, r5, #1\n\t"
    "beq 2f\n\t"
    "1:\n\t"
    "vld1.8 {d24-d27}, [r4]!\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmull.s8 q8,  d26, d28\n\t"
    "vmull.s8 q9,  d26, d29\n\t"
    "vmull.s8 q10, d26, d30\n\t"
    "vmull.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "subs r12, r12, #1\n\t"
    "bne 1b\n\t"
    "2:\n\t"
    "tst r5, #1\n\t"
    "beq 3f\n\t"
    "vld1.8 {d24-d25}, [r4]!\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r0]!\n\t"
    "vld1.8 {d29[]}, [r1]!\n\t"
    "vld1.8 {d30[]}, [r2]!\n\t"
    "vld1.8 {d31[]}, [r3]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "3:\n\t"
    "vst1.32 {d0-d3},   [r6]!\n\t"
    "vst1.32 {d4-d7},   [r6]!\n\t"
    "vst1.32 {d8-d11},  [r6]!\n\t"
    "vst1.32 {d12-d15}, [r6]!\n\t"
    "vpop {d8-d15}\n\t"
    "pop {r4, r5, r6, pc}\n\t"
    ".size serce_qgemm_s8_4x8_neon, .-serce_qgemm_s8_4x8_neon\n\t"
    "\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_s6_panel_neon\n\t"
    ".type serce_qgemm_s6_panel_neon, %function\n\t"
    "serce_qgemm_s6_panel_neon:\n\t"
    /* r0=xq, r1=x_stride, r2=wp, r3=k8, [sp+0]=sx, [sp+4]=sw, [sp+8]=bias, [sp+12]=y, [sp+16]=y_stride_b, [sp+20]=groups */
    "push {r4-r11, lr}\n\t"
    "sub sp, sp, #4\n\t"
    "vpush {d8-d15}\n\t"
    "ldr r11, [sp, #124]\n\t"
    "cmp r11, #0\n\t"
    "ble 9f\n\t"
    "cmp r3, #0\n\t"
    "ble 9f\n\t"
    "ldr lr,  [sp, #104]\n\t"  /* sx */
    "ldr r10, [sp, #116]\n\t"  /* y */
    "0:\n\t"
    "mov r4, r0\n\t"
    "add r5, r0, r1\n\t"
    "add r6, r5, r1\n\t"
    "add r7, r6, r1\n\t"
    "mov r8, r2\n\t"
    "mov r9, r3\n\t"
    "vmov.i32 q0, #0\n\t"
    "vmov.i32 q1, #0\n\t"
    "vmov.i32 q2, #0\n\t"
    "vmov.i32 q3, #0\n\t"
    "vmov.i32 q4, #0\n\t"
    "vmov.i32 q5, #0\n\t"
    "vmov.i32 q6, #0\n\t"
    "vmov.i32 q7, #0\n\t"
    "1:\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d24, d28\n\t"
    "vmlal.s8 q9,  d24, d29\n\t"
    "vmlal.s8 q10, d24, d30\n\t"
    "vmlal.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "subs r9, r9, #1\n\t"
    "bne 1b\n\t"
    "ldr r8, [sp, #108]\n\t"  /* sw */
    "vld1.32 {d16-d19}, [r8]\n\t"
    "ldr r8, [sp, #112]\n\t"  /* bias */
    "cmp r8, #0\n\t"
    "vmov.i32 q10, #0\n\t"
    "vmov.i32 q11, #0\n\t"
    "beq 2f\n\t"
    "vld1.32 {d20-d23}, [r8]\n\t"
    "2:\n\t"
    "ldr r8, [sp, #120]\n\t"  /* y_stride_b */
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q0, q0\n\t"
    "vcvt.f32.s32 q1, q1\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q0, q13\n\t"
    "vmla.f32 q15, q1, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q2, q2\n\t"
    "vcvt.f32.s32 q3, q3\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q2, q13\n\t"
    "vmla.f32 q15, q3, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q4, q4\n\t"
    "vcvt.f32.s32 q5, q5\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q4, q13\n\t"
    "vmla.f32 q15, q5, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q6, q6\n\t"
    "vcvt.f32.s32 q7, q7\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q6, q13\n\t"
    "vmla.f32 q15, q7, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "add r0, r0, r1, lsl #2\n\t"
    "subs r11, r11, #1\n\t"
    "bne 0b\n\t"
    "9:\n\t"
    "vpop {d8-d15}\n\t"
    "add sp, sp, #4\n\t"
    "pop {r4-r11, pc}\n\t"
    ".size serce_qgemm_s6_panel_neon, .-serce_qgemm_s6_panel_neon\n\t"
    "\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_s8_panel_neon\n\t"
    ".type serce_qgemm_s8_panel_neon, %function\n\t"
    "serce_qgemm_s8_panel_neon:\n\t"
    /* r0=xq, r1=x_stride, r2=wp, r3=k2, [sp+0]=sx, [sp+4]=sw, [sp+8]=bias, [sp+12]=y, [sp+16]=y_stride_b, [sp+20]=groups */
    "push {r4-r11, lr}\n\t"
    "sub sp, sp, #4\n\t"
    "vpush {d8-d15}\n\t"
    "ldr r11, [sp, #124]\n\t"
    "cmp r11, #0\n\t"
    "ble 9f\n\t"
    "cmp r3, #0\n\t"
    "ble 9f\n\t"
    "ldr lr,  [sp, #104]\n\t"  /* sx */
    "ldr r10, [sp, #116]\n\t"  /* y */
    "0:\n\t"
    "mov r4, r0\n\t"
    "add r5, r0, r1\n\t"
    "add r6, r5, r1\n\t"
    "add r7, r6, r1\n\t"
    "mov r8, r2\n\t"
    "vmov.i32 q0, #0\n\t"
    "vmov.i32 q1, #0\n\t"
    "vmov.i32 q2, #0\n\t"
    "vmov.i32 q3, #0\n\t"
    "vmov.i32 q4, #0\n\t"
    "vmov.i32 q5, #0\n\t"
    "vmov.i32 q6, #0\n\t"
    "vmov.i32 q7, #0\n\t"
    "lsrs r12, r3, #1\n\t"
    "beq 2f\n\t"
    "1:\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d26, d28\n\t"
    "vmull.s8 q9,  d26, d29\n\t"
    "vmull.s8 q10, d26, d30\n\t"
    "vmull.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "subs r12, r12, #1\n\t"
    "bne 1b\n\t"
    "2:\n\t"
    "tst r3, #1\n\t"
    "beq 3f\n\t"
    "vld1.8 {d24-d25}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "3:\n\t"
    "ldr r8, [sp, #108]\n\t"  /* sw */
    "vld1.32 {d16-d19}, [r8]\n\t"
    "ldr r8, [sp, #112]\n\t"  /* bias */
    "cmp r8, #0\n\t"
    "vmov.i32 q10, #0\n\t"
    "vmov.i32 q11, #0\n\t"
    "beq 4f\n\t"
    "vld1.32 {d20-d23}, [r8]\n\t"
    "4:\n\t"
    "ldr r8, [sp, #120]\n\t"  /* y_stride_b */
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q0, q0\n\t"
    "vcvt.f32.s32 q1, q1\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q0, q13\n\t"
    "vmla.f32 q15, q1, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q2, q2\n\t"
    "vcvt.f32.s32 q3, q3\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q2, q13\n\t"
    "vmla.f32 q15, q3, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q4, q4\n\t"
    "vcvt.f32.s32 q5, q5\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q4, q13\n\t"
    "vmla.f32 q15, q5, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q6, q6\n\t"
    "vcvt.f32.s32 q7, q7\n\t"
    "vorr q14, q10, q10\n\t"
    "vorr q15, q11, q11\n\t"
    "vmla.f32 q14, q6, q13\n\t"
    "vmla.f32 q15, q7, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "add r0, r0, r1, lsl #2\n\t"
    "subs r11, r11, #1\n\t"
    "bne 0b\n\t"
    "9:\n\t"
    "vpop {d8-d15}\n\t"
    "add sp, sp, #4\n\t"
    "pop {r4-r11, pc}\n\t"
    ".size serce_qgemm_s8_panel_neon, .-serce_qgemm_s8_panel_neon\n\t"
    "\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_s6_res_panel_neon\n\t"
    ".type serce_qgemm_s6_res_panel_neon, %function\n\t"
    "serce_qgemm_s6_res_panel_neon:\n\t"
    /* r0=xq, r1=x_stride, r2=wp, r3=k8, [sp+0]=sx, [sp+4]=sw_eff, [sp+8]=b_eff, [sp+12]=res, [sp+16]=y, [sp+20]=y_stride_b, [sp+24]=groups */
    "push {r4-r11, lr}\n\t"
    "sub sp, sp, #4\n\t"
    "vpush {d8-d15}\n\t"
    "ldr r11, [sp, #128]\n\t"
    "cmp r11, #0\n\t"
    "ble 9f\n\t"
    "cmp r3, #0\n\t"
    "ble 9f\n\t"
    "ldr lr,  [sp, #104]\n\t"  /* sx */
    "ldr r12, [sp, #116]\n\t"  /* res */
    "ldr r10, [sp, #120]\n\t"  /* y */
    "0:\n\t"
    "mov r4, r0\n\t"
    "add r5, r0, r1\n\t"
    "add r6, r5, r1\n\t"
    "add r7, r6, r1\n\t"
    "mov r8, r2\n\t"
    "mov r9, r3\n\t"
    "vmov.i32 q0, #0\n\t"
    "vmov.i32 q1, #0\n\t"
    "vmov.i32 q2, #0\n\t"
    "vmov.i32 q3, #0\n\t"
    "vmov.i32 q4, #0\n\t"
    "vmov.i32 q5, #0\n\t"
    "vmov.i32 q6, #0\n\t"
    "vmov.i32 q7, #0\n\t"
    "1:\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d24, d28\n\t"
    "vmlal.s8 q9,  d24, d29\n\t"
    "vmlal.s8 q10, d24, d30\n\t"
    "vmlal.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "subs r9, r9, #1\n\t"
    "bne 1b\n\t"
    "ldr r8, [sp, #108]\n\t"  /* sw_eff */
    "vld1.32 {d16-d19}, [r8]\n\t"
    "ldr r8, [sp, #112]\n\t"  /* b_eff */
    "cmp r8, #0\n\t"
    "vmov.i32 q10, #0\n\t"
    "vmov.i32 q11, #0\n\t"
    "beq 2f\n\t"
    "vld1.32 {d20-d23}, [r8]\n\t"
    "2:\n\t"
    "ldr r8, [sp, #124]\n\t"  /* y_stride_b */
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q0, q0\n\t"
    "vcvt.f32.s32 q1, q1\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q0, q13\n\t"
    "vmla.f32 q15, q1, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q2, q2\n\t"
    "vcvt.f32.s32 q3, q3\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q2, q13\n\t"
    "vmla.f32 q15, q3, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q4, q4\n\t"
    "vcvt.f32.s32 q5, q5\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q4, q13\n\t"
    "vmla.f32 q15, q5, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q6, q6\n\t"
    "vcvt.f32.s32 q7, q7\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q6, q13\n\t"
    "vmla.f32 q15, q7, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "add r0, r0, r1, lsl #2\n\t"
    "subs r11, r11, #1\n\t"
    "bne 0b\n\t"
    "9:\n\t"
    "vpop {d8-d15}\n\t"
    "add sp, sp, #4\n\t"
    "pop {r4-r11, pc}\n\t"
    ".size serce_qgemm_s6_res_panel_neon, .-serce_qgemm_s6_res_panel_neon\n\t"
    "\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_s8_res_panel_neon\n\t"
    ".type serce_qgemm_s8_res_panel_neon, %function\n\t"
    "serce_qgemm_s8_res_panel_neon:\n\t"
    /* r0=xq, r1=x_stride, r2=wp, r3=k2, [sp+0]=sx, [sp+4]=sw_eff, [sp+8]=b_eff, [sp+12]=res, [sp+16]=y, [sp+20]=y_stride_b, [sp+24]=groups */
    "push {r4-r11, lr}\n\t"
    "sub sp, sp, #4\n\t"
    "vpush {d8-d15}\n\t"
    "ldr r11, [sp, #128]\n\t"
    "cmp r11, #0\n\t"
    "ble 9f\n\t"
    "cmp r3, #0\n\t"
    "ble 9f\n\t"
    "ldr lr,  [sp, #104]\n\t"  /* sx */
    "ldr r12, [sp, #116]\n\t"  /* res */
    "ldr r10, [sp, #120]\n\t"  /* y */
    "0:\n\t"
    "mov r4, r0\n\t"
    "add r5, r0, r1\n\t"
    "add r6, r5, r1\n\t"
    "add r7, r6, r1\n\t"
    "mov r8, r2\n\t"
    "vmov.i32 q0, #0\n\t"
    "vmov.i32 q1, #0\n\t"
    "vmov.i32 q2, #0\n\t"
    "vmov.i32 q3, #0\n\t"
    "vmov.i32 q4, #0\n\t"
    "vmov.i32 q5, #0\n\t"
    "vmov.i32 q6, #0\n\t"
    "vmov.i32 q7, #0\n\t"
    "lsrs r9, r3, #1\n\t"
    "beq 2f\n\t"
    "1:\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d26, d28\n\t"
    "vmull.s8 q9,  d26, d29\n\t"
    "vmull.s8 q10, d26, d30\n\t"
    "vmull.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "subs r9, r9, #1\n\t"
    "bne 1b\n\t"
    "2:\n\t"
    "tst r3, #1\n\t"
    "beq 3f\n\t"
    "vld1.8 {d24-d25}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "3:\n\t"
    "ldr r8, [sp, #108]\n\t"  /* sw_eff */
    "vld1.32 {d16-d19}, [r8]\n\t"
    "ldr r8, [sp, #112]\n\t"  /* b_eff */
    "cmp r8, #0\n\t"
    "vmov.i32 q10, #0\n\t"
    "vmov.i32 q11, #0\n\t"
    "beq 4f\n\t"
    "vld1.32 {d20-d23}, [r8]\n\t"
    "4:\n\t"
    "ldr r8, [sp, #124]\n\t"  /* y_stride_b */
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q0, q0\n\t"
    "vcvt.f32.s32 q1, q1\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q0, q13\n\t"
    "vmla.f32 q15, q1, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q2, q2\n\t"
    "vcvt.f32.s32 q3, q3\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q2, q13\n\t"
    "vmla.f32 q15, q3, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q4, q4\n\t"
    "vcvt.f32.s32 q5, q5\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q4, q13\n\t"
    "vmla.f32 q15, q5, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q6, q6\n\t"
    "vcvt.f32.s32 q7, q7\n\t"
    "vld1.32 {d28-d31}, [r12], r8\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q6, q13\n\t"
    "vmla.f32 q15, q7, q12\n\t"
    "vst1.32 {d28-d31}, [r10], r8\n\t"
    "add r0, r0, r1, lsl #2\n\t"
    "subs r11, r11, #1\n\t"
    "bne 0b\n\t"
    "9:\n\t"
    "vpop {d8-d15}\n\t"
    "add sp, sp, #4\n\t"
    "pop {r4-r11, pc}\n\t"
    ".size serce_qgemm_s8_res_panel_neon, .-serce_qgemm_s8_res_panel_neon\n\t"
    "\n\t"
    ".align 2\n\t"
    ".global serce_qgemm_s6_res_bf16_panel_neon\n\t"
    ".type serce_qgemm_s6_res_bf16_panel_neon, %function\n\t"
    "serce_qgemm_s6_res_bf16_panel_neon:\n\t"
    /* r0=xq, r1=x_stride, r2=wp, r3=k8, [sp+0]=sx, [sp+4]=sw_eff, [sp+8]=b_eff, [sp+12]=res(bf16), [sp+16]=y(bf16), [sp+20]=y_stride_b, [sp+24]=groups */
    "push {r4-r11, lr}\n\t"
    "sub sp, sp, #4\n\t"
    "vpush {d8-d15}\n\t"
    "ldr r11, [sp, #128]\n\t"
    "cmp r11, #0\n\t"
    "ble 9f\n\t"
    "cmp r3, #0\n\t"
    "ble 9f\n\t"
    "ldr lr,  [sp, #104]\n\t"  /* sx */
    "ldr r12, [sp, #116]\n\t"  /* res */
    "ldr r10, [sp, #120]\n\t"  /* y */
    "0:\n\t"
    "mov r4, r0\n\t"
    "add r5, r0, r1\n\t"
    "add r6, r5, r1\n\t"
    "add r7, r6, r1\n\t"
    "mov r8, r2\n\t"
    "mov r9, r3\n\t"
    "vmov.i32 q0, #0\n\t"
    "vmov.i32 q1, #0\n\t"
    "vmov.i32 q2, #0\n\t"
    "vmov.i32 q3, #0\n\t"
    "vmov.i32 q4, #0\n\t"
    "vmov.i32 q5, #0\n\t"
    "vmov.i32 q6, #0\n\t"
    "vmov.i32 q7, #0\n\t"
    "1:\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmull.s8 q8,  d24, d28\n\t"
    "vmull.s8 q9,  d24, d29\n\t"
    "vmull.s8 q10, d24, d30\n\t"
    "vmull.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vld1.8 {d24-d27}, [r8]!\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d24, d28\n\t"
    "vmlal.s8 q9,  d24, d29\n\t"
    "vmlal.s8 q10, d24, d30\n\t"
    "vmlal.s8 q11, d24, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d25, d28\n\t"
    "vmlal.s8 q9,  d25, d29\n\t"
    "vmlal.s8 q10, d25, d30\n\t"
    "vmlal.s8 q11, d25, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d26, d28\n\t"
    "vmlal.s8 q9,  d26, d29\n\t"
    "vmlal.s8 q10, d26, d30\n\t"
    "vmlal.s8 q11, d26, d31\n\t"
    "vld1.8 {d28[]}, [r4]!\n\t"
    "vld1.8 {d29[]}, [r5]!\n\t"
    "vld1.8 {d30[]}, [r6]!\n\t"
    "vld1.8 {d31[]}, [r7]!\n\t"
    "vmlal.s8 q8,  d27, d28\n\t"
    "vmlal.s8 q9,  d27, d29\n\t"
    "vmlal.s8 q10, d27, d30\n\t"
    "vmlal.s8 q11, d27, d31\n\t"
    "vaddw.s16 q0, q0, d16\n\t"
    "vaddw.s16 q1, q1, d17\n\t"
    "vaddw.s16 q2, q2, d18\n\t"
    "vaddw.s16 q3, q3, d19\n\t"
    "vaddw.s16 q4, q4, d20\n\t"
    "vaddw.s16 q5, q5, d21\n\t"
    "vaddw.s16 q6, q6, d22\n\t"
    "vaddw.s16 q7, q7, d23\n\t"
    "subs r9, r9, #1\n\t"
    "bne 1b\n\t"
    "ldr r8, [sp, #108]\n\t"  /* sw_eff */
    "vld1.32 {d16-d19}, [r8]\n\t"
    "ldr r8, [sp, #112]\n\t"  /* b_eff */
    "cmp r8, #0\n\t"
    "vmov.i32 q10, #0\n\t"
    "vmov.i32 q11, #0\n\t"
    "beq 2f\n\t"
    "vld1.32 {d20-d23}, [r8]\n\t"
    "2:\n\t"
    "ldr r8, [sp, #124]\n\t"  /* y_stride_b */
    "vld1.16 {d24-d25}, [r12], r8\n\t"
    "vshll.u16 q14, d24, #16\n\t"
    "vshll.u16 q15, d25, #16\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q0, q0\n\t"
    "vcvt.f32.s32 q1, q1\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q0, q13\n\t"
    "vmla.f32 q15, q1, q12\n\t"
    "vrshrn.i32 d24, q14, #16\n\t"
    "vrshrn.i32 d25, q15, #16\n\t"
    "vst1.16 {d24-d25}, [r10], r8\n\t"
    "vld1.16 {d24-d25}, [r12], r8\n\t"
    "vshll.u16 q14, d24, #16\n\t"
    "vshll.u16 q15, d25, #16\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q2, q2\n\t"
    "vcvt.f32.s32 q3, q3\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q2, q13\n\t"
    "vmla.f32 q15, q3, q12\n\t"
    "vrshrn.i32 d24, q14, #16\n\t"
    "vrshrn.i32 d25, q15, #16\n\t"
    "vst1.16 {d24-d25}, [r10], r8\n\t"
    "vld1.16 {d24-d25}, [r12], r8\n\t"
    "vshll.u16 q14, d24, #16\n\t"
    "vshll.u16 q15, d25, #16\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q4, q4\n\t"
    "vcvt.f32.s32 q5, q5\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q4, q13\n\t"
    "vmla.f32 q15, q5, q12\n\t"
    "vrshrn.i32 d24, q14, #16\n\t"
    "vrshrn.i32 d25, q15, #16\n\t"
    "vst1.16 {d24-d25}, [r10], r8\n\t"
    "vld1.16 {d24-d25}, [r12], r8\n\t"
    "vshll.u16 q14, d24, #16\n\t"
    "vshll.u16 q15, d25, #16\n\t"
    "ldr r9, [lr], #4\n\t"
    "vdup.32 q12, r9\n\t"
    "vmul.f32 q13, q12, q8\n\t"
    "vmul.f32 q12, q12, q9\n\t"
    "vcvt.f32.s32 q6, q6\n\t"
    "vcvt.f32.s32 q7, q7\n\t"
    "vadd.f32 q14, q14, q10\n\t"
    "vadd.f32 q15, q15, q11\n\t"
    "vmla.f32 q14, q6, q13\n\t"
    "vmla.f32 q15, q7, q12\n\t"
    "vrshrn.i32 d24, q14, #16\n\t"
    "vrshrn.i32 d25, q15, #16\n\t"
    "vst1.16 {d24-d25}, [r10], r8\n\t"
    "add r0, r0, r1, lsl #2\n\t"
    "subs r11, r11, #1\n\t"
    "bne 0b\n\t"
    "9:\n\t"
    "vpop {d8-d15}\n\t"
    "add sp, sp, #4\n\t"
    "pop {r4-r11, pc}\n\t"
    ".size serce_qgemm_s6_res_bf16_panel_neon, .-serce_qgemm_s6_res_bf16_panel_neon\n\t"
#if defined(__thumb__)
    ".thumb\n\t"
#endif
);
#endif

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
    void **owned;        /* unpacked fp16 and packed quantized buffers */
    uint32_t n_owned;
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
    int aper_idx[N_FREQ][2]; /* aperiodicity interpolation: two (band, weight) taps per FFT bin */
    float aper_w[N_FREQ][2];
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
    serce_model *m = calloc(1, sizeof *m);
    if (!m) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    loader_t L = {.err = err, .errlen = errlen};
    serce_loader_open(&L, path, &m->data);
    {
        const char *qe = getenv("SERCE_QUANT");
        L.quant_req = (qe && qe[0] == '1');
        L.is_fast_tr = (!L.failed && !has_tensor(&L, "wh.inp.w") && !has_tensor(&L, "mel.inp.w") && has_tensor(&L, "voc.inp.w"));
    }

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
        float *mp = need(&L, "voc.env_minphase", 2, N_ENV, N_FREQ, 0);
        if (!L.failed && mp && pack_w_inplace(mp, N_ENV, N_FREQ) != 0) {
            snprintf(L.err, L.errlen, "out of memory");
            L.failed = 1;
        }
        m->env_minphase = mp;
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
    loader_close(&L);
    m->owned = L.owned;
    m->n_owned = L.n_owned;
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
        const float pos = (float)(N_APER - 1) / (float)(N_FREQ - 1) * (float)k;
        int i = (int)pos;
        if (i > N_APER - 1) i = N_APER - 1;
        const float lam = pos - (float)i;
        m->aper_idx[k][0] = i;
        m->aper_idx[k][1] = i < N_APER - 1 ? i + 1 : i;
        m->aper_w[k][0] = 1.0f - lam;
        m->aper_w[k][1] = lam;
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
    serce_free_owned(m->owned, m->n_owned);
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
    float film[2 * DEC], g_eff[DEC], b_eff[DEC];
    linear(&m->dec_film[l], spk_bn, 1, film);
    for (int c = 0; c < DEC; c++) {
        const float f = 1.0f + film[c];
        g_eff[c] = m->dec_norm1.g[c] * f;
        b_eff[c] = m->dec_norm1.b[c] * f + film[DEC + c];
    }
    const norm_t fused = {.g = g_eff, .b = b_eff, .dim = DEC};
    layer_norm(&fused, x, F, s->h);
    linear(&m->dec_qkv[l], s->h, F, s->qkv);
    rope_qk(s->qkv, F, 3 * DEC, DEC, HEADS);
    attention(s->qkv, F, DEC, HEADS, WINDOW_HALF, WINDOW_HALF, s->att, s->scores, NULL);
    linear(&m->dec_proj[l], s->att, F, s->tmp);
    add(x, s->tmp, n);

    layer_norm(&m->dec_norm_c, x, F, s->h);
    dwconv(&m->dec_dw, s->h, F, s->att);
    gelu_all(s->att, n);
    linear(&m->dec_pw[l], s->att, F, s->tmp);
    add(x, s->tmp, n);

    enum { DEC_TILE = 16 };
    for (int t0 = 0; t0 < F; t0 += DEC_TILE) {
        const int rows = F - t0 < DEC_TILE ? F - t0 : DEC_TILE;
        float *xt = x + (size_t)t0 * DEC;
        layer_norm(&m->dec_norm2, xt, rows, s->h);
        serce_ffn_gelu_gated(&m->dec_fc1[l], &m->dec_fc2[l], s->h, xt, NULL, 0.0f, NULL, NULL, rows, xt);
    }
}

/* ---------------------------------------------------------------- flow pitch predictor (pitch_flow.py) */

/* Speaker FiLM on h, then n ConvNeXt blocks of width dim; d is scratch. */
static void cnx_stack(const linear_t *film, const cnx_block_t *blocks, int n, int dim, const float *spk_bn, float *h, float *d,
                      int F) {
    float g[2 * VOC];
    linear(film, spk_bn, 1, g);
    for (int t = 0; t < F; t++)
        for (int c = 0; c < dim; c++) h[t * dim + c] = h[t * dim + c] * (1.0f + g[c]) + g[dim + c];
    for (int i = 0; i < n; i++) {
        const cnx_block_t *b = &blocks[i];
        dwconv(&b->dw, h, F, d);
        enum { CNX_TILE = 18 };
        for (int t0 = 0; t0 < F; t0 += CNX_TILE) {
            const int rows = F - t0 < CNX_TILE ? F - t0 : CNX_TILE;
            float *ht = h + (size_t)t0 * dim, *dt = d + (size_t)t0 * dim;
            layer_norm(&b->norm, dt, rows, dt);
            serce_ffn_gelu_gated(&b->pw1, &b->pw2, dt, ht, b->gamma, 0.0f, NULL, NULL, rows, ht);
        }
    }
}

/* Vocoder trunk: latents (F, DEC) -> head output o (F, VOC_OUT); its last features (F, VOC) stay in s->tmp. */
static void vocoder_head(const serce_model *m, const float *latents, const float *spk_bn, int F, float *o, scratch_t *s) {
    float *h = s->h, *d = s->tmp;
    conv1d(&m->voc_inp, latents, F, h);
    cnx_stack(&m->voc_film, m->cnx, 3, VOC, spk_bn, h, d, F);
    layer_norm(&m->voc_norm, h, F, d);
    linear(&m->voc_out, d, F, o);
}

static void add_gated(float *x, const float *gate, const float *y, int T) {
    add_gated_rows(x, x, y, gate, T, FLOW_DIM);
}

/* FlowPitchPredictor.forward for one chunk: v = field(z, t | cond). base: T x FLOW_DIM (bias + cond @ W_cond);
 * z, v: T x channels; h: T x FLOW_DIM. */
static void flow_velocity(const flow_t *f, const float *base, const float *z, float t, int T, float *h, float *v,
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
    memcpy(h, base, sizeof(float) * (size_t)T * D);
    linear_add_slice(&f->in, 0, C, z, T, h);
    for (int l = 0; l < FLOW_LAYERS; l++) { /* AdaLNConformerBlock; mod = shift/scale/gate for attn, conv, ffn */
        const flow_block_t *b = &f->blk[l];
        linear(&b->adaln, temb, 1, mod);
        adaln_norm(h, T, D, mod, mod + D, s->h);
        linear(&b->qkv, s->h, T, s->qkv);
        rope_qk(s->qkv, T, 3 * D, D, HEADS);
        attention(s->qkv, T, D, HEADS, -1, -1, s->att, s->scores, s->att_work);
        linear(&b->proj, s->att, T, s->tmp);
        add_gated(h, mod + 2 * D, s->tmp, T);

        adaln_norm(h, T, D, mod + 3 * D, mod + 4 * D, s->h);
        linear(&b->pw1, s->h, T, s->big); /* GLU: u * sigmoid(g) */
        for (int t2 = 0; t2 < T; t2++)
            for (int c = 0; c < D; c++) s->h[t2 * D + c] = s->big[t2 * 2 * D + c] * sigmoid_nn(s->big[t2 * 2 * D + D + c]);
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
static size_t flow_arena_bytes(int T) {
    return serce_align64(sizeof(float) * (size_t)T * FLOW_COND) +
           serce_align64(sizeof(float) * (size_t)T * FLOW_DIM) * 2 +
           serce_align64(sizeof(float) * (size_t)T * 2);
}

static int flow_sample(const serce_model *m, const float *enc, const float *pred, const float *log_dur, int T, uint64_t *rng, float *z,
                       scratch_t *s, serce_arena_t *a) {
    if (T <= 0) return 0;
    const flow_t *f = &m->flow;
    const int C = f->channels;
    const size_t mark = serce_arena_mark(a);
    float *cond = serce_arena_alloc(a, sizeof(float) * (size_t)T * FLOW_COND);
    float *base = serce_arena_alloc(a, sizeof(float) * (size_t)T * FLOW_DIM);
    float *h = serce_arena_alloc(a, sizeof(float) * (size_t)T * FLOW_DIM);
    float *v = serce_arena_alloc(a, sizeof(float) * (size_t)T * C);
    int rc = -1;
    if (!cond || !base || !h || !v) goto done;
    for (int i = 0; i < T; i++) {
        float *c = cond + (size_t)i * FLOW_COND;
        memcpy(c, enc + (size_t)i * ENC, sizeof(float) * ENC);
        c[ENC] = pred[i * 2] - 5.2f;
        c[ENC + 1] = sigmoid(pred[i * 2 + 1]);
        c[ENC + 2] = log_dur[i];
        memcpy(base + (size_t)i * FLOW_DIM, f->in.b, sizeof(float) * FLOW_DIM);
    }
    linear_add_slice(&f->in, C, FLOW_COND, cond, T, base);
    for (int i = 0; i < T * C; i++) z[i] = rng ? (i % C == C - 1 ? m->pitch_temp : m->rhythm_temp) * gauss(rng) : 0.0f;
    const float dt = 1.0f / FLOW_STEPS;
    for (int k = 0; k < FLOW_STEPS; k++) {
        flow_velocity(f, base, z, (float)k * dt, T, h, v, s);
        for (int i = 0; i < T * C; i++) z[i] += dt * v[i];
    }
    rc = 0;
done:
    serce_arena_reset(a, mark);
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

#ifdef SERCE_SCALAR_KERNEL
static inline float harmonic_sample(float f, double *cyc) {
    const float two_pi = (float)(2.0 * M_PI), inv_sr = 1.0f / (float)SERCE_SR, inv_norm = 1.0f / HARMONIC_NORM;
    double c = *cyc + (double)(f * inv_sr);
    if (c > 0.5) c -= 1.0;
    *cyc = c;
    const float theta = two_pi * (float)c;
    const float inv_f = 1.0f / f;
    const float h1 = 11500.0f * inv_f, h2 = (0.5f * SERCE_SR) * inv_f - 1.0f;
    float n_h = h1 < h2 ? h1 : h2;
    if (n_h < 1.0f) n_h = 1.0f;
    const float top = (float)(int)n_h;
    float half_sin, half_cos, sn, cs;
    sin_cos(0.5f * theta, &half_sin, &half_cos);
    sin_cos((top + 0.5f) * theta, &sn, &cs);
    const float den = 2.0f * half_sin;
    const float pulses = fabsf(den) > 1e-4f ? sn / den - 0.5f
                                            : top - theta * theta * top * (top + 1.0f) * (2.0f * top + 1.0f) / 12.0f;
    return (pulses + (n_h - top) * (cs * half_cos - sn * half_sin)) * sqrtf(f) * inv_norm;
}
#endif

/* Band-limited pulse train following the per-frame F0 sample by sample (harmonic_source in main.py), over the
 * padded span frames need: (F - 1) * hop + 1 interpolated samples, replicated n_fft/2 left and n_fft/2 - 1 right. */
#ifndef SERCE_SCALAR_KERNEL
static inline void harmonic_flush(float *dst, const float *f_buf, const float *th_buf, const float *top_buf,
                                  const float *nh_buf, float *th_half, float *th_top, float *hs_arr, float *hc_arr,
                                  float *sn_arr, float *cs_arr, int cnt) {
    const float inv_norm = 1.0f / HARMONIC_NORM;
    for (int k = 0; k < cnt; k++) {
        th_half[k] = 0.5f * th_buf[k];
        th_top[k] = (top_buf[k] + 0.5f) * th_buf[k];
    }
    sin_cos_arr(th_half, hs_arr, hc_arr, cnt);
    sin_cos_arr(th_top, sn_arr, cs_arr, cnt);
    for (int k = 0; k < cnt; k++) {
        const float half_sin = hs_arr[k], half_cos = hc_arr[k], sn = sn_arr[k], cs = cs_arr[k];
        const float theta = th_buf[k], top = top_buf[k], n_h = nh_buf[k], f = f_buf[k];
        const float den = 2.0f * half_sin;
        const float pulses = fabsf(den) > 1e-4f ? sn / den - 0.5f
                                                : top - theta * theta * top * (top + 1.0f) * (2.0f * top + 1.0f) / 12.0f;
        dst[k] = (pulses + (n_h - top) * (cs * half_cos - sn * half_sin)) * sqrtf(f) * inv_norm;
    }
}
#endif

static void harmonic_source(const float *f0, int F, float *src) {
    double cyc = 0.0;
    int s = 0;
#ifdef SERCE_SCALAR_KERNEL
    for (int k = 0; k < N_FFT / 2; k++) src[s++] = harmonic_sample(f0[0], &cyc);
    const float inv_hop = 1.0f / (float)SERCE_HOP;
    for (int t = 0; t < F - 1; t++) {
        const float f_lo = f0[t], f_hi = f0[t + 1];
        for (int k = 0; k < SERCE_HOP; k++) {
            const float lam = (float)k * inv_hop;
            src[s++] = harmonic_sample(f_lo * (1.0f - lam) + f_hi * lam, &cyc);
        }
    }
    const float f_end = f0[F - 1];
    for (int k = 0; k < N_FFT / 2; k++) src[s++] = harmonic_sample(f_end, &cyc);
#else
    enum { CHUNK = 64 };
    const float two_pi = (float)(2.0 * M_PI), inv_sr = 1.0f / (float)SERCE_SR;
    float f_buf[CHUNK], th_buf[CHUNK], top_buf[CHUNK], nh_buf[CHUNK];
    float th_half[CHUNK], th_top[CHUNK], hs_arr[CHUNK], hc_arr[CHUNK], sn_arr[CHUNK], cs_arr[CHUNK];
    int cnt = 0, out = 0;
#define PUSH_H(fval)                                                                                                           \
    do {                                                                                                                       \
        const float f_ = (fval);                                                                                               \
        double c_ = cyc + (double)(f_ * inv_sr);                                                                               \
        if (c_ > 0.5) c_ -= 1.0;                                                                                               \
        cyc = c_;                                                                                                              \
        const float inv_f_ = 1.0f / f_;                                                                                        \
        const float h1_ = 11500.0f * inv_f_, h2_ = (0.5f * SERCE_SR) * inv_f_ - 1.0f;                                          \
        float nh_ = h1_ < h2_ ? h1_ : h2_;                                                                                     \
        if (nh_ < 1.0f) nh_ = 1.0f;                                                                                            \
        f_buf[cnt] = f_;                                                                                                       \
        th_buf[cnt] = two_pi * (float)c_;                                                                                      \
        nh_buf[cnt] = nh_;                                                                                                     \
        top_buf[cnt] = (float)(int)nh_;                                                                                        \
        if (++cnt == CHUNK) {                                                                                                  \
            harmonic_flush(src + out, f_buf, th_buf, top_buf, nh_buf, th_half, th_top, hs_arr, hc_arr, sn_arr, cs_arr, cnt);   \
            out += cnt;                                                                                                        \
            cnt = 0;                                                                                                           \
        }                                                                                                                      \
    } while (0)
    for (int k = 0; k < N_FFT / 2; k++) PUSH_H(f0[0]);
    const float inv_hop = 1.0f / (float)SERCE_HOP;
    for (int t = 0; t < F - 1; t++) {
        const float f_lo = f0[t], f_hi = f0[t + 1];
        for (int k = 0; k < SERCE_HOP; k++) {
            const float lam = (float)k * inv_hop;
            PUSH_H(f_lo * (1.0f - lam) + f_hi * lam);
        }
    }
    const float f_end = f0[F - 1];
    for (int k = 0; k < N_FFT / 2; k++) PUSH_H(f_end);
#undef PUSH_H
    if (cnt > 0)
        harmonic_flush(src + out, f_buf, th_buf, top_buf, nh_buf, th_half, th_top, hs_arr, hc_arr, sn_arr, cs_arr, cnt);
    (void)s;
#endif
}

/* A frame's F0 in Hz. Not fused into one multiply-add: rounding otherwise than PyTorch adds up in the pulses' phase. */
__attribute__((optimize("fp-contract=off"))) static float frame_f0(const float *head) {
    return expf(4.1f + 2.3f * sigmoid(head[N_ENV])) - 1.0f;
}

/* Head output -> waveform ((F - 1) * hop samples): harmonic source shaped by the envelope and its minimum phase,
 * mixed with random-phase noise by the aperiodic share, inverse FFT, overlap-add. */
static size_t serce_vocode_arena_bytes(int F) {
    enum { BATCH = 32 };
#ifdef SERCE_SCALAR_KERNEL
    const size_t phis_n = (size_t)BATCH * N_FREQ;
#else
    const size_t phis_n = (size_t)(BATCH + 10) * N_FREQ;
#endif
    return serce_align64(sizeof(float) * (size_t)F) +
           serce_align64(sizeof(float) * ((size_t)F * SERCE_HOP + N_FFT)) +
           serce_align64(sizeof(float) * N_FFT) +
           serce_align64(sizeof(fftwf_complex) * N_FREQ) +
           serce_align64(sizeof(float) * phis_n);
}

static int serce_vocode_arena(const serce_model *m, const float *o, int F, uint64_t *rng, float *wav, serce_arena_t *a) {
    if (m->wavehax.present || F < 1 || F > MAX_FRAMES) return -1;
    fast_floats();
    void *own_raw = NULL;
    serce_arena_t local = {0};
    if (!a) {
        const size_t cap = serce_vocode_arena_bytes(F);
        own_raw = fftwf_malloc(cap + 64);
        if (!own_raw) return -1;
        local.base = (unsigned char *)(((uintptr_t)own_raw + 63u) & ~(uintptr_t)63u);
        local.cap = cap;
        a = &local;
    }
    const size_t mark = serce_arena_mark(a);
    const int n_out = (F - 1) * SERCE_HOP;
    float *f0 = serce_arena_alloc(a, sizeof(float) * (size_t)F);
    float *src = serce_arena_alloc(a, sizeof(float) * ((size_t)F * SERCE_HOP + N_FFT));
    float *frame = serce_arena_alloc(a, sizeof(float) * N_FFT);
    fftwf_complex *spec = serce_arena_alloc(a, sizeof(fftwf_complex) * N_FREQ);
    enum { BATCH = 32 }; /* larger batch halves env_minphase DRAM reads; fused zero-init removes memset */
#ifdef SERCE_SCALAR_KERNEL
    float *phis = serce_arena_alloc(a, sizeof(float) * BATCH * N_FREQ);
#else
    float *phis = serce_arena_alloc(a, sizeof(float) * (BATCH + 10) * N_FREQ);
#endif
    if (!f0 || !src || !frame || !spec || !phis) {
        serce_arena_reset(a, mark);
        if (own_raw) fftwf_free(own_raw);
        return -1;
    }
    for (int t = 0; t < F; t++) f0[t] = frame_f0(o + (size_t)t * VOC_OUT);
    harmonic_source(f0, F, src);
    if (n_out > 0) memset(wav, 0, sizeof(float) * (size_t)n_out);
    float log_env[BATCH][N_ENV];
#ifndef SERCE_SCALAR_KERNEL
    float *env_b = phis + (size_t)BATCH * N_FREQ;
    float *ap_b = env_b + N_FREQ, *mag_a = ap_b + N_FREQ, *a_arr = mag_a + N_FREQ, *coh_a = a_arr + N_FREQ;
    float *p_sn = coh_a + N_FREQ, *p_cs = p_sn + N_FREQ, *n_ph = p_cs + N_FREQ, *n_sn = n_ph + N_FREQ, *n_cs = n_sn + N_FREQ;
#endif
    for (int t = 0; t < F; t++) {
        const float *ot = o + (size_t)t * VOC_OUT;
#if defined(SERCE_SCALAR_KERNEL) && defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__)
        if (serce_vfp_vec)
            serce_mul_vfpvec(frame, src + (size_t)t * SERCE_HOP, m->win_analysis, N_FFT);
        else
#endif
            for (int n = 0; n < N_FFT; n++) frame[n] = src[(size_t)t * SERCE_HOP + n] * m->win_analysis[n];
        fftwf_execute_dft_r2c(m->fwd, frame, spec);
        if (t % BATCH == 0) {
            const int rows = F - t < BATCH ? F - t : BATCH;
            for (int r = 0; r < rows; r++)
                for (int b = 0; b < N_ENV; b++) {
                    float v = ot[r * VOC_OUT + b];
                    log_env[r][b] = v < -10.0f ? -10.0f : v > 6.0f ? 6.0f : v;
                }
            linear_packed_zero(m->env_minphase, N_ENV, 0, N_ENV, N_FREQ, log_env[0], rows, phis);
        }
        const float *env = log_env[t % BATCH], *phi = phis + (size_t)(t % BATCH) * N_FREQ, *ap = ot + N_ENV + 2;
        const float voiced = sigmoid_nn(ot[N_ENV + 1]);
#ifdef SERCE_SCALAR_KERNEL
        for (int k = 0; k < N_FREQ; k++) {
            const float mag = expf_nn(env[m->env_idx[k][0]] * m->env_w[k][0] + env[m->env_idx[k][1]] * m->env_w[k][1]);
            float c, sn;
            sin_cos(phi[k], &sn, &c);
            const float h_re = spec[k][0] * c - spec[k][1] * sn, h_im = spec[k][0] * sn + spec[k][1] * c;
            const float aper = sigmoid_nn(ap[m->aper_idx[k][0]] * m->aper_w[k][0] + ap[m->aper_idx[k][1]] * m->aper_w[k][1]);
            const float a_val = 1.0f - voiced * (1.0f - aper);
            const float d = 1.0f - a_val * a_val;
            const float coh = sqrtf(d > 1e-6f ? d : 1e-6f);
            float n_re = 1.0f, n_im = 0.0f;
            if (rng) {
                const uint32_t u = rand24(rng);
                const int ki = (int)(u >> 14);
                const float r = (float)(u & 16383u) * (1.0f / 16384.0f), *tb = serce_sin_table + ki;
                n_im = tb[0] + r * (tb[1] - tb[0]);
                n_re = tb[SIN_STEPS / 4] + r * (tb[SIN_STEPS / 4 + 1] - tb[SIN_STEPS / 4]);
            }
            spec[k][0] = mag * (coh * h_re + a_val * n_re);
            spec[k][1] = mag * (coh * h_im + a_val * n_im);
        }
#else
        if (rng)
            for (int k = 0; k < N_FREQ; k++) n_ph[k] = 2.0f * (float)M_PI * rand01(rng);
        for (int k = 0; k < N_FREQ; k++) {
            env_b[k] = env[m->env_idx[k][0]] * m->env_w[k][0] + env[m->env_idx[k][1]] * m->env_w[k][1];
            ap_b[k] = ap[m->aper_idx[k][0]] * m->aper_w[k][0] + ap[m->aper_idx[k][1]] * m->aper_w[k][1];
        }
        for (int k = 0; k < N_FREQ; k++) mag_a[k] = expf_nn(env_b[k]);
        for (int k = 0; k < N_FREQ; k++) {
            const float a_val = 1.0f - voiced * (1.0f - sigmoid_nn(ap_b[k]));
            a_arr[k] = a_val;
            const float d = 1.0f - a_val * a_val;
            coh_a[k] = sqrtf(d > 1e-6f ? d : 1e-6f);
        }
        sin_cos_arr(phi, p_sn, p_cs, N_FREQ);
        if (rng) {
            sin_cos_arr(n_ph, n_sn, n_cs, N_FREQ);
            for (int k = 0; k < N_FREQ; k++) {
                const float c = p_cs[k], sn = p_sn[k], mag = mag_a[k], coh = coh_a[k], a_val = a_arr[k];
                const float h_re = spec[k][0] * c - spec[k][1] * sn, h_im = spec[k][0] * sn + spec[k][1] * c;
                spec[k][0] = mag * (coh * h_re + a_val * n_cs[k]);
                spec[k][1] = mag * (coh * h_im + a_val * n_sn[k]);
            }
        } else {
            for (int k = 0; k < N_FREQ; k++) {
                const float c = p_cs[k], sn = p_sn[k], mag = mag_a[k], coh = coh_a[k], a_val = a_arr[k];
                const float h_re = spec[k][0] * c - spec[k][1] * sn, h_im = spec[k][0] * sn + spec[k][1] * c;
                spec[k][0] = mag * (coh * h_re + a_val);
                spec[k][1] = mag * (coh * h_im);
            }
        }
#endif
        fftwf_execute_dft_c2r(m->inv, spec, frame);
        const int start = t * SERCE_HOP - N_FFT / 2;
        const int n0 = start < 0 ? -start : 0;
        const int n1 = start + N_FFT > n_out ? n_out - start : N_FFT;
        int n = n0;
#if defined(SERCE_SCALAR_KERNEL) && defined(__arm__) && defined(__ARM_FP) && !defined(__ARM_NEON) && !defined(__thumb__)
        if (serce_vfp_vec && n1 - n0 >= 8) {
            serce_fma_vfpvec(wav + start + n0, frame + n0, m->win_synthesis + n0, n1 - n0);
            n = n0 + ((n1 - n0) & ~7);
        }
#endif
        for (; n < n1; n++) wav[start + n] += frame[n] * m->win_synthesis[n];
    }
    serce_arena_reset(a, mark);
    if (own_raw) fftwf_free(own_raw);
    return 0;
}

int serce_vocode(const serce_model *m, const float *o, int F, uint64_t *rng, float *wav) {
    return serce_vocode_arena(m, o, F, rng, wav, NULL);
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

void serce_scratch_free(void *scratch) { fftwf_free(scratch); }

int serce_synth_reuse(const serce_model *m, const int *tokens, int T, const float *spk, int n_ref, float dur_scale, uint64_t *rng,
                      float **wav_out, int *n_out, serce_debug *dbg, void **scratch, size_t *scratch_cap) {
    *wav_out = NULL;
    *n_out = 0;
    if (T < 1 || T > MAX_FRAMES || !isfinite(dur_scale) || dur_scale <= 0.0f) return -1;
    fast_floats();
    for (int t = 0; t < T; t++)
        if (tokens[t] < 0 || tokens[t] >= m->vocab) return -1;
    int rc = -1, F = 0;
    void *tok_raw = NULL, *frame_raw = NULL, *own_frame_raw = NULL;
    const size_t att_n = 4 * (size_t)T * (ENC / HEADS) + (size_t)T * (size_t)T;
    const size_t tok_cap = (dbg ? 0 : serce_align64(sizeof(float) * (size_t)T * ENC) +
                                      serce_align64(sizeof(int) * (size_t)T)) +
                           serce_align64(sizeof(float) * (size_t)T * 2) + /* pred */
                           serce_align64(sizeof(float) * (size_t)T) +     /* log_dur */
                           serce_align64(sizeof(float) * (size_t)T * 2) + /* z */
                           serce_align64(sizeof(float) * (size_t)T * DEC) + /* tok_in */
                           serce_align64(sizeof(float) * (size_t)T) +     /* pitch */
                           (m->word_gap_frames ? serce_align64(sizeof(int) * (size_t)T) : 0) +
                           serce_align64(sizeof(unsigned char) * (size_t)T) + /* near */
                           serce_align64(sizeof(float) * (size_t)T * 2) + /* center */
                           serce_align64(sizeof(float) * (size_t)T * 3 * DEC) + /* s.h */
                           serce_align64(sizeof(float) * (size_t)T * 3 * DEC) + /* s.qkv */
                           serce_align64(sizeof(float) * (size_t)T * DEC) +     /* s.att */
                           serce_align64(sizeof(float) * (size_t)T * 4 * DEC) + /* s.big */
                           serce_align64(sizeof(float) * (size_t)T * 3 * DEC) + /* s.tmp */
                           serce_align64(sizeof(float) * (size_t)T) +           /* s.scores */
                           serce_align64(sizeof(float) * att_n) +               /* s.att_work */
                           flow_arena_bytes(T);
    tok_raw = fftwf_malloc(tok_cap + 64);
    serce_arena_t tok_a = {
        .base = tok_raw ? (unsigned char *)(((uintptr_t)tok_raw + 63u) & ~(uintptr_t)63u) : NULL,
        .cap = tok_cap,
    };
    float *x = dbg ? malloc(sizeof(float) * (size_t)T * ENC) : serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * ENC);
    int *durs = dbg ? malloc(sizeof(int) * (size_t)T) : serce_arena_alloc(&tok_a, sizeof(int) * (size_t)T);
    float *pred = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * 2);
    int *original_durs = m->word_gap_frames ? serce_arena_alloc(&tok_a, sizeof(int) * (size_t)T) : NULL;
    float *log_dur = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T);
    float *z = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * 2);
    float *tok_in = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * DEC);
    float *pitch = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T);
    float *lat = NULL, *o = NULL, *wav = NULL, *mel = NULL, *src = NULL, *frames = NULL;
    float *center = NULL;
    unsigned char *near = NULL;
    scratch_t s = {
        .h = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * 3 * DEC),
        .qkv = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * 3 * DEC),
        .att = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * DEC),
        .big = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * 4 * DEC),
        .tmp = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * 3 * DEC),
        .scores = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T),
        .att_work = serce_arena_alloc(&tok_a, sizeof(float) * att_n),
    };
    if (!tok_raw || !x || !pred || !durs || !log_dur || !z || !tok_in || !pitch ||
        !s.h || !s.qkv || !s.att || !s.big || !s.tmp || !s.scores || !s.att_work)
        goto done;
    if (m->word_gap_frames && !original_durs) goto done;

    float spk_proj[ENC], spk_bn[SPK_BN_MAX];
    linear(&m->spk_enc_proj, spk, 1, spk_proj);
    linear(&m->spk_bn, spk, 1, spk_bn);
    for (int c = 0; c < m->spk_bn.out; c++) spk_bn[c] = gelu(spk_bn[c]);
    for (int t = 0; t < T; t++)
        for (int c = 0; c < ENC; c++) x[t * ENC + c] = m->embed[(size_t)tokens[t] * ENC + c] + spk_proj[c];
    for (int i = 0; i < 3; i++) enc_block(&m->enc[i], x, T, HEADS, &s);

    var_pred(&m->dur, x, T, log_dur, &s);
    var_pred(&m->f0, x, T, pred, &s);
    if (m->mel.present) { /* mel_flow.py Prosody.draw */
        if (flow_sample(m, x, pred, log_dur, T, rng, z, &s, &tok_a)) goto done;
        if (m->steady_switches && rng && (m->rhythm_temp > 0.0f || m->pitch_temp > 0.0f)) {
            near = serce_arena_alloc(&tok_a, (size_t)T * sizeof *near);
            if (!near) goto done;
            memset(near, 0, (size_t)T * sizeof *near);
            if (mark_switches(tokens, T, near)) {
                center = serce_arena_alloc(&tok_a, sizeof(float) * (size_t)T * 2);
                if (!center || flow_sample(m, x, pred, log_dur, T, NULL, center, &s, &tok_a)) goto done;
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
        const float frames_f = rintf(log_dur[t]);
        if (!isfinite(frames_f)) goto done;
        durs[t] = frames_f < 1.0f ? 1 : frames_f > MAX_FRAMES ? MAX_FRAMES : (int)frames_f;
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
    if (m->flow.channels == 1 && flow_sample(m, x, pred, log_dur, T, rng, z, &s, &tok_a)) goto done;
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
        float *v = s.big + (size_t)t * (ENC + 2);
        memcpy(v, x + (size_t)t * ENC, sizeof(float) * ENC);
        const float n = (float)durs[t];
        v[ENC] = pitch[t];
        const float voiced_len = original_durs ? (float)original_durs[t] : n;
        v[ENC + 1] = rintf(sigmoid(pred[t * 2 + 1]) * voiced_len) / n;
    }
    linear(&m->enc_to_dec, s.big, T, tok_in);

    /* Compute peak frame-phase arena size and allocate ONE arena reused across Decoder -> MelFlow -> Vocoder. */
    const size_t sz_lat = dbg ? 0 : serce_align64(sizeof(float) * (size_t)F * DEC);
    const size_t sz_frames = m->mel.present ? serce_align64(sizeof(float) * (size_t)F * DEC) : 0;
    const size_t sz_mel = (m->mel.present && !dbg) ? serce_align64(sizeof(float) * (size_t)F * MEL) : 0;
    const size_t sz_o = (!m->wavehax.present && !dbg) ? serce_align64(sizeof(float) * (size_t)F * VOC_OUT) : 0;
    const size_t sz_dec = serce_align64(sizeof(float) * (size_t)F * GEN) +
                          serce_align64(sizeof(float) * (size_t)F * 3 * DEC) +
                          serce_align64(sizeof(float) * (size_t)F * DEC) +
                          serce_align64(sizeof(float) * (size_t)F * GEN) +
                          serce_align64(sizeof(float) * (size_t)F);
    size_t frame_cap = 0;
    if (m->wavehax.present) {
        const size_t p23 = sz_lat + sz_frames +
                           (sz_dec > mel_flow_arena_bytes(F, n_ref) ? sz_dec : mel_flow_arena_bytes(F, n_ref));
        const size_t p4 = wavehax_arena_bytes(&m->wavehax, F);
        frame_cap = sz_mel + (p23 > p4 ? p23 : p4);
    } else if (m->mel.present) {
        const size_t sz_src = serce_align64(sizeof(float) * ((size_t)F * SERCE_HOP + N_FFT));
        const size_t mf_b = mel_flow_arena_bytes(F, n_ref);
        const size_t ref_b = refiner_arena_bytes(F);
        frame_cap = sz_mel + sz_lat + sz_frames + sz_o + sz_dec + sz_src + (mf_b > ref_b ? mf_b : ref_b);
    } else {
        const size_t voc_b = serce_vocode_arena_bytes(F);
        frame_cap = sz_lat + sz_o + (sz_dec > voc_b ? sz_dec : voc_b);
    }
    const size_t need_frame = frame_cap + 64;
    if (scratch && scratch_cap) {
        if (*scratch_cap < need_frame) {
            void *grown = fftwf_malloc(need_frame);
            if (!grown) goto done;
            fftwf_free(*scratch);
            *scratch = grown;
            *scratch_cap = need_frame;
        }
        frame_raw = *scratch;
    } else {
        own_frame_raw = fftwf_malloc(need_frame);
        frame_raw = own_frame_raw;
    }
    serce_arena_t frame_a = {
        .base = frame_raw ? (unsigned char *)(((uintptr_t)frame_raw + 63u) & ~(uintptr_t)63u) : NULL,
        .cap = frame_cap,
    };
    if (!frame_raw) goto done;

    if (m->mel.present)
        mel = dbg ? malloc(sizeof(float) * (size_t)F * MEL) : serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * MEL);
    const size_t mark_after_mel = serce_arena_mark(&frame_a);
    lat = dbg ? malloc(sizeof(float) * (size_t)F * DEC) : serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * DEC);
    if (!m->wavehax.present)
        o = dbg ? malloc(sizeof(float) * (size_t)F * VOC_OUT) : serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * VOC_OUT);
    if (m->mel.present) frames = serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * DEC);
    if (!lat || (m->mel.present && (!mel || !frames)) || (!m->wavehax.present && !o)) goto done;
    for (int t = 0, f = 0; t < T; t++)
        for (int r = 0; r < durs[t]; r++, f++) memcpy(lat + (size_t)f * DEC, tok_in + (size_t)t * DEC, sizeof(float) * DEC);
    if (!dbg) {
        fftwf_free(tok_raw), tok_raw = NULL;
        x = NULL, durs = NULL;
    }
    if (frames) memcpy(frames, lat, sizeof(float) * (size_t)F * DEC); /* the decoder's input, which it overwrites */

    const size_t mark_after_io = serce_arena_mark(&frame_a);
    s.h = serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * GEN);
    s.qkv = serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * 3 * DEC);
    s.att = serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * DEC);
    s.big = NULL;
    s.tmp = serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F * GEN);
    s.scores = serce_arena_alloc(&frame_a, sizeof(float) * (size_t)F);
    s.att_work = NULL;
    if (!s.h || !s.qkv || !s.att || !s.tmp || !s.scores) goto done;
    for (int l = 0; l < LOOPS; l++) dec_loop(m, l, spk_bn, lat, F, &s);

    const int n = (F - 1) * SERCE_HOP;
    if (!(wav = malloc(sizeof(float) * (n > 0 ? n : 1)))) goto done;
    if (m->mel.present) {
        if (m->wavehax.present) {
            serce_arena_reset(&frame_a, mark_after_io);
            if (mel_flow_sample_arena(&m->mel, lat, frames, spk_bn, spk + SERCE_SPK_DIM, n_ref, F, rng, mel, &frame_a)) goto done;
            serce_arena_reset(&frame_a, mark_after_mel);
            if (wavehax_run_arena(&m->wavehax, mel, F, rng, wav, &frame_a)) goto done;
        } else {
            src = serce_arena_alloc(&frame_a, sizeof(float) * ((size_t)F * SERCE_HOP + N_FFT));
            if (!src) goto done;
            if (mel_flow_sample_arena(&m->mel, lat, frames, spk_bn, spk + SERCE_SPK_DIM, n_ref, F, rng, mel, &frame_a)) goto done;
            linear(&m->mel_to_latent[0], mel, F, s.att);
            gelu_all(s.att, (size_t)F * DEC);
            linear(&m->mel_to_latent[1], s.att, F, frames); /* what a recording's mels would give the vocoder */
            vocoder_head(m, frames, spk_bn, F, o, &s);
            for (int t = 0; t < F; t++) s.scores[t] = frame_f0(o + (size_t)t * VOC_OUT);
            harmonic_source(s.scores, F, src);
            if (refiner_run_arena(&m->refiner, s.tmp, o, src, N_FFT, F, rng, wav, &frame_a)) goto done;
        }
    } else {
        vocoder_head(m, lat, spk_bn, F, o, &s);
        serce_arena_reset(&frame_a, mark_after_io);
        if (serce_vocode_arena(m, o, F, rng, wav, &frame_a)) goto done;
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
    if (dbg) free(x), free(durs), free(lat), free(o), free(mel);
    free(wav);
    fftwf_free(tok_raw);
    fftwf_free(own_frame_raw);
    return rc;
}

int serce_synth(const serce_model *m, const int *tokens, int T, const float *spk, int n_ref, float dur_scale, uint64_t *rng,
                float **wav_out, int *n_out, serce_debug *dbg) {
    return serce_synth_reuse(m, tokens, T, spk, n_ref, dur_scale, rng, wav_out, n_out, dbg, NULL, NULL);
}

/* ---------------------------------------------------------------- learned text-norm tagger */

struct serce_tn {
    unsigned char *data;
    void **owned;
    uint32_t n_owned;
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
    serce_tn *tn = calloc(1, sizeof *tn);
    if (!tn) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    loader_t L = {.err = err, .errlen = errlen};
    serce_loader_open(&L, path, &tn->data);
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
    loader_close(&L);
    tn->owned = L.owned;
    tn->n_owned = L.n_owned;
    if (L.failed) {
        serce_tn_free(tn);
        return NULL;
    }
    return tn;
}

void serce_tn_free(serce_tn *tn) {
    if (!tn) return;
    serce_free_owned(tn->owned, tn->n_owned);
    free(tn->data);
    free(tn);
}

int serce_tn_score(const serce_tn *tn, const int *char_ids, int T, const int *starts, const int *ends, int n_spans,
                   float *logits_out) {
    if (!tn || !char_ids || T <= 0 || T > MAX_FRAMES || n_spans < 0 || (n_spans > 0 && (!starts || !ends || !logits_out)))
        return -1;
    if (n_spans == 0) return 0;
    fast_floats();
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
