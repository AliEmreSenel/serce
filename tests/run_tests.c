/* Checks the Serce C engine: text front end, audio post-processing, malformed-file guards, and (when weights are
 * supplied) bilingual parity against tests/parity_bi and a TTS -> resample -> ASR round-trip test.
 *
 *     ctest --output-on-failure   # from build/; or: build/run_tests [--bilingual WEIGHTS [ASR_WEIGHTS]]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <cjson/cJSON.h>
#include "asr.h"
#include "engine.h"
#include "nn.h"

static int failures, checks;

#define CHECK(cond, ...)                           \
    do {                                           \
        checks++;                                  \
        if (!(cond)) {                             \
            failures++;                            \
            fprintf(stderr, "FAIL: " __VA_ARGS__); \
            fputc('\n', stderr);                   \
        }                                          \
    } while (0)

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    char *buf = malloc((size_t)n + 1);
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) free(buf), buf = NULL;
    fclose(f);
    if (buf) buf[n] = 0;
    if (len) *len = (size_t)n;
    return buf;
}

static int ids_equal(const int *ids, size_t n, const cJSON *arr) {
    if ((size_t)cJSON_GetArraySize(arr) != n) return 0;
    size_t i = 0;
    for (const cJSON *v = arr->child; v; v = v->next, i++)
        if (v->valueint != ids[i]) return 0;
    return 1;
}

static void test_lexicon(void) {
    char dir[] = "/tmp/serce_lex_XXXXXX", path[128], err[256];
    if (!mkdtemp(dir)) {
        CHECK(0, "cannot create a temporary directory for lexicon test");
        return;
    }
    snprintf(path, sizeof path, "%s/lexicon.tsv", dir);
    FILE *f = fopen(path, "wb");
    if (!f) {
        CHECK(0, "cannot create a test lexicon");
        rmdir(dir);
        return;
    }
    fputs("hello\t!V\none\t#\n", f);
    fclose(f);
    serce_lexicon *lex = serce_lexicon_load(path, NULL, err, sizeof err);
    CHECK(lex, "load lexicon: %s", err);
    serce_lexicon_free(lex);
    f = fopen(path, "wb");
    if (f) {
        fputs("bad\t~\n", f);
        fclose(f);
        lex = serce_lexicon_load(path, NULL, err, sizeof err);
        CHECK(!lex, "accepted a phone outside the English vocabulary");
        serce_lexicon_free(lex);
    }
    unlink(path);
    rmdir(dir);
}

static void test_text(const cJSON *g) {
    for (const cJSON *it = cJSON_GetObjectItem(g, "ints")->child; it; it = it->next) {
        char *w = serce_number_words(it->string);
        CHECK(w && !strcmp(w, it->valuestring), "number %s -> '%s', want '%s'", it->string, w, it->valuestring);
        free(w);
    }
    int t = 0;
    for (const cJSON *c = cJSON_GetObjectItem(g, "texts")->child; c; c = c->next, t++) {
        const char *in = cJSON_GetObjectItem(c, "input")->valuestring;
        char *norm = serce_normalize(in);
        const char *want = cJSON_GetObjectItem(c, "normalized")->valuestring;
        CHECK(norm && !strcmp(norm, want), "text %d normalized:\n  got  '%s'\n  want '%s'", t, norm, want);
        free(norm);

        uint32_t *cp;
        int *ids;
        size_t n_cp = serce_decode(in, &cp), n_ids = serce_encode(cp, n_cp, &ids);
        CHECK(ids_equal(ids, n_ids, cJSON_GetObjectItem(c, "tokens")), "text %d tokens differ", t);
        free(cp), free(ids);

        for (const cJSON *sp = cJSON_GetObjectItem(c, "split")->child; sp; sp = sp->next) {
            serce_text *chunks;
            size_t n = serce_split(in, (size_t)atoi(sp->string), &chunks), i = 0;
            CHECK(n == (size_t)cJSON_GetArraySize(sp), "text %d split %s: %zu chunks, want %d", t, sp->string, n,
                  cJSON_GetArraySize(sp));
            for (const cJSON *w = sp->child; w && i < n; w = w->next, i++) {
                char *s = serce_utf8(chunks[i].cp, chunks[i].len);
                CHECK(!strcmp(s, w->valuestring), "text %d split %s chunk %zu:\n  got  '%s'\n  want '%s'", t, sp->string, i, s,
                      w->valuestring);
                free(s);
            }
            if (!strcmp(sp->string, "140")) {
                i = 0;
                for (const cJSON *w = cJSON_GetObjectItem(c, "chunk_tokens")->child; w && i < n; w = w->next, i++) {
                    n_ids = serce_encode(chunks[i].cp, chunks[i].len, &ids);
                    CHECK(ids_equal(ids, n_ids, w), "text %d chunk %zu tokens differ", t, i);
                    free(ids);
                }
            }
            serce_chunks_free(chunks, n);
        }
    }
}

static void test_utf8(void) {
    static const struct { const char *s; long want; } cases[] = {
        {"", 0}, {"aş", 2}, {"\xEF\xBF\xBD", 1}, {"a\x80", -1}, {"\xC0\xAF", -1},
        {"\xED\xA0\x80", -1}, {"\xF0\x9F\x99", -1}, {"\xF0\x9F\x99\x82", 1}};
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
        CHECK(serce_utf8_count(cases[i].s, strlen(cases[i].s)) == cases[i].want, "utf8 count case %zu", i);
    CHECK(serce_utf8_count("ab", 3) == -1, "utf8 count rejects NUL");
    serce_text *chunks;
    const size_t n = serce_split("\xEF\xBB\xBF\nMerhaba.", 140, &chunks);
    CHECK(n == 1, "BOM line gave %zu chunks", n);
    serce_chunks_free(chunks, n);
}

static int close_to(double got, double want, double rel) { return fabs(got - want) <= rel * fmax(fabs(want), 1e-6); }

static void test_audio(const cJSON *g) {
    const cJSON *tidy = cJSON_GetObjectItem(g, "tidy"), *out = cJSON_GetObjectItem(tidy, "output");
    const size_t n = (size_t)cJSON_GetObjectItem(tidy, "input_len")->valueint;
    float *x = malloc(sizeof(float) * n);
    for (size_t i = 0; i < n; i++)
        x[i] = (float)(sin(2.0 * M_PI * 200.0 * (double)i / SERCE_SR) * (i >= 2400 && i < 9600 ? 0.02 : 0.0001));
    x[5000] = 0.99f;
    const size_t len = serce_tidy(x, n);
    double sum = 0, abs_sum = 0, max = 0;
    for (size_t i = 0; i < len; i++) sum += x[i], abs_sum += fabs(x[i]), max = fmax(max, fabs(x[i]));
    CHECK(len == (size_t)cJSON_GetObjectItem(out, "len")->valueint, "tidy length %zu", len);
    CHECK(close_to(sum, cJSON_GetObjectItem(out, "sum")->valuedouble, 1e-4), "tidy sum %.9g", sum);
    CHECK(close_to(abs_sum, cJSON_GetObjectItem(out, "abs_sum")->valuedouble, 1e-5), "tidy abs_sum %.9g", abs_sum);
    CHECK(close_to(max, cJSON_GetObjectItem(out, "max")->valuedouble, 1e-5), "tidy max %.9g", max);
    CHECK(fabs(max - 0.95) < 1e-4, "tidy peak limiter did not clamp to 0.95 (got %.9g)", max);
    int i = 0;
    for (const cJSON *v = cJSON_GetObjectItem(out, "head")->child; v; v = v->next, i++)
        CHECK(fabs(x[i] - v->valuedouble) < 1e-9, "tidy head[%d] %.9g", i, x[i]);
    i = 0;
    for (const cJSON *v = cJSON_GetObjectItem(out, "tail")->child; v; v = v->next, i++)
        CHECK(fabs(x[len - 8 + i] - v->valuedouble) < 1e-9, "tidy tail[%d] %.9g", i, x[len - 8 + i]);
    free(x);

    for (const cJSON *p = cJSON_GetObjectItem(g, "pause_sec")->child; p; p = p->next) {
        uint32_t *cp;
        const uint32_t last = serce_decode(p->string[0] ? p->string : "x", &cp) ? cp[0] : 0;
        free(cp);
        for (double speed = 0.5; speed <= 2.0; speed *= 2) {
            const size_t want = (size_t)(p->valuedouble * 1.0 / speed * SERCE_SR);
            CHECK(serce_pause_samples(last, speed) == want, "pause after '%s' at speed %g", p->string, speed);
        }
    }
}

static int write_temp(const char *tmpl, const void *buf, size_t n, char *out_path) {
    strcpy(out_path, tmpl);
    int fd = mkstemp(out_path);
    if (fd < 0) return -1;
    ssize_t w = write(fd, buf, n);
    close(fd);
    return w == (ssize_t)n ? 0 : -1;
}

static void put_u32_le(unsigned char *p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u16_le(unsigned char *p, uint16_t v) { memcpy(p, &v, 2); }

static void test_edge_cases(const char *weights) {
    char non_nul[2] = {'a', 'b'};
    CHECK(serce_utf8_count(non_nul, 2) == 2, "non-NUL utf8 count failed");

    float nans[2400];
    for (int i = 0; i < 2400; i++) nans[i] = NAN;
    CHECK(serce_tidy(nans, 2400) == 2400, "tidy all-NaN");
    float infs[2400];
    for (int i = 0; i < 2400; i++) infs[i] = 0.1f;
    infs[1000] = INFINITY;
    CHECK(serce_tidy(infs, 2400) == 2400, "tidy +Inf");

    float specials[4] = {NAN, INFINITY, -INFINITY, 0.0f};
    int16_t s16[4];
    serce_to_s16(specials, 4, s16);
    CHECK(s16[0] == 0 && s16[1] == 32767 && s16[2] == -32768 && s16[3] == 0,
          "to_s16 specials: %d %d %d %d", s16[0], s16[1], s16[2], s16[3]);

    char path[128];
    unsigned char vbuf[1025] = {0};
    float emb[SERCE_SPK_DIM] = {0};
    int n_ref = -1;
    if (write_temp("/tmp/serce_vtest_XXXXXX", vbuf, sizeof vbuf, path) == 0) {
        CHECK(!serce_voice_load(path, &n_ref), "voice_load accepted 1025-byte file");
        CHECK(!truncate(path, sizeof vbuf - 1) && !serce_voice_load(path, &n_ref), "voice_load accepted zero vector");
        unlink(path);
    } else {
        CHECK(0, "could not create temp voice file");
    }
    float voice[SERCE_SPK_DIM + 2 * SERCE_REF_DIM] = {3.0f, 4.0f};
    voice[SERCE_SPK_DIM] = 7.0f;
    if (write_temp("/tmp/serce_vtest_XXXXXX", voice, sizeof voice, path) == 0) {
        float *v = serce_voice_load(path, &n_ref);
        CHECK(v && n_ref == 2 && fabsf(v[1] - 0.8f) < 1e-6f && v[SERCE_SPK_DIM] == 7.0f,
              "voice_load with 2 reference tokens: %d", n_ref);
        free(v);
        CHECK(!truncate(path, sizeof voice - 4) && !serce_voice_load(path, &n_ref),
              "voice_load accepted half a reference token");
        unlink(path);
    } else {
        CHECK(0, "could not create temp voice file");
    }

    char err[256];
    unsigned char w1[64] = "SERCEW01";
    put_u32_le(w1 + 8, 1);
    put_u16_le(w1 + 12, 5);
    memcpy(w1 + 14, "embed", 5);
    w1[19] = 2;
    put_u32_le(w1 + 20, 65536);
    put_u32_le(w1 + 24, 65536);
    if (write_temp("/tmp/serce_wovf_XXXXXX", w1, 28, path) == 0) {
        CHECK(serce_load(path, err, sizeof err) == NULL, "load accepted dims overflow file");
        unlink(path);
    }
    put_u32_le(w1 + 20, 0);
    put_u32_le(w1 + 24, 96);
    if (write_temp("/tmp/serce_wzero_XXXXXX", w1, 28, path) == 0) {
        CHECK(serce_load(path, err, sizeof err) == NULL, "load accepted zero-dim file");
        unlink(path);
    }
    if (write_temp("/tmp/serce_wtrunc_XXXXXX", w1, 18, path) == 0) {
        CHECK(serce_load(path, err, sizeof err) == NULL, "load accepted truncated file");
        unlink(path);
    }
    unsigned char bad_magic[16] = "BADMAGIC";
    if (write_temp("/tmp/serce_wbad_XXXXXX", bad_magic, sizeof bad_magic, path) == 0) {
        CHECK(serce_load(path, err, sizeof err) == NULL, "load accepted bad magic file");
        unlink(path);
    }
    unsigned char w2[64] = "SERCEW02";
    put_u32_le(w2 + 8, 1);
    put_u16_le(w2 + 12, 5);
    memcpy(w2 + 14, "embed", 5);
    w2[19] = 2;
    w2[20] = 9; /* invalid dtype */
    put_u32_le(w2 + 21, 2);
    put_u32_le(w2 + 25, 2);
    if (write_temp("/tmp/serce_w2dt_XXXXXX", w2, 48, path) == 0) {
        CHECK(serce_load(path, err, sizeof err) == NULL, "load accepted SERCEW02 bad dtype");
        unlink(path);
    }
    w2[20] = SERCE_DT_S8_COL;
    put_u32_le(w2 + 21, 65536);
    put_u32_le(w2 + 25, 65536);
    if (write_temp("/tmp/serce_w2ovf_XXXXXX", w2, 48, path) == 0) {
        CHECK(serce_load(path, err, sizeof err) == NULL, "load accepted SERCEW02 dims overflow");
        unlink(path);
    }
    put_u32_le(w2 + 21, 8);
    put_u32_le(w2 + 25, 8);
    if (write_temp("/tmp/serce_w2trunc_XXXXXX", w2, 48, path) == 0) {
        CHECK(serce_load(path, err, sizeof err) == NULL, "load accepted SERCEW02 truncated payload");
        unlink(path);
    }

    if (weights && *weights && access(weights, R_OK) == 0) {
        serce_model *m = serce_load(weights, err, sizeof err);
        CHECK(m != NULL, "load for bounds checks: %s", err);
        if (m) {
            float dummy_o[146] = {0}, dummy_w[1] = {0}, *wav = NULL;
            int toks[1] = {1}, n_out = 0;
            CHECK(serce_vocode(m, dummy_o, 0, NULL, dummy_w) == -1, "vocode accepted F=0");
            CHECK(serce_vocode(m, dummy_o, -1, NULL, dummy_w) == -1, "vocode accepted F=-1");
            CHECK(serce_synth(m, toks, 0, emb, 0, 1.0f, NULL, &wav, &n_out, NULL) == -1, "synth accepted T=0");
            CHECK(serce_synth(m, toks, 100000, emb, 0, 1.0f, NULL, &wav, &n_out, NULL) == -1, "synth accepted T=100000");
            CHECK(serce_synth(m, toks, 1, emb, 0, NAN, NULL, &wav, &n_out, NULL) == -1, "synth accepted dur_scale=NaN");
            CHECK(serce_synth(m, toks, 1, emb, 0, -1.0f, NULL, &wav, &n_out, NULL) == -1, "synth accepted dur_scale=-1");
            serce_free(m);
        }
    }
}

static void test_bilingual_text(const serce_model *m, const char *path) {
    char *js = slurp(path, NULL);
    CHECK(js, "cannot read %s", path);
    cJSON *texts = js ? cJSON_Parse(js) : NULL;
    for (const cJSON *c = texts ? texts->child : NULL; c; c = c->next) {
        const char *text = cJSON_GetObjectItem(c, "text")->valuestring;
        const cJSON *want = cJSON_GetObjectItem(c, "tokens");
        serce_text *chunks;
        const size_t n = serce_split_with_lexicon(text, SERCE_MAX_CHARS, &chunks, serce_model_lexicon(m));
        int same = n == (size_t)cJSON_GetArraySize(want);
        const cJSON *w = want->child;
        for (size_t i = 0; same && i < n; i++, w = w->next) {
            int *ids;
            const size_t n_ids = serce_encode(chunks[i].cp, chunks[i].len, &ids);
            same = ids_equal(ids, n_ids, w);
            free(ids);
        }
        CHECK(same, "read differently: %s", text);
        serce_chunks_free(chunks, n);
    }
    cJSON_Delete(texts), free(js);
}

static float *read_f32(const char *dir, int c, const char *name, size_t *n) {
    char path[512];
    size_t len;
    snprintf(path, sizeof path, "%s/case%d.%s.f32", dir, c, name);
    float *v = (float *)slurp(path, &len);
    *n = v ? len / sizeof(float) : 0;
    return v;
}

static double rel_err(const float *got, const float *want, size_t n) {
    double err = 0, ref = 1e-12;
    for (size_t i = 0; i < n; i++) err = fmax(err, fabs((double)got[i] - want[i])), ref = fmax(ref, fabs(want[i]));
    return err / ref;
}

static void test_parity(const char *weights, const char *dir) {
    char err[256];
    serce_model *m = serce_load(weights, err, sizeof err);
    CHECK(m, "load %s: %s", weights, err);
    if (!m) return;
    CHECK(serce_bilingual(m), "expected bilingual weights at %s", weights);
    snprintf(err, sizeof err, "%s/texts.json", dir);
    test_bilingual_text(m, err);
    for (int c = 0;; c++) {
        char path[512];
        snprintf(path, sizeof path, "%s/case%d.json", dir, c);
        char *js = slurp(path, NULL);
        if (!js) {
            CHECK(c > 0, "no parity cases in %s", dir);
            break;
        }
        cJSON *meta = cJSON_Parse(js);
        const cJSON *tok = cJSON_GetObjectItem(meta, "tokens"), *durs = cJSON_GetObjectItem(meta, "durs");
        const int T = cJSON_GetArraySize(tok);
        int *ids = malloc(sizeof(int) * T), i = 0;
        for (const cJSON *v = tok->child; v; v = v->next) ids[i++] = v->valueint;
        serce_text *chunks;
        int *own = NULL;
        const size_t n = serce_split_with_lexicon(cJSON_GetObjectItem(meta, "text")->valuestring, SERCE_MAX_CHARS, &chunks,
                                                  serce_model_lexicon(m));
        const size_t n_own = n == 1 ? serce_encode(chunks[0].cp, chunks[0].len, &own) : 0;
        CHECK(ids_equal(own, n_own, tok), "case %d: tokens differ", c);
        free(own), serce_chunks_free(chunks, n);

        size_t n_spk, n_enc, n_lat, n_o, n_wav, n_mel = 0;
        float *spk = read_f32(dir, c, "spk", &n_spk), *enc = read_f32(dir, c, "enc", &n_enc);
        float *lat = read_f32(dir, c, "latents", &n_lat), *o = read_f32(dir, c, "voc_o", &n_o);
        float *ref = read_f32(dir, c, "wav", &n_wav), *mel = read_f32(dir, c, "mel", &n_mel);
        float *wav;
        int n_out;
        serce_debug dbg = {0};
        const int nref = (int)(n_spk - SERCE_SPK_DIM) / SERCE_REF_DIM;
        const int rc = serce_synth(m, ids, T, spk, nref, (float)cJSON_GetObjectItem(meta, "dur_scale")->valuedouble, NULL, &wav,
                                   &n_out, &dbg);
        CHECK(rc == 0, "case %d: synth failed", c);
        const cJSON *pf = cJSON_GetObjectItem(meta, "pitch_flow");
        CHECK(serce_set_pitch_temp(m, 1.0f) == cJSON_IsTrue(pf), "case %d: pitch flow mismatch", c);
        if (rc == 0) {
            CHECK(ids_equal(dbg.durs, (size_t)T, durs), "case %d: durations differ", c);
            const double e_enc = rel_err(dbg.enc, enc, n_enc);
            CHECK(e_enc < 1e-4, "case %d: encoder rel err %.3g", c, e_enc);
            if (dbg.frames * 120 == (int)n_lat && (size_t)n_out == n_wav) {
                const double e_lat = rel_err(dbg.latents, lat, n_lat),
                             e_o = (o && dbg.voc_o) ? rel_err(dbg.voc_o, o, n_o) : ((o == NULL && dbg.voc_o == NULL) ? 0.0 : 1.0),
                             e_mel = dbg.mel ? rel_err(dbg.mel, mel, n_mel) : 1.0,
                             e_wav = rel_err(wav, ref, n_wav);
                CHECK(e_lat < 1e-4, "case %d: latents rel err %.3g", c, e_lat);
                if (o || dbg.voc_o) CHECK(e_o < 1e-3, "case %d: vocoder head rel err %.3g", c, e_o);
                CHECK(e_mel < 1e-3, "case %d: mel rel err %.3g", c, e_mel);
                CHECK(e_wav < 3e-2, "case %d: waveform rel err %.3g", c, e_wav);
                printf("case %d: %d frames, rel err enc %.2g latents %.2g mel %.2g head %.2g wav %.2g\n", c, dbg.frames, e_enc,
                       e_lat, e_mel, e_o, e_wav);
                if (c < 2) {
                    uint64_t seed = 25, other_seed = seed;
                    float *lively = NULL, *steady = NULL;
                    int lively_n = 0, steady_n = 0;
                    const int a = serce_synth(m, ids, T, spk, nref, 1.0f, &seed, &lively, &lively_n, NULL);
                    serce_set_steady_switches(m, 1);
                    const int b = serce_synth(m, ids, T, spk, nref, 1.0f, &other_seed, &steady, &steady_n, NULL);
                    serce_set_steady_switches(m, 0);
                    const int ok = a == 0 && b == 0 && lively_n > 0 && steady_n > 0;
                    CHECK(ok, "case %d: steady-switch synthesis failed", c);
                    if (ok) {
                        const int same = lively_n == steady_n && !memcmp(lively, steady, (size_t)lively_n * sizeof *lively);
                        CHECK(same == (c == 0), "case %d: steady-switch output changed unexpectedly", c);
                    }
                    free(lively), free(steady);
                }
                if (c == 0) {
                    serce_debug spaced = {0};
                    float *spaced_wav = NULL;
                    int spaced_n = 0;
                    CHECK(serce_set_word_gap(m, 100), "bilingual model rejected word spacing");
                    const int wrc = serce_synth(m, ids, T, spk, nref, 1.0f, NULL, &spaced_wav, &spaced_n, &spaced);
                    serce_set_word_gap(m, 0);
                    CHECK(wrc == 0, "word-gap synthesis failed");
                    if (wrc == 0)
                        for (int t = 0; t < T; t++) {
                            const int boundary = t > 0 && t + 1 < T && serce_word_boundary(ids[t - 1], ids[t], ids[t + 1]);
                            const int want = boundary && dbg.durs[t] < 8 ? 8 : dbg.durs[t];
                            CHECK(spaced.durs[t] == want, "unexpected word-gap duration for token %d", t);
                        }
                    free(spaced_wav), free(spaced.enc), free(spaced.durs), free(spaced.latents), free(spaced.voc_o), free(spaced.mel);
                }
            } else {
                CHECK(0, "case %d: %d frames / %d samples, want %zu / %zu", c, dbg.frames, n_out, n_lat / 120, n_wav);
            }
        }
        free(wav), free(dbg.enc), free(dbg.durs), free(dbg.latents), free(dbg.voc_o), free(dbg.mel);
        free(ids), free(spk), free(enc), free(lat), free(o), free(ref), free(mel), free(js);
        cJSON_Delete(meta);
    }
    serce_free(m);
}

static void test_roundtrip(const char *tts_weights, const char *asr_weights) {
    char err[256];
    serce_engine *e = serce_engine_open(tts_weights, NULL, err, sizeof err);
    CHECK(e != NULL, "roundtrip engine open: %s", err);
    serce_asr *a = serce_asr_load(asr_weights, err, sizeof err);
    CHECK(a != NULL, "roundtrip asr load: %s", err);
    if (!e || !a) {
        serce_engine_close(e), serce_asr_free(a);
        return;
    }
    CHECK(serce_asr_bilingual(a) == 1, "expected bilingual ASR weights");
    /* Edge cases */
    char *t0 = serce_asr_recognize(a, NULL, 0, NULL);
    float one = 0.5f;
    char *t1 = serce_asr_recognize(a, &one, 1, NULL);
    CHECK(t0 && t1, "empty or one-sample audio failed");
    free(t0), free(t1);
    float *silence = calloc(50 * SERCE_ASR_SR, sizeof(float));
    char *sil_txt = silence ? serce_asr_recognize(a, silence, 20 * SERCE_ASR_SR, NULL) : NULL;
    CHECK(sil_txt && !*sil_txt, "expected empty transcript on digital silence");
    free(sil_txt), free(silence);

    static const struct { const char *text; const char *expect; } cases[] = {
        {"Merhaba dünya, bugün hava çok güzel.", "merhaba"},
        {"Good morning, the slides look great.", "morning"},
    };
    for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
        uint64_t rng = 42 + c;
        serce_speech sp;
        size_t n_chunks = serce_speech_start(&sp, e->model, e->voices[0].emb, e->voices[0].n_ref,
                                             cases[c].text, 1.0, SERCE_MAX_CHARS, &rng);
        CHECK(n_chunks > 0, "roundtrip %zu: no chunks", c);
        float *pcm24 = NULL;
        size_t n24 = 0;
        float *chunk = NULL;
        size_t nc = 0;
        while (serce_speech_next(&sp, &chunk, &nc) > 0) {
            float *grown = realloc(pcm24, sizeof(float) * (n24 + nc));
            if (grown) pcm24 = grown, memcpy(pcm24 + n24, chunk, sizeof(float) * nc), n24 += nc;
            free(chunk);
        }
        serce_speech_end(&sp);
        float *pcm16 = NULL;
        size_t n16 = 0;
        int rc = pcm24 ? serce_resample(pcm24, n24, SERCE_SR, SERCE_ASR_SR, &pcm16, &n16) : -1;
        char *txt = (rc == 0 && pcm16) ? serce_asr_recognize(a, pcm16, n16, NULL) : NULL;
        CHECK(txt && *txt && strstr(txt, cases[c].expect), "roundtrip %zu: '%s' missing '%s'", c, txt ? txt : "(null)", cases[c].expect);
        printf("roundtrip %zu: '%s' -> '%s'\n", c, cases[c].text, txt ? txt : "(null)");
        free(txt), free(pcm16), free(pcm24);
    }
    serce_asr_free(a);
    serce_engine_close(e);
}

static void test_quant(void) {
    CHECK(fabsf(serce_fp16_to_f32(0x0000u) - 0.0f) < 1e-10f, "fp16 +0");
    CHECK(fabsf(serce_fp16_to_f32(0x3c00u) - 1.0f) < 1e-10f, "fp16 1.0");
    CHECK(fabsf(serce_fp16_to_f32(0xc100u) - (-2.5f)) < 1e-10f, "fp16 -2.5");
    CHECK(fabsf(serce_fp16_to_f32(0x0001u) - 5.960464e-8f) < 1e-10f, "fp16 min subnormal");

    static const int8_t vals[11] = {-31, -16, -1, 0, 1, 7, 15, 31, -30, 12, 30};
    unsigned char packed[9] = {0};
    for (int i = 0; i < 11; i++) {
        const unsigned u = (unsigned)((int)vals[i] + 31);
        const int bit_pos = i * 6;
        const int bi = bit_pos >> 3, sh = bit_pos & 7;
        packed[bi] |= (unsigned char)((u << sh) & 0xffu);
        if (sh > 2) packed[bi + 1] |= (unsigned char)((u >> (8 - sh)) & 0xffu);
    }
    int8_t got[11] = {0};
    serce_unpack_u6_to_s8(packed, 11, got);
    for (int i = 0; i < 11; i++) CHECK(got[i] == vals[i], "unpack u6[%d]: got %d want %d", i, got[i], vals[i]);

    static const int shapes[5][4] = {
        {1, 124, 372, SERCE_DT_S8_COL},
        {7, 124, 372, SERCE_DT_S8_COL},
        {9, 96, 192, SERCE_DT_S6_COL},
        {27, 210, 35, SERCE_DT_S6_COL},
        {6, 65, 35, SERCE_DT_S8_COL},
    };
    uint32_t st = 12345u;
    for (int s = 0; s < 5; s++) {
        const int T = shapes[s][0], in = shapes[s][1], out = shapes[s][2], qt = shapes[s][3];
        const int qmax = qt == SERCE_DT_S6_COL ? 31 : 127;
        int8_t *wq = malloc((size_t)in * (size_t)out);
        float *sw = malloc(sizeof(float) * (size_t)out), *b = malloc(sizeof(float) * (size_t)out);
        float *x = malloc(sizeof(float) * (size_t)T * (size_t)in);
        float *y = malloc(sizeof(float) * (size_t)T * (size_t)out), *yr = malloc(sizeof(float) * (size_t)T * (size_t)out);
        uint8_t *xq = malloc((size_t)in);
        CHECK(wq && sw && b && x && y && yr && xq, "test_quant alloc shape %d", s);
        if (!wq || !sw || !b || !x || !y || !yr || !xq) {
            free(wq), free(sw), free(b), free(x), free(y), free(yr), free(xq);
            continue;
        }
        for (int i = 0; i < in * out; i++) {
            st = st * 1664525u + 1013904223u;
            wq[i] = (int8_t)((int)(st % (unsigned)(2 * qmax + 1)) - qmax);
        }
        for (int o = 0; o < out; o++) {
            st = st * 1664525u + 1013904223u;
            sw[o] = 0.001f + (float)(st & 255u) * 0.0001f;
            b[o] = ((float)((int)((st >> 8) & 255u) - 128)) * 0.01f;
        }
        for (int i = 0; i < T * in; i++) {
            st = st * 1664525u + 1013904223u;
            x[i] = ((float)((int)((st >> 8) & 1023u) - 512)) * 0.005f;
        }
        char err[64] = {0};
        loader_t L = {0};
        L.err = err;
        L.errlen = sizeof err;
        linear_t l = {0};
        CHECK(serce_pack_q_matrix(&L, wq, sw, in, out, (uint8_t)qt, &l) == 0, "pack q shape %d", s);
        l.b = b;
        for (int mode = 0; mode < 2; mode++) {
            for (int i = 0; i < T * out; i++) y[i] = yr[i] = (float)(i % 17) * 0.1f;
            const float *bias = mode == 0 ? b : NULL;
            serce_linear_q_dispatch(&l, x, T, y, bias, mode);
            for (int t = 0; t < T; t++) {
                const float *xr = x + (size_t)t * (size_t)in;
#if defined(__AVX2__) || defined(__SSSE3__)
                float mn = xr[0], mx = xr[0];
                for (int i = 1; i < in; i++) {
                    if (xr[i] < mn) mn = xr[i];
                    if (xr[i] > mx) mx = xr[i];
                }
                const float range = mx - mn;
                const float sx = range > 1e-12f ? range / 127.0f : 0.0f;
                const float inv = range > 1e-12f ? 127.0f / range : 0.0f;
                for (int i = 0; i < in; i++) {
                    const int q = (int)lrintf((xr[i] - mn) * inv);
                    xq[i] = (uint8_t)(q < 0 ? 0 : (q > 127 ? 127 : q));
                }
                for (int o = 0; o < out; o++) {
                    int32_t acc = 0, cs = 0;
                    for (int i = 0; i < in; i++) {
                        acc += (int32_t)xq[i] * (int32_t)wq[(size_t)i * (size_t)out + (size_t)o];
                        cs += wq[(size_t)i * (size_t)out + (size_t)o];
                    }
                    const float base = bias ? bias[o] : yr[(size_t)t * (size_t)out + (size_t)o];
                    yr[(size_t)t * (size_t)out + (size_t)o] = base + mn * (sw[o] * (float)cs) + (sx * sw[o]) * (float)acc;
                }
#else
                float amax = 1e-12f;
                for (int i = 0; i < in; i++) {
                    const float v = fabsf(xr[i]);
                    if (v > amax) amax = v;
                }
                const float sx = amax / 127.0f, inv = 127.0f / amax;
                for (int i = 0; i < in; i++) {
                    const float v = xr[i] * inv;
#if defined(__aarch64__) || defined(SERCE_ARMV7_NEON) || SERCE_ARMV6_SMLAD
                    int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
#else
                    int q = (int)lrintf(v);
#endif
                    xq[i] = (uint8_t)(int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
                }
                for (int o = 0; o < out; o++) {
                    int32_t acc = 0;
                    for (int i = 0; i < in; i++)
                        acc += (int32_t)(int8_t)xq[i] * (int32_t)wq[(size_t)i * (size_t)out + (size_t)o];
                    const float base = bias ? bias[o] : yr[(size_t)t * (size_t)out + (size_t)o];
                    yr[(size_t)t * (size_t)out + (size_t)o] = base + (sx * sw[o]) * (float)acc;
                }
#endif
            }
            float maxe = 0.0f;
            for (int i = 0; i < T * out; i++) {
                const float e = fabsf(y[i] - yr[i]);
                if (e > maxe) maxe = e;
            }
            CHECK(maxe < 1e-3f, "qgemm shape %d (%dx%dx%d qt=%d mode=%d): maxe=%g", s, T, in, out, qt, mode, maxe);
        }
        serce_free_owned(L.owned, L.n_owned);
        free(wq), free(sw), free(b), free(x), free(y), free(yr), free(xq);
    }
}

int main(int argc, char **argv) {
    if (argc > 2 && !strcmp(argv[1], "--bilingual")) {
        test_parity(argv[2], "tests/parity_bi");
        test_edge_cases(argv[2]);
        if (argc > 3 && argv[3][0] && access(argv[3], R_OK) == 0) test_roundtrip(argv[2], argv[3]);
        printf("%d/%d checks passed\n", checks - failures, checks);
        return failures != 0;
    }
    char *js = slurp("tests/golden.json", NULL);
    if (!js) return fprintf(stderr, "run from repo root: tests/golden.json not found\n"), 2;
    cJSON *g = cJSON_Parse(js);
    test_text(g);
    test_lexicon();
    test_utf8();
    test_audio(g);
    cJSON_Delete(g), free(js);
    test_edge_cases(NULL);
    test_quant();
    printf("%d/%d checks passed\n", checks - failures, checks);
    return failures != 0;
}
