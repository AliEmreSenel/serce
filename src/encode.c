#include "encode.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/types.h>
#include <time.h>

#include "engine.h"

#ifdef HAVE_LAME
#include <lame/lame.h>
#endif
#ifdef HAVE_OPUS
#include <ogg/ogg.h>
#include <opus.h>
#endif
#ifdef HAVE_FLAC
#include <FLAC/stream_encoder.h>
#endif

enum { F_PCM, F_WAV, F_MP3, F_OPUS, F_AAC, F_FLAC, N_FORMATS };
static const char *NAMES[N_FORMATS] = {"pcm", "wav", "mp3", "opus", "aac", "flac"};
static const char *MIMES[N_FORMATS] = {"audio/pcm", "audio/wav", "audio/mpeg", "audio/opus", "audio/aac", "audio/flac"};
static const int BUILT[N_FORMATS] = {1, 1,
#ifdef HAVE_LAME
                                     1,
#else
                                     0,
#endif
#ifdef HAVE_OPUS
                                     1,
#else
                                     0,
#endif
                                     0, /* aac: Debian's encoders (fdk-aac, FAAC) are non-free */
#ifdef HAVE_FLAC
                                     1,
#else
                                     0,
#endif
};

#define OPUS_FRAME 480 /* 20 ms at 24 kHz */

struct serce_encoder {
    int fmt;
    serce_sink sink;
    int failed;
    uint64_t samples;
    int16_t *s16; /* conversion buffer */
    size_t s16_cap;
#ifdef HAVE_LAME
    lame_global_flags *lame;
#endif
#ifdef HAVE_OPUS
    OpusEncoder *opus;
    ogg_stream_state ogg;
    int ogg_init;
    int16_t frame[OPUS_FRAME];
    int frame_fill, preskip;
    int64_t granule, packetno;
#endif
#ifdef HAVE_FLAC
    FLAC__StreamEncoder *flac;
#endif
    unsigned char *out; /* encoded-bytes buffer */
    size_t out_cap;
};

static int find(const char *fmt) {
    for (int i = 0; i < N_FORMATS; i++)
        if (fmt && !strcmp(fmt, NAMES[i])) return i;
    return -1;
}

int serce_format_available(const char *fmt) {
    const int f = find(fmt);
    return f < 0 ? -1 : BUILT[f];
}

const char *serce_format_mime(const char *fmt) {
    const int f = find(fmt);
    return f < 0 ? NULL : MIMES[f];
}

static int emit(serce_encoder *e, const void *data, size_t n) {
    if (!e->failed && n && e->sink.write(e->sink.ctx, data, n)) e->failed = 1;
    return e->failed ? -1 : 0;
}

#ifdef HAVE_LAME
static int grow_out(serce_encoder *e, size_t need) {
    if (need <= e->out_cap) return 0;
    unsigned char *p = realloc(e->out, need);
    if (!p) return -1;
    e->out = p, e->out_cap = need;
    return 0;
}
#endif

static void put_le(unsigned char *p, uint32_t v, int bytes) {
    for (int i = 0; i < bytes; i++) p[i] = (unsigned char)(v >> (8 * i));
}

static void wav_header(unsigned char h[44], uint32_t data_bytes) {
    memcpy(h, "RIFF", 4);
    put_le(h + 4, data_bytes == 0xFFFFFFFFu ? data_bytes : data_bytes + 36, 4);
    memcpy(h + 8, "WAVEfmt ", 8);
    put_le(h + 16, 16, 4);
    put_le(h + 20, 1, 2); /* PCM */
    put_le(h + 22, 1, 2); /* mono */
    put_le(h + 24, SERCE_SR, 4);
    put_le(h + 28, SERCE_SR * 2, 4);
    put_le(h + 32, 2, 2);
    put_le(h + 34, 16, 2);
    memcpy(h + 36, "data", 4);
    put_le(h + 40, data_bytes, 4);
}

/* ---------------------------------------------------------------- opus */
#ifdef HAVE_OPUS
static int ogg_out(serce_encoder *e, int flush) {
    ogg_page pg;
    while (flush ? ogg_stream_flush(&e->ogg, &pg) : ogg_stream_pageout(&e->ogg, &pg))
        if (emit(e, pg.header, (size_t)pg.header_len) || emit(e, pg.body, (size_t)pg.body_len)) return -1;
    return 0;
}

static int ogg_packet_in(serce_encoder *e, unsigned char *data, long n, int64_t granule, int bos, int eos) {
    ogg_packet p = {.packet = data, .bytes = n, .b_o_s = bos, .e_o_s = eos, .granulepos = granule, .packetno = e->packetno++};
    return ogg_stream_packetin(&e->ogg, &p) ? -1 : 0;
}

static int opus_frame_out(serce_encoder *e, int64_t granule, int eos) {
    unsigned char pkt[1500];
    const opus_int32 n = opus_encode(e->opus, e->frame, OPUS_FRAME, pkt, sizeof pkt);
    if (n < 0) return -1;
    e->frame_fill = 0;
    return ogg_packet_in(e, pkt, n, granule, 0, eos) || ogg_out(e, 0);
}

static int opus_open(serce_encoder *e) {
    int err;
    opus_int32 lookahead = 0;
    if (!(e->opus = opus_encoder_create(SERCE_SR, 1, OPUS_APPLICATION_AUDIO, &err)) || err != OPUS_OK) return -1;
    opus_encoder_ctl(e->opus, OPUS_SET_BITRATE(48000));
    opus_encoder_ctl(e->opus, OPUS_GET_LOOKAHEAD(&lookahead));
    e->preskip = lookahead * 2; /* granule positions count 48 kHz samples */
    uint32_t serial; /* unique per stream, so concatenated files stay valid chained Ogg */
    if (getrandom(&serial, sizeof serial, 0) != sizeof serial) serial = (uint32_t)time(NULL) ^ (uint32_t)(uintptr_t)e;
    if (ogg_stream_init(&e->ogg, (int)(serial & 0x7FFFFFFF))) return -1;
    e->ogg_init = 1;
    unsigned char head[19] = "OpusHead";
    head[8] = 1, head[9] = 1; /* version, channels */
    put_le(head + 10, (uint32_t)e->preskip, 2);
    put_le(head + 12, SERCE_SR, 4); /* input rate; output gain and mapping family 0 */
    static const char vendor[] = "serce";
    unsigned char tags[8 + 4 + sizeof vendor - 1 + 4] = "OpusTags";
    put_le(tags + 8, sizeof vendor - 1, 4);
    memcpy(tags + 12, vendor, sizeof vendor - 1);
    put_le(tags + 12 + sizeof vendor - 1, 0, 4);
    return ogg_packet_in(e, head, sizeof head, 0, 1, 0) || ogg_out(e, 1) || ogg_packet_in(e, tags, sizeof tags, 0, 0, 0) ||
           ogg_out(e, 1);
}

static int opus_write(serce_encoder *e, const int16_t *x, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t take = OPUS_FRAME - (size_t)e->frame_fill;
        take = take < n - i ? take : n - i;
        memcpy(e->frame + e->frame_fill, x + i, take * sizeof *x);
        e->frame_fill += (int)take, i += take;
        if (e->frame_fill == OPUS_FRAME && opus_frame_out(e, e->granule += 2 * OPUS_FRAME, 0)) return -1;
    }
    return ogg_out(e, 1); /* a page per write: the audio so far goes out now */
}

/* Pads with silence until the encoder's lookahead is flushed; the last granule trims the padding off. */
static int opus_finish(serce_encoder *e) {
    const int64_t end = e->preskip + 2 * (int64_t)e->samples;
    do {
        memset(e->frame + e->frame_fill, 0, sizeof(int16_t) * (size_t)(OPUS_FRAME - e->frame_fill));
        e->frame_fill = OPUS_FRAME;
        e->granule += 2 * OPUS_FRAME;
        if (opus_frame_out(e, e->granule >= end ? end : e->granule, e->granule >= end)) return -1;
    } while (e->granule < end);
    return ogg_out(e, 1);
}
#endif

/* ---------------------------------------------------------------- flac */
#ifdef HAVE_FLAC
static FLAC__StreamEncoderWriteStatus flac_write_cb(const FLAC__StreamEncoder *f, const FLAC__byte *buf, size_t n, uint32_t s,
                                                    uint32_t frame, void *ctx) {
    (void)f, (void)s, (void)frame;
    return emit(ctx, buf, n) ? FLAC__STREAM_ENCODER_WRITE_STATUS_FATAL_ERROR : FLAC__STREAM_ENCODER_WRITE_STATUS_OK;
}

static FLAC__StreamEncoderSeekStatus flac_seek_cb(const FLAC__StreamEncoder *f, FLAC__uint64 pos, void *ctx) {
    (void)f;
    return fseeko(((serce_encoder *)ctx)->sink.file, (off_t)pos, SEEK_SET) ? FLAC__STREAM_ENCODER_SEEK_STATUS_ERROR
                                                                           : FLAC__STREAM_ENCODER_SEEK_STATUS_OK;
}

static FLAC__StreamEncoderTellStatus flac_tell_cb(const FLAC__StreamEncoder *f, FLAC__uint64 *pos, void *ctx) {
    (void)f;
    const off_t p = ftello(((serce_encoder *)ctx)->sink.file);
    if (p < 0) return FLAC__STREAM_ENCODER_TELL_STATUS_ERROR;
    *pos = (FLAC__uint64)p;
    return FLAC__STREAM_ENCODER_TELL_STATUS_OK;
}

static int flac_open(serce_encoder *e) {
    if (!(e->flac = FLAC__stream_encoder_new())) return -1;
    FLAC__stream_encoder_set_channels(e->flac, 1);
    FLAC__stream_encoder_set_bits_per_sample(e->flac, 16);
    FLAC__stream_encoder_set_sample_rate(e->flac, SERCE_SR);
    FLAC__stream_encoder_set_compression_level(e->flac, 5);
    const int seekable = e->sink.file != NULL;
    return FLAC__stream_encoder_init_stream(e->flac, flac_write_cb, seekable ? flac_seek_cb : NULL,
                                            seekable ? flac_tell_cb : NULL, NULL, e) == FLAC__STREAM_ENCODER_INIT_STATUS_OK
               ? 0
               : -1;
}

static int flac_write(serce_encoder *e, const int16_t *x, size_t n) {
    FLAC__int32 buf[1024];
    for (size_t i = 0; i < n;) {
        const size_t k = n - i < 1024 ? n - i : 1024;
        for (size_t j = 0; j < k; j++) buf[j] = x[i + j];
        if (!FLAC__stream_encoder_process_interleaved(e->flac, buf, (uint32_t)k)) return -1;
        i += k;
    }
    return e->failed ? -1 : 0;
}
#endif

/* ---------------------------------------------------------------- dispatch */

serce_encoder *serce_encoder_open(const char *fmt, serce_sink sink) {
    const int f = find(fmt);
    if (f < 0 || !BUILT[f]) return NULL;
    serce_encoder *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->fmt = f, e->sink = sink;
    int rc = 0;
    unsigned char h[44];
    switch (f) {
    case F_WAV: wav_header(h, 0xFFFFFFFFu), rc = emit(e, h, sizeof h); break;
#ifdef HAVE_LAME
    case F_MP3: {
        static pthread_mutex_t lame_lock = PTHREAD_MUTEX_INITIALIZER; /* init rewrites global tables */
        pthread_mutex_lock(&lame_lock);
        rc = !(e->lame = lame_init());
        if (!rc) {
            lame_set_in_samplerate(e->lame, SERCE_SR);
            lame_set_out_samplerate(e->lame, SERCE_SR);
            lame_set_num_channels(e->lame, 1);
            lame_set_mode(e->lame, MONO);
            lame_set_brate(e->lame, 128);
            lame_set_quality(e->lame, 5);
            lame_set_bWriteVbrTag(e->lame, 0);
            rc = lame_init_params(e->lame) < 0;
        }
        pthread_mutex_unlock(&lame_lock);
        break;
    }
#endif
#ifdef HAVE_OPUS
    case F_OPUS: rc = opus_open(e); break;
#endif
#ifdef HAVE_FLAC
    case F_FLAC: rc = flac_open(e); break;
#endif
    }
    if (rc) {
        serce_encoder_close(e, 0);
        return NULL;
    }
    return e;
}

int serce_encoder_write(serce_encoder *e, const float *pcm, size_t n) {
    if (e->failed) return -1;
    if (n > e->s16_cap) {
        int16_t *p = realloc(e->s16, n * sizeof *p);
        if (!p) return e->failed = 1, -1;
        e->s16 = p, e->s16_cap = n;
    }
    serce_to_s16(pcm, n, e->s16);
    int rc = 0;
    switch (e->fmt) {
    case F_PCM:
    case F_WAV: rc = emit(e, e->s16, n * 2); break; /* little-endian hosts (x86, ARM Linux) */
#ifdef HAVE_LAME
    case F_MP3: {
        const size_t cap = n + n / 4 + 7200;
        if ((rc = grow_out(e, cap))) break;
        int k = lame_encode_buffer(e->lame, e->s16, e->s16, (int)n, e->out, (int)cap);
        rc = k < 0 || emit(e, e->out, (size_t)k);
        break;
    }
#endif
#ifdef HAVE_OPUS
    case F_OPUS: rc = opus_write(e, e->s16, n); break;
#endif
#ifdef HAVE_FLAC
    case F_FLAC: rc = flac_write(e, e->s16, n); break;
#endif
    }
    e->samples += n;
    if (rc) e->failed = 1;
    return rc ? -1 : 0;
}

int serce_encoder_close(serce_encoder *e, int finish) {
    if (!e) return -1;
    if (!finish) e->failed = 1; /* libFLAC's delete still finishes: drop its output */
    int rc = e->failed;
    if (finish && !rc) {
        switch (e->fmt) {
        case F_WAV:
            if (e->sink.file && e->samples * 2 < 0xFFFFFFFFu - 36) { /* seekable: real sizes */
                unsigned char h[44];
                wav_header(h, (uint32_t)(e->samples * 2));
                FILE *f = e->sink.file;
                rc = fflush(f) || fseeko(f, 0, SEEK_SET) || fwrite(h, 1, sizeof h, f) != sizeof h || fseeko(f, 0, SEEK_END);
            }
            break;
#ifdef HAVE_LAME
        case F_MP3: {
            int k;
            rc = grow_out(e, 7200) || (k = lame_encode_flush(e->lame, e->out, (int)e->out_cap)) < 0 || emit(e, e->out, (size_t)k);
            break;
        }
#endif
#ifdef HAVE_OPUS
        case F_OPUS: rc = opus_finish(e); break;
#endif
#ifdef HAVE_FLAC
        case F_FLAC: /* the STREAMINFO rewrite leaves the file position inside the header */
            rc = !FLAC__stream_encoder_finish(e->flac) || e->failed || (e->sink.file && fseeko(e->sink.file, 0, SEEK_END));
            break;
#endif
        }
    }
#ifdef HAVE_LAME
    if (e->lame) lame_close(e->lame);
#endif
#ifdef HAVE_OPUS
    if (e->opus) opus_encoder_destroy(e->opus);
    if (e->ogg_init) ogg_stream_clear(&e->ogg);
#endif
#ifdef HAVE_FLAC
    if (e->flac) FLAC__stream_encoder_delete(e->flac); /* finishes first if still running */
#endif
    free(e->s16), free(e->out), free(e);
    return rc ? -1 : 0;
}
