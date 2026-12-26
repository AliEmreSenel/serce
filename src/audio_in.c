/* Audio in for the recognizer: any file or buffer libsndfile reads (WAV, FLAC, Ogg Vorbis/Opus, MP3, ...) -> mono
 * 16 kHz float, as asr.py's transcribe reads it (soundfile, channel mean, torchaudio resampling). */
#include "app.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_SNDFILE
#include <sndfile.h>

typedef struct {
    const unsigned char *p;
    sf_count_t len, pos;
} mem_t;

static sf_count_t mem_len(void *u) { return ((mem_t *)u)->len; }
static sf_count_t mem_tell(void *u) { return ((mem_t *)u)->pos; }
static sf_count_t mem_seek(sf_count_t off, int whence, void *u) {
    mem_t *m = u;
    const sf_count_t to = whence == SEEK_SET ? off : whence == SEEK_CUR ? m->pos + off : m->len + off;
    if (to < 0 || to > m->len) return -1;
    return m->pos = to;
}
static sf_count_t mem_read(void *dst, sf_count_t n, void *u) {
    mem_t *m = u;
    if (n > m->len - m->pos) n = m->len - m->pos;
    if (n <= 0) return 0;
    memcpy(dst, m->p + m->pos, (size_t)n);
    m->pos += n;
    return n;
}
static sf_count_t mem_write(const void *src, sf_count_t n, void *u) { return (void)src, (void)n, (void)u, 0; }

/* Decodes and resamples in blocks, so memory is the 16 kHz result whatever the file's rate. */
int serce_audio_read(const char *path, const void *data, size_t len, int max_seconds, float **pcm, size_t *n, char *err,
                     size_t errlen) {
    SF_INFO info = {0};
    mem_t mem = {data, (sf_count_t)len, 0};
    SF_VIRTUAL_IO io = {mem_len, mem_seek, mem_read, mem_write, mem_tell};
    SNDFILE *sf = path ? sf_open(path, SFM_READ, &info) : sf_open_virtual(&io, SFM_READ, &info, &mem);
    const char *name = path ? path : "upload";
    if (!sf) {
        snprintf(err, errlen, "cannot read %s as audio (%s)", path ? path : "the upload", sf_strerror(NULL));
        return -1;
    }
    enum { BLOCK = 4096 };
    float *frame = NULL, mix[BLOCK];
    serce_resampler *rs = NULL;
    int rc = -1;
    if (info.channels < 1 || info.samplerate < 1 || info.frames < 0) {
        snprintf(err, errlen, "%s: unsupported audio (%d channels at %d Hz)", name, info.channels, info.samplerate);
        goto done;
    }
    /* max_seconds bounds the output; the work is bounded too, whatever rate and channels the file claims: at most as
     * many samples as max_seconds of 48 kHz stereo. The frame count may be unknown (SF_COUNT_MAX from a stream), or for
     * MP3 a guess from the first frames (VBR without a Xing header), so it only refuses early when it is exact. */
    const sf_count_t limit = (sf_count_t)max_seconds * info.samplerate, budget = (sf_count_t)max_seconds * 96000 / info.channels;
    const sf_count_t most = limit < budget ? limit : budget;
    if (info.frames < SF_COUNT_MAX && (info.format & SF_FORMAT_TYPEMASK) != SF_FORMAT_MPEG && info.frames > most)
        goto too_long;
    if (!(rs = serce_resampler_new(info.samplerate, SERCE_ASR_SR))) {
        snprintf(err, errlen, "%s: cannot resample from %d Hz", name, info.samplerate);
        goto done;
    }
    if (!(frame = malloc(sizeof(float) * BLOCK * (size_t)info.channels))) goto oom;
    sf_count_t got = 0;
    for (sf_count_t k; (k = sf_readf_float(sf, frame, most - got < BLOCK ? most - got + 1 : BLOCK)) > 0; got += k) {
        if (got + k > most) goto too_long;
        for (sf_count_t i = 0; i < k; i++) { /* soundfile's float32 frames, channel mean as numpy computes it */
            float s = 0.0f;
            for (int c = 0; c < info.channels; c++) s += frame[i * info.channels + c];
            s /= (float)info.channels;
            mix[i] = isfinite(s) ? s : 0.0f; /* a NaN or inf in a float file would blank the transcript */
        }
        if (serce_resampler_push(rs, mix, (size_t)k)) goto oom;
    }
    if (sf_error(sf)) {
        snprintf(err, errlen, "%s: %s", name, sf_strerror(sf));
        goto done;
    }
    if (serce_resampler_finish(rs, pcm, n)) goto oom;
    rc = 0;
    goto done;
too_long:
    snprintf(err, errlen, "%s: longer than %d minutes, or more data than %d minutes of 48 kHz stereo", name,
             max_seconds / 60, max_seconds / 60);
    goto done;
oom:
    snprintf(err, errlen, "out of memory");
done:
    free(frame), serce_resampler_free(rs);
    sf_close(sf);
    return rc;
}

#else

int serce_audio_read(const char *path, const void *data, size_t len, int max_seconds, float **pcm, size_t *n, char *err,
                     size_t errlen) {
    (void)path, (void)data, (void)len, (void)max_seconds, (void)pcm, (void)n;
    snprintf(err, errlen, "built without libsndfile: install libsndfile1-dev and rebuild to read audio files");
    return -1;
}

#endif
