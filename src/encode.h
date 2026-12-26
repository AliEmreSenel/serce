/* 24 kHz mono float audio -> OpenAI's response formats, streamed as it is produced: pcm (raw s16le), wav (16-bit,
 * 0xFFFFFFFF sizes unless the output is a seekable file), mp3 (LAME, 128 kbps), opus (libopus in Ogg, 48 kbps),
 * flac (libFLAC). The library formats exist only when built with them; aac is known but never built (Debian has
 * no AAC encoder library in main besides FFmpeg's and the dated vo-aacenc). */
#ifndef SERCE_ENCODE_H
#define SERCE_ENCODE_H

#include <stddef.h>
#include <stdio.h>

typedef struct {
    int (*write)(void *ctx, const void *data, size_t n); /* 0 = written */
    void *ctx;
    FILE *file; /* the output, if it is a seekable file: WAV sizes and FLAC STREAMINFO are filled in at the end */
} serce_sink;

typedef struct serce_encoder serce_encoder;

/* 1: available, 0: a known format this build lacks, -1: not a format. */
int serce_format_available(const char *fmt);
const char *serce_format_mime(const char *fmt);
/* Writes any header right away. NULL on failure. */
serce_encoder *serce_encoder_open(const char *fmt, serce_sink sink);
int serce_encoder_write(serce_encoder *e, const float *pcm, size_t n); /* 0 = ok */
/* finish: flush and finalize the stream; else just free it (abandoned stream). 0 = ok. */
int serce_encoder_close(serce_encoder *e, int finish);

#endif
