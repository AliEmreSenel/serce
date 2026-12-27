/* The serce front ends: the HTTP server (server.c), sound-card playback (play.c), audio files in (audio_in.c) and
 * live transcription (listen.c). */
#ifndef SERCE_APP_H
#define SERCE_APP_H

#include <stddef.h>
#include <stdio.h>

#include "asr.h"
#include "engine.h"

typedef struct {
    const serce_engine *engine;
    const char *host;
    int port;
    size_t max_chars;
    long created;        /* model timestamp for /v1/models */
    const char *api_key; /* NULL: no auth */
    const serce_asr *asr; /* NULL: no /v1/audio/transcriptions */
    const char *cors;     /* origin whose web pages may call the API, or "*"; NULL: none */
} serce_server_opts;

/* Serves the OpenAI-compatible API until SIGINT/SIGTERM. Returns a process exit code. */
int serce_serve(const serce_server_opts *o);

typedef struct serce_player serce_player;
/* Opens the default ALSA device; audio plays on its own thread while the caller synthesizes more. */
serce_player *serce_play_open(char *err, size_t errlen);
/* Queues pcm (24 kHz mono, malloc'd; the player frees it). 0 = queued. */
int serce_play_push(serce_player *p, float *pcm, size_t n);
/* Plays out everything queued, then closes. 0 = ok. */
int serce_play_close(serce_player *p);

/* An audio file (path) or the bytes of one (data, len) of at most max_seconds -> mono 16 kHz float for the
 * recognizer, *pcm malloc'd. Anything libsndfile reads: WAV, FLAC, Ogg Vorbis/Opus, MP3. 0 on success, else -1 with
 * a message in err. */
#define SERCE_FILE_SECONDS (4 * 3600) /* the longest file the command line reads */
int serce_audio_read(const char *path, const void *data, size_t len, int max_seconds, float **pcm, size_t *n, char *err,
                     size_t errlen);

/* Writes each utterance heard on the default capture device as a line to out, until SIGINT/SIGTERM; or, with a
 * path, each utterance in that audio file (the same endpointing, run over the file). Returns a process exit code. */
int serce_listen(const serce_asr *a, const char *path, FILE *out);

#endif
