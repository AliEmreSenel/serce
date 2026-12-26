/* Bilingual Turkish/English speech recognition in plain C: log-mel features, stride-2 conv front end, ConformerLite,
 * a looped sliding-window block with self-conditioned CTC, ConformerLite, and transducer beam search. */
#ifndef SERCE_ASR_H
#define SERCE_ASR_H

#include <stddef.h>

#define SERCE_ASR_SR 16000
#define SERCE_ASR_MAX_PIECE (30 * SERCE_ASR_SR) /* the longest training clips; longer audio is recognized in pieces */

typedef struct serce_asr serce_asr;

/* Loads a weight file; NULL on failure with a message in err. */
serce_asr *serce_asr_load(const char *path, char *err, size_t errlen);
void serce_asr_free(serce_asr *a);
int serce_asr_bilingual(const serce_asr *a);

/* Optional intermediate outputs for the parity test; each is malloc'd and owned by the caller. */
typedef struct {
    float *feats; /* frames x 80 normalized log-mel */
    float *enc;   /* enc_frames x 144 encoder output */
    int frames, enc_frames;
    char *ctc; /* the CTC head's greedy transcript */
} serce_asr_debug;

/* One utterance of 16 kHz mono audio (at most 120 s; best within 30 s, as trained) -> transcript, malloc'd UTF-8
 * (empty if nothing was heard). NULL on failure. Thread-safe: the model is read-only. */
char *serce_asr_recognize(const serce_asr *a, const float *pcm, size_t n, serce_asr_debug *dbg);

typedef struct {
    size_t start, end; /* samples */
    char *text;        /* malloc'd; empty if nothing was heard */
} serce_asr_piece;

/* Any length of 16 kHz audio -> pieces of at most SERCE_ASR_MAX_PIECE samples, recognized one by one: audio that
 * fits is one piece; longer audio is cut into nearly equal pieces, each cut at the quietest 0.2 s within 40% of the
 * equal length. Returns the piece count, -1 on failure; *pieces is malloc'd (free with serce_asr_pieces_free). */
long serce_asr_transcribe(const serce_asr *a, const float *pcm, size_t n, serce_asr_piece **pieces);
void serce_asr_pieces_free(serce_asr_piece *p, long n);
/* The pieces' texts joined by single spaces, malloc'd. */
char *serce_asr_join(const serce_asr_piece *p, long n);

/* Live endpointing: cuts a stream of 16 kHz audio into utterances and recognizes each when the speaker pauses.
 * An utterance starts after three 20 ms frames 12 dB above the noise floor (the quietest frame of the last 3 s, digital
 * silence aside) and above -55 dBFS, keeping the 0.3 s before them, and ends after 0.7 s with no frame 6 dB above it,
 * or at SERCE_ASR_MAX_PIECE; one with under 0.2 s of speech (a click, a bump) is not recognized. fn(ctx, text, 1)
 * reports each ended utterance (text empty if nothing was recognized); with partials, fn(ctx, text, 0) reports the
 * utterance so far every 0.5 s (or 1/8 of its length, if more) while it lasts, at most once per serce_listener_feed
 * call. fn runs inside
 * serce_listener_feed / _end. */
typedef void (*serce_text_fn)(void *ctx, const char *text, int final);
typedef struct serce_listener serce_listener;
serce_listener *serce_listener_new(const serce_asr *a, int partials, serce_text_fn fn, void *ctx);
int serce_listener_feed(serce_listener *l, const float *pcm, size_t n); /* any block size; 0 = ok */
int serce_listener_end(serce_listener *l);                              /* end of input: finishes the utterance */
void serce_listener_free(serce_listener *l);

/* torchaudio.functional.resample (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99), as asr.py resamples:
 * in (n samples at sr_in) -> *out (malloc'd, *n_out samples at sr_out). 0 on success; -1 when out of memory or the
 * reduced ratio sr_in : sr_out has a term over 100000. */
int serce_resample(const float *in, size_t n, int sr_in, int sr_out, float **out, size_t *n_out);

/* The same as a stream: push the input in blocks of any size, then finish takes the output (the same samples as
 * serce_resample of the whole input; malloc'd, the caller's). Memory is the output plus about one block. */
typedef struct serce_resampler serce_resampler;
serce_resampler *serce_resampler_new(int sr_in, int sr_out); /* NULL: out of memory or an unsupported ratio */
int serce_resampler_push(serce_resampler *r, const float *in, size_t n);
int serce_resampler_finish(serce_resampler *r, float **out, size_t *n_out);
void serce_resampler_free(serce_resampler *r);

#endif
