/* OpenAI-compatible speech API on libmicrohttpd.
 *
 * POST /v1/audio/speech takes OpenAI's request body (model, input of 1-4096 characters, voice as a name or {"id"},
 * instructions (accepted, ignored), response_format mp3|opus|aac|flac|wav|pcm, speed 0.25-4, stream_format
 * audio|sse; null means absent, unknown fields are ignored). Each text chunk is sent as soon as it is synthesized:
 * as chunked HTTP for stream_format=audio, or as speech.audio.delta events, then speech.audio.done with usage, then
 * [DONE], for sse. A failure mid-stream aborts the connection, so a truncated stream is never mistaken for a whole
 * one; a client that disconnects stops synthesis after the chunk in progress. Also GET /v1/models,
 * GET /v1/audio/voices ({"voices": [{"id", "name"}]}, Open WebUI's convention) and GET /health. OpenAI voice names
 * fall back to "default" unless a voice file has that name.
 *
 * POST /v1/audio/transcriptions (when the server has recognizer weights) takes OpenAI's multipart form: file (up to
 * 25 MB of anything libsndfile reads: WAV, FLAC, Ogg Vorbis/Opus, MP3), response_format json|text|srt|vtt|
 * verbose_json; model, language, prompt and temperature are accepted and ignored (language is detected automatically).
 * Audio over 30 s is recognized in pieces cut at quiet moments, which become the srt/vtt cues and verbose_json
 * segments. Each connection has its own thread, so requests run in parallel on separate cores.
 *
 * OPTIONS is answered without the API key, which browsers never send on preflights. With opts.cors set, every response
 * names that origin and OPTIONS allows the preflighted request, so web pages from that origin can call the API. */
#include "app.h"

#include <stdio.h>

#ifdef HAVE_MHD
#include <cjson/cJSON.h>
#include <errno.h>
#include <math.h>
#include <microhttpd.h>
#include <netdb.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "encode.h"

#if MHD_VERSION < 0x00097002
typedef int mhd_result;
#else
typedef enum MHD_Result mhd_result;
#endif

#define MODEL_ID "serce"
#define MAX_BODY (256 * 1024) /* 2 x 4096 characters as \u escapes fit with room to spare */
#define MAX_UPLOAD (25 * 1024 * 1024) /* OpenAI's limit for transcription uploads */
#define MAX_UPLOAD_SECONDS 3600         /* decoded at 16 kHz: 230 MB per request at most */
#define MAX_INPUT 4096

static const char *cors_origin; /* set before the server starts; NULL: no CORS headers */
static sem_t synth_slots; /* one synthesis per core at a time; more requests wait their turn */

static const char *OPENAI_VOICES[] = {"alloy", "ash",     "ballad", "coral", "echo",  "fable", "onyx",
                                      "nova",  "sage",    "shimmer", "verse", "marin", "cedar"};

typedef struct {
    char *data;
    size_t len, cap, pos;
} buf_t;

static int buf_add(buf_t *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 4096;
        while (cap < b->len + n) cap *= 2;
        char *d = realloc(b->data, cap);
        if (!d) return -1;
        b->data = d, b->cap = cap;
    }
    if (n) memcpy(b->data + b->len, p, n);
    b->len += n;
    return 0;
}

static int buf_puts(buf_t *b, const char *s) { return buf_add(b, s, strlen(s)); }
static int buf_sink(void *ctx, const void *p, size_t n) { return buf_add(ctx, p, n); }

static int buf_base64(buf_t *b, const unsigned char *p, size_t n) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t)p[i] << 16 | (i + 1 < n ? (uint32_t)p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        const char q[4] = {T[v >> 18], T[(v >> 12) & 63], i + 1 < n ? T[(v >> 6) & 63] : '=', i + 2 < n ? T[v & 63] : '='};
        if (buf_add(b, q, 4)) return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------- streamed speech */

typedef struct {
    serce_speech speech;
    serce_encoder *enc;
    uint64_t rng;
    int sse, done;
    buf_t raw; /* sse: encoder output not yet wrapped in an event */
    buf_t out; /* bytes for the client */
} stream_t;

/* Synthesizes and encodes the next chunk into s->out, or finishes the stream. */
static int produce(stream_t *s) {
    float *pcm;
    size_t n;
    while (sem_wait(&synth_slots) == -1 && errno == EINTR) {}
    const int got = serce_speech_next(&s->speech, &pcm, &n);
    sem_post(&synth_slots);
    if (got < 0) return -1;
    if (got) {
        const int rc = serce_encoder_write(s->enc, pcm, n);
        free(pcm);
        if (rc) return -1;
    } else {
        const int rc = serce_encoder_close(s->enc, 1);
        s->enc = NULL;
        if (rc) return -1;
        s->done = 1;
    }
    if (!s->sse) return 0;
    if (s->raw.len && (buf_puts(&s->out, "data: {\"type\":\"speech.audio.delta\",\"audio\":\"") ||
                       buf_base64(&s->out, (unsigned char *)s->raw.data, s->raw.len) || buf_puts(&s->out, "\"}\n\n")))
        return -1;
    s->raw.len = 0;
    if (s->done) { /* OpenAI counts tokens; here input = token ids (characters + 2 per chunk), output = 80 fps frames */
        char ev[256];
        const size_t in = s->speech.input_tokens, out = s->speech.samples / SERCE_HOP;
        snprintf(ev, sizeof ev,
                 "data: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":%zu,\"output_tokens\":%zu,"
                 "\"total_tokens\":%zu}}\n\ndata: [DONE]\n\n",
                 in, out, in + out);
        if (buf_puts(&s->out, ev)) return -1;
    }
    return 0;
}

static ssize_t stream_read(void *cls, uint64_t pos, char *dst, size_t max) {
    stream_t *s = cls;
    (void)pos;
    while (s->out.pos == s->out.len) {
        s->out.pos = s->out.len = 0;
        if (s->done) return MHD_CONTENT_READER_END_OF_STREAM;
        if (produce(s)) {
            fprintf(stderr, "speech: synthesis or encoding failed mid-stream; aborting the response\n");
            return MHD_CONTENT_READER_END_WITH_ERROR;
        }
    }
    const size_t n = s->out.len - s->out.pos < max ? s->out.len - s->out.pos : max;
    memcpy(dst, s->out.data + s->out.pos, n);
    s->out.pos += n;
    return (ssize_t)n;
}

static void stream_free(void *cls) {
    stream_t *s = cls;
    if (s->enc) serce_encoder_close(s->enc, 0);
    serce_speech_end(&s->speech);
    free(s->raw.data), free(s->out.data), free(s);
}

/* ---------------------------------------------------------------- responses */

/* Every response goes out here: queues r and drops our reference to it. */
static mhd_result respond(struct MHD_Connection *c, unsigned status, struct MHD_Response *r) {
    if (cors_origin) MHD_add_response_header(r, "Access-Control-Allow-Origin", cors_origin);
    const mhd_result rc = MHD_queue_response(c, status, r);
    MHD_destroy_response(r);
    return rc;
}

static mhd_result send_json(struct MHD_Connection *c, unsigned status, cJSON *j, const char *hname, const char *hval) {
    char *txt = cJSON_PrintUnformatted(j);
    cJSON_Delete(j);
    if (!txt) return MHD_NO;
    struct MHD_Response *r = MHD_create_response_from_buffer(strlen(txt), txt, MHD_RESPMEM_MUST_FREE);
    if (!r) return free(txt), MHD_NO;
    MHD_add_response_header(r, "Content-Type", "application/json");
    if (hname) MHD_add_response_header(r, hname, hval);
    return respond(c, status, r);
}

static mhd_result send_error(struct MHD_Connection *c, unsigned status, const char *msg, const char *param, const char *hname,
                             const char *hval) {
    cJSON *j = cJSON_CreateObject(), *e = cJSON_AddObjectToObject(j, "error");
    cJSON_AddStringToObject(e, "message", msg);
    cJSON_AddStringToObject(e, "type", status < 500 ? "invalid_request_error" : "server_error");
    if (param) cJSON_AddStringToObject(e, "param", param);
    else cJSON_AddNullToObject(e, "param");
    cJSON_AddNullToObject(e, "code");
    return send_json(c, status, j, hname, hval);
}

/* Compares in time independent of where they differ (the key's length still shows). */
static int ct_equal(const char *got, const char *want) {
    const size_t lg = strlen(got), lw = strlen(want);
    volatile unsigned char d = (unsigned char)(lg != lw);
    for (size_t i = 0; i < lw; i++) d |= (unsigned char)((i < lg ? got[i] : 0) ^ want[i]);
    return d == 0;
}

static int json_has_nul_escape(const char *s, size_t len) {
    int in_str = 0;
    for (size_t i = 0; i < len; i++) {
        if (!in_str) {
            if (s[i] == '"') in_str = 1;
            continue;
        }
        if (s[i] == '\\' && i + 1 < len) {
            if (s[i + 1] == 'u' && i + 5 < len && !memcmp(s + i + 2, "0000", 4)) return 1;
            i++;
        } else if (s[i] == '"') {
            in_str = 0;
        }
    }
    return 0;
}

static const cJSON *field(const cJSON *obj, const char *name) { /* JSON null counts as absent */
    const cJSON *v = cJSON_GetObjectItemCaseSensitive(obj, name);
    return cJSON_IsNull(v) ? NULL : v;
}

/* Bytes of s that fit in max without splitting a UTF-8 sequence. */
static int utf8_prefix(const char *s, int max) {
    int n = (int)strnlen(s, (size_t)max + 1);
    if (n <= max) return n;
    while (max > 0 && ((unsigned char)s[max] & 0xC0) == 0x80) max--;
    return max;
}

static int authorized(struct MHD_Connection *c, const char *key) {
    const char *auth = MHD_lookup_connection_value(c, MHD_HEADER_KIND, MHD_HTTP_HEADER_AUTHORIZATION);
    return auth && !strncasecmp(auth, "Bearer ", 7) && ct_equal(auth + 7, key);
}

/* ---------------------------------------------------------------- routes */

typedef struct {
    buf_t body;
    int too_big, oom;
    struct MHD_PostProcessor *pp; /* transcription form fields: */
    buf_t file;
    int files, bad_form;
    char format[32], stream[8];
} request_t;

static mhd_result speech(struct MHD_Connection *c, const serce_server_opts *o, request_t *rq) {
    if (rq->too_big) return send_error(c, 413, "Request body is too large.", NULL, NULL, NULL);
    if (rq->oom) return send_error(c, 500, "Out of memory.", NULL, NULL, NULL);
    if (buf_add(&rq->body, "", 1)) return send_error(c, 500, "Out of memory.", NULL, NULL, NULL);
    if (serce_utf8_count(rq->body.data, rq->body.len - 1) < 0) /* also keeps error messages that echo input valid */
        return send_error(c, 400, "Request body must be UTF-8 JSON.", NULL, NULL, NULL);
    if (json_has_nul_escape(rq->body.data, rq->body.len - 1))
        return send_error(c, 400, "Request body must not contain NUL characters.", NULL, NULL, NULL);
    const char *parse_end = NULL;
    cJSON *j = cJSON_ParseWithLengthOpts(rq->body.data, rq->body.len - 1, &parse_end, 0);
    if (!cJSON_IsObject(j)) {
        cJSON_Delete(j);
        return send_error(c, 400, "Request body must be a JSON object.", NULL, NULL, NULL);
    }
    const char *body_end = rq->body.data + rq->body.len - 1;
    while (parse_end && parse_end < body_end &&
           (*parse_end == ' ' || *parse_end == '\t' || *parse_end == '\r' || *parse_end == '\n'))
        parse_end++;
    if (parse_end != body_end) {
        cJSON_Delete(j);
        return send_error(c, 400, "Request body must contain a single JSON object.", NULL, NULL, NULL);
    }
    char msg[1024];
    const char *param = NULL, *voice = "default", *fmt = "mp3", *input;
    double speed = 1.0;
    int sse = 0;
    const cJSON *v;
#define FAIL(p, ...) \
    do { snprintf(msg, sizeof msg, __VA_ARGS__); param = p; goto bad; } while (0)
    if ((v = field(j, "model")) && (!cJSON_IsString(v) || serce_utf8_count(v->valuestring, strlen(v->valuestring)) < 0))
        FAIL("model", "model: must be a valid UTF-8 string.");
    if (!(v = field(j, "input"))) FAIL("input", "input: field required.");
    if (!cJSON_IsString(v)) FAIL("input", "input: must be a string.");
    input = v->valuestring;
    const long n_in = serce_utf8_count(input, strlen(input));
    if (n_in < 0) FAIL("input", "input: contains invalid UTF-8.");
    if (n_in < 1 || n_in > MAX_INPUT) FAIL("input", "input: must be 1 to %d characters, got %ld.", MAX_INPUT, n_in);
    if ((v = field(j, "voice"))) {
        if (cJSON_IsObject(v)) v = field(v, "id");
        if (!cJSON_IsString(v)) FAIL("voice", "voice: must be a voice name or {\"id\": name}.");
        if (serce_utf8_count(v->valuestring, strlen(v->valuestring)) < 0) FAIL("voice", "voice: contains invalid UTF-8.");
        voice = v->valuestring;
    }
    if ((v = field(j, "instructions"))) {
        const long n_inst = cJSON_IsString(v) ? serce_utf8_count(v->valuestring, strlen(v->valuestring)) : -1;
        if (!cJSON_IsString(v) || n_inst < 0 || n_inst > MAX_INPUT)
            FAIL("instructions", "instructions: must be a valid UTF-8 string of at most %d characters.", MAX_INPUT);
    }
    if ((v = field(j, "response_format"))) {
        if (!cJSON_IsString(v) || serce_utf8_count(v->valuestring, strlen(v->valuestring)) < 0 ||
            serce_format_available(v->valuestring) < 0)
            FAIL("response_format", "response_format: must be one of mp3, opus, aac, flac, wav, pcm.");
        fmt = v->valuestring;
    }
    if ((v = field(j, "speed"))) {
        if (!cJSON_IsNumber(v) || !(v->valuedouble >= 0.25 && v->valuedouble <= 4.0))
            FAIL("speed", "speed: must be a number from 0.25 to 4.");
        speed = v->valuedouble;
    }
    if ((v = field(j, "stream_format"))) {
        if (!cJSON_IsString(v) || serce_utf8_count(v->valuestring, strlen(v->valuestring)) < 0 ||
            (strcmp(v->valuestring, "audio") && strcmp(v->valuestring, "sse")))
            FAIL("stream_format", "stream_format: must be 'audio' or 'sse'.");
        sse = !strcmp(v->valuestring, "sse");
    }
    const serce_voice *vc = serce_voice_find(o->engine, voice);
    for (size_t i = 0; !vc && i < sizeof OPENAI_VOICES / sizeof *OPENAI_VOICES; i++)
        if (!strcmp(voice, OPENAI_VOICES[i])) vc = &o->engine->voices[0];
    if (!vc) {
        size_t k = (size_t)snprintf(msg, sizeof msg, "Unknown voice '%.*s'. Available:", utf8_prefix(voice, 64), voice);
        for (size_t i = 0; i < o->engine->n_voices; i++) { /* whole names only; names are at most 63 bytes */
            if (k + 70 > sizeof msg) {
                strcpy(msg + k, " ...");
                break;
            }
            k += (size_t)snprintf(msg + k, sizeof msg - k, "%s %s", i ? "," : "", o->engine->voices[i].name);
        }
        param = "voice";
        goto bad;
    }
    if (!serce_format_available(fmt)) {
        int k = snprintf(msg, sizeof msg, "response_format '%s' is not available in this build; use one of:", fmt);
        static const char *all[] = {"mp3", "opus", "aac", "flac", "wav", "pcm"};
        for (size_t i = 0; i < 6; i++)
            if (serce_format_available(all[i]) > 0) k += snprintf(msg + k, sizeof msg - (size_t)k, " %s", all[i]);
        param = "response_format";
        goto bad;
    }
#undef FAIL

    stream_t *s = calloc(1, sizeof *s);
    if (!s) return cJSON_Delete(j), send_error(c, 500, "Out of memory.", NULL, NULL, NULL);
    s->sse = sse;
    if (getrandom(&s->rng, sizeof s->rng, 0) != sizeof s->rng)
        s->rng = (uint64_t)time(NULL) << 32 ^ (uint64_t)(uintptr_t)s;
    if (!serce_speech_start(&s->speech, o->engine->model, vc->emb, vc->n_ref, input, speed, o->max_chars, &s->rng)) {
        stream_free(s);
        snprintf(msg, sizeof msg, "input: nothing to speak after normalization.");
        param = "input";
        goto bad;
    }
    const char *mime = serce_format_mime(fmt);
    s->enc = serce_encoder_open(fmt, (serce_sink){buf_sink, sse ? &s->raw : &s->out, NULL});
    cJSON_Delete(j);
    if (!s->enc) return stream_free(s), send_error(c, 500, "Could not start the audio encoder.", NULL, NULL, NULL);
    struct MHD_Response *r = MHD_create_response_from_callback(MHD_SIZE_UNKNOWN, 32 * 1024, stream_read, s, stream_free);
    if (!r) return stream_free(s), MHD_NO;
    MHD_add_response_header(r, "Content-Type", sse ? "text/event-stream; charset=utf-8" : mime);
    if (sse) MHD_add_response_header(r, "Cache-Control", "no-cache");
    return respond(c, 200, r);
bad:
    cJSON_Delete(j);
    return send_error(c, 400, msg, param, NULL, NULL);
}

static mhd_result post_field(void *cls, enum MHD_ValueKind kind, const char *key, const char *filename,
                             const char *content_type, const char *transfer_encoding, const char *data, uint64_t off,
                             size_t size) {
    (void)kind, (void)filename, (void)content_type, (void)transfer_encoding;
    request_t *rq = cls;
    if (!key) return MHD_YES; /* a part without a name: nothing we read */
    if (!strcmp(key, "file")) {
        if (off == 0 && size) rq->files++; /* a part can open with an empty call, then its data, both at 0 */
        if (rq->file.len + size > MAX_UPLOAD) rq->too_big = 1;
        else if (!rq->oom && buf_add(&rq->file, data, size)) rq->oom = 1;
        return MHD_YES;
    }
    char *dst = !strcmp(key, "response_format") ? rq->format : !strcmp(key, "stream") ? rq->stream : NULL;
    const size_t cap = dst == rq->format ? sizeof rq->format : sizeof rq->stream;
    if (dst) {
        const size_t have = strlen(dst);
        if (off + size >= cap || have != off) dst[0] = '\x7f'; /* too long to be valid: rejected below */
        else memcpy(dst + have, data, size), dst[have + size] = 0;
    }
    return MHD_YES;
}

static void timestamp(char *out, size_t len, double sec, char frac_sep) {
    const long ms = (long)(sec * 1000.0 + 0.5);
    snprintf(out, len, "%02ld:%02ld:%02ld%c%03ld", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, frac_sep, ms % 1000);
}

static mhd_result transcriptions(struct MHD_Connection *c, const serce_server_opts *o, request_t *rq) {
    if (!o->asr)
        return send_error(c, 404, "This server has no speech recognizer: start it with recognizer weights (-a).", NULL, NULL, NULL);
    if (rq->too_big) return send_error(c, 413, "Audio file is too large (at most 25 MB).", "file", NULL, NULL);
    if (rq->oom) return send_error(c, 500, "Out of memory.", NULL, NULL, NULL);
    if (rq->bad_form) return send_error(c, 400, "Malformed multipart/form-data body.", NULL, NULL, NULL);
    if (!rq->pp || !rq->files)
        return send_error(c, 400, "file: field required, and not empty (send the audio as multipart/form-data).", "file", NULL, NULL);
    if (rq->files > 1) return send_error(c, 400, "file: send one audio file.", "file", NULL, NULL);
    const char *fmt = *rq->format ? rq->format : "json";
    static const char *FORMATS[] = {"json", "text", "srt", "vtt", "verbose_json"};
    int f = 0;
    while (f < 5 && strcmp(fmt, FORMATS[f])) f++;
    if (f == 5) return send_error(c, 400, "response_format: must be one of json, text, srt, verbose_json, vtt.", "response_format", NULL, NULL);
    if (!strcmp(rq->stream, "true")) return send_error(c, 400, "stream: streaming transcription is not supported.", "stream", NULL, NULL);
    char err[512], msg[600];
    float *pcm;
    size_t n;
    while (sem_wait(&synth_slots) == -1 && errno == EINTR) {} /* decoding is work too, and holds the audio */
    if (serce_audio_read(NULL, rq->file.data, rq->file.len, MAX_UPLOAD_SECONDS, &pcm, &n, err, sizeof err)) {
        sem_post(&synth_slots);
        snprintf(msg, sizeof msg, "file: could not decode the audio (%s). Send WAV, FLAC, Ogg Vorbis/Opus or MP3.", err);
        return send_error(c, 400, msg, "file", NULL, NULL);
    }
    serce_asr_piece *p = NULL;
    const long np = serce_asr_transcribe(o->asr, pcm, n, &p);
    sem_post(&synth_slots);
    free(pcm);
    char *text = np > 0 ? serce_asr_join(p, np) : NULL;
    if (!text) return serce_asr_pieces_free(p, np > 0 ? np : 0), send_error(c, 500, "Recognition failed.", NULL, NULL, NULL);
    const double duration = (double)n / SERCE_ASR_SR;
    buf_t out = {0};
    int bad = 0;
    const char *mime = "text/plain; charset=utf-8";
    if (f == 0 || f == 4) {
        cJSON *j = cJSON_CreateObject();
        if (f == 4) {
            cJSON_AddStringToObject(j, "task", "transcribe");
            cJSON_AddStringToObject(j, "language", serce_asr_bilingual(o->asr) ? "multilingual" : "turkish");
            cJSON_AddNumberToObject(j, "duration", duration);
        }
        cJSON_AddStringToObject(j, "text", text);
        if (f == 4) {
            cJSON *segs = cJSON_AddArrayToObject(j, "segments");
            for (long i = 0, id = 0; i < np; i++) {
                if (!*p[i].text) continue;
                cJSON *sg = cJSON_CreateObject();
                cJSON_AddNumberToObject(sg, "id", (double)id++);
                cJSON_AddNumberToObject(sg, "start", (double)p[i].start / SERCE_ASR_SR);
                cJSON_AddNumberToObject(sg, "end", (double)p[i].end / SERCE_ASR_SR);
                cJSON_AddStringToObject(sg, "text", p[i].text);
                cJSON_AddItemToArray(segs, sg);
            }
        } else {
            cJSON *u = cJSON_AddObjectToObject(j, "usage");
            cJSON_AddStringToObject(u, "type", "duration");
            cJSON_AddNumberToObject(u, "seconds", ceil(duration));
        }
        char *js = cJSON_PrintUnformatted(j);
        cJSON_Delete(j);
        bad = !js || buf_puts(&out, js);
        free(js);
        mime = "application/json";
    } else if (f == 1) {
        bad = buf_puts(&out, text) || buf_puts(&out, "\n");
    } else { /* one cue per recognized piece */
        const char sep = f == 2 ? ',' : '.';
        bad = f == 3 && buf_puts(&out, "WEBVTT\n\n");
        for (long i = 0, id = 1; i < np && !bad; i++) {
            if (!*p[i].text) continue;
            char a[32], b[32], num[24];
            timestamp(a, sizeof a, (double)p[i].start / SERCE_ASR_SR, sep);
            timestamp(b, sizeof b, (double)p[i].end / SERCE_ASR_SR, sep);
            snprintf(num, sizeof num, "%ld\n", id++);
            bad = (f == 2 && buf_puts(&out, num)) || buf_puts(&out, a) || buf_puts(&out, " --> ") || buf_puts(&out, b) ||
                  buf_puts(&out, "\n") || buf_puts(&out, p[i].text) || buf_puts(&out, "\n\n");
        }
        if (f == 3) mime = "text/vtt; charset=utf-8";
    }
    free(text), serce_asr_pieces_free(p, np);
    if (bad || buf_add(&out, "", 1)) return free(out.data), send_error(c, 500, "Out of memory.", NULL, NULL, NULL);
    struct MHD_Response *r = MHD_create_response_from_buffer(out.len - 1, out.data, MHD_RESPMEM_MUST_FREE);
    if (!r) return free(out.data), MHD_NO;
    MHD_add_response_header(r, "Content-Type", mime);
    return respond(c, 200, r);
}

static const struct { const char *path, *method; } ROUTES[] = {
    {"/v1/audio/speech", "POST"}, {"/v1/models", "GET"},         {"/v1/audio/voices", "GET"},
    {"/health", "GET"},           {"/v1/audio/transcriptions", "POST"}};
#define N_ROUTES (int)(sizeof ROUTES / sizeof *ROUTES)
#define TRANSCRIBE 4

static int route_of(const char *url) {
    int i = 0;
    while (i < N_ROUTES && strcmp(url, ROUTES[i].path)) i++;
    return i;
}

/* OPTIONS: the path's methods, plus the preflight answer when CORS is on. Without --cors, browsers still refuse. */
static mhd_result options(struct MHD_Connection *c, const char *url) {
    const int i = route_of(url);
    if (i == N_ROUTES && !cors_origin) return send_error(c, 404, "Unknown path.", NULL, NULL, NULL);
    struct MHD_Response *r = MHD_create_response_from_buffer(0, "", MHD_RESPMEM_PERSISTENT);
    if (!r) return MHD_NO;
    if (i < N_ROUTES) MHD_add_response_header(r, "Allow", strcmp(ROUTES[i].method, "GET") ? "POST, OPTIONS" : "GET, OPTIONS");
    if (cors_origin) {
        MHD_add_response_header(r, "Access-Control-Allow-Methods", "GET, POST");
        /* echoed, as '*' does not cover Authorization and the OpenAI SDK adds headers of its own */
        const char *want = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "Access-Control-Request-Headers");
        if (want) MHD_add_response_header(r, "Access-Control-Allow-Headers", want);
        MHD_add_response_header(r, "Access-Control-Max-Age", "600");
    }
    return respond(c, 204, r);
}

static mhd_result route(struct MHD_Connection *c, const serce_server_opts *o, const char *url, const char *method,
                        request_t *rq) {
    const int i = route_of(url);
    if (i == N_ROUTES) return send_error(c, 404, "Unknown path.", NULL, NULL, NULL);
    if (strcmp(method, ROUTES[i].method)) return send_error(c, 405, "Method not allowed.", NULL, "Allow", ROUTES[i].method);
    if (i == 0) return speech(c, o, rq);
    if (i == TRANSCRIBE) return transcriptions(c, o, rq);
    cJSON *j = cJSON_CreateObject();
    if (i == 1) {
        cJSON_AddStringToObject(j, "object", "list");
        cJSON *m = cJSON_CreateObject();
        cJSON_AddStringToObject(m, "id", serce_bilingual(o->engine->model) ? MODEL_ID : MODEL_ID "-tr");
        cJSON_AddStringToObject(m, "object", "model");
        cJSON_AddNumberToObject(m, "created", (double)o->created);
        cJSON_AddStringToObject(m, "owned_by", "serce");
        cJSON *list = cJSON_AddArrayToObject(j, "data");
        cJSON_AddItemToArray(list, m);
        if (o->asr) {
            cJSON *a = cJSON_Duplicate(m, 1);
            cJSON_ReplaceItemInObject(a, "id", cJSON_CreateString(MODEL_ID "-asr"));
            cJSON_AddItemToArray(list, a);
        }
    } else if (i == 2) {
        cJSON *list = cJSON_AddArrayToObject(j, "voices");
        for (size_t k = 0; k < o->engine->n_voices; k++) {
            cJSON *v = cJSON_CreateObject();
            cJSON_AddStringToObject(v, "id", o->engine->voices[k].name);
            cJSON_AddStringToObject(v, "name", o->engine->voices[k].name);
            cJSON_AddItemToArray(list, v);
        }
        cJSON_AddStringToObject(j, "default_voice", "default");
    } else {
        cJSON_AddStringToObject(j, "status", "ok");
    }
    return send_json(c, 200, j, NULL, NULL);
}

static mhd_result handle(void *cls, struct MHD_Connection *c, const char *url, const char *method, const char *version,
                         const char *data, size_t *size, void **con_cls) {
    (void)version;
    const serce_server_opts *o = cls;
    request_t *rq = *con_cls;
    if (!rq) { /* headers arrived; the body (if any) comes in the next calls */
        if (!(rq = calloc(1, sizeof *rq))) return MHD_NO;
        *con_cls = rq;
        if (!strcmp(method, "OPTIONS")) return options(c, url);
        if (o->api_key && strncmp(url, "/v1/", 4) == 0 && !authorized(c, o->api_key))
            return send_error(c, 401, "Missing or invalid API key. Send it as 'Authorization: Bearer <key>'.", NULL,
                              "WWW-Authenticate", "Bearer");
        const int upload = route_of(url) == TRANSCRIBE && !strcmp(method, "POST");
        const char *len = MHD_lookup_connection_value(c, MHD_HEADER_KIND, MHD_HTTP_HEADER_CONTENT_LENGTH);
        if (len && strtoull(len, NULL, 10) > (upload ? MAX_UPLOAD + 64 * 1024 : MAX_BODY))
            return send_error(c, 413, "Request body is too large.", NULL, NULL, NULL);
        if (upload) rq->pp = MHD_create_post_processor(c, 64 * 1024, post_field, rq); /* NULL: not a form */
        return MHD_YES;
    }
    if (*size && rq->pp) {
        if (!rq->too_big && !rq->bad_form && MHD_post_process(rq->pp, data, *size) != MHD_YES) rq->bad_form = 1;
        *size = 0;
        return MHD_YES;
    }
    if (*size) {
        if (rq->too_big || rq->body.len + *size > MAX_BODY) rq->too_big = 1;
        else if (!rq->oom && buf_add(&rq->body, data, *size)) rq->oom = 1;
        *size = 0;
        return MHD_YES;
    }
    return route(c, o, url, method, rq);
}

static void completed(void *cls, struct MHD_Connection *c, void **con_cls, enum MHD_RequestTerminationCode why) {
    (void)cls, (void)c, (void)why;
    request_t *rq = *con_cls;
    if (rq && rq->pp) MHD_destroy_post_processor(rq->pp);
    if (rq) free(rq->body.data), free(rq->file.data), free(rq);
    *con_cls = NULL;
}

int serce_serve(const serce_server_opts *o) {
    cors_origin = o->cors;
    char port[16];
    snprintf(port, sizeof port, "%d", o->port);
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_flags = AI_PASSIVE | AI_NUMERICSERV};
    struct addrinfo *ai;
    const int gai = getaddrinfo(o->host, port, &hints, &ai);
    if (gai) return fprintf(stderr, "cannot resolve %s: %s\n", o->host, gai_strerror(gai)), 1;
    /* SIGINT/SIGTERM are taken by sigwait below; blocked before the server threads start so they inherit it. */
    sigset_t stop;
    sigemptyset(&stop);
    sigaddset(&stop, SIGINT);
    sigaddset(&stop, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &stop, NULL);
    signal(SIGPIPE, SIG_IGN);
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    sem_init(&synth_slots, 0, cores > 0 ? (unsigned)cores : 1);
    unsigned flags = MHD_USE_THREAD_PER_CONNECTION | MHD_USE_INTERNAL_POLLING_THREAD | MHD_USE_ERROR_LOG;
    if (ai->ai_family == AF_INET6) flags |= MHD_USE_IPv6;
    struct MHD_Daemon *d = MHD_start_daemon(flags, (uint16_t)o->port, NULL, NULL, handle, (void *)o, MHD_OPTION_SOCK_ADDR,
                                            ai->ai_addr, MHD_OPTION_NOTIFY_COMPLETED, completed, NULL,
                                            MHD_OPTION_CONNECTION_TIMEOUT, 60u, MHD_OPTION_CONNECTION_LIMIT, 64u, MHD_OPTION_END);
    freeaddrinfo(ai);
    if (!d) return sem_destroy(&synth_slots), fprintf(stderr, "cannot listen on %s:%d\n", o->host, o->port), 1;
    fprintf(stderr, "Serving http://%s:%d (POST /v1/audio/speech%s)%s. Voices:", o->host, o->port,
            o->asr ? ", /v1/audio/transcriptions" : "", o->api_key ? ", API key required" : "");
    for (size_t i = 0; i < o->engine->n_voices; i++) fprintf(stderr, "%s %s", i ? "," : "", o->engine->voices[i].name);
    fputc('\n', stderr);
    int sig;
    sigwait(&stop, &sig);
    fprintf(stderr, "stopping\n");
    MHD_stop_daemon(d);
    sem_destroy(&synth_slots);
    return 0;
}

#else

int serce_serve(const serce_server_opts *o) {
    (void)o;
    fprintf(stderr, "built without libmicrohttpd: install libmicrohttpd-dev and rebuild to serve\n");
    return 1;
}

#endif
