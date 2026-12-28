/* serce: bilingual Turkish-English text-to-speech (speak aloud or write audio), speech recognition (files or live
 * microphone), OpenAI-compatible HTTP server, and direct Hugging Face model download. */
#include <fcntl.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "app.h"
#include "download.h"
#include "encode.h"

static const char USAGE[] =
    "Usage: serce say [TEXT...] [-f FILE] [-o OUT] [-v VOICE] [-s SPEED] [options]\n"
    "         Speaks TEXT (else FILE, else standard input) on the sound card, or writes it to OUT:\n"
    "         .wav .mp3 .opus/.ogg .flac .aac .pcm by extension, or -F FORMAT; '-' is standard output.\n"
    "       serce transcribe FILE... [-a ASR]\n"
    "         Writes what is said in each audio file (WAV, FLAC, MP3, Ogg...) as a line of text.\n"
    "       serce listen [-a ASR] [-f FILE]\n"
    "         Listens on the microphone and writes each sentence as soon as it is said, until Ctrl-C;\n"
    "         on a terminal it shows the sentence so far while you speak. -f FILE: the same, on a file.\n"
    "       serce serve [--host HOST] [--port PORT] [--cors ORIGIN] [options]\n"
    "         OpenAI-compatible API on http://127.0.0.1:8880: POST /v1/audio/speech, GET /v1/models,\n"
    "         /v1/audio/voices, /health, and POST /v1/audio/transcriptions when recognizer weights\n"
    "         are found. With SERCE_API_KEY set, /v1/* needs 'Authorization: Bearer <key>'.\n"
    "         --cors lets web pages from ORIGIN (http://localhost:3000, or '*' for any) call it.\n"
    "       serce voices [options]\n"
    "       serce download [--repo OWNER/REPO] [--dir DIR] [--fast] [--quant] [--no-asr] [--force]\n"
    "         Downloads model files from Hugging Face (default: " SERCE_DEFAULT_REPO ").\n"
    "Options:\n"
    "      --fast           the fast Turkish-only model instead of the bilingual one (over 10x faster, own voices)\n"
    "      --quant          use compact mixed-precision SERCEW02 models (auto-downloads them when no -m/-a is given,\n"
    "                       or quantizes an explicit FP32 file on load)\n"
    "  -m, --model FILE     TTS weights ($SERCE_MODEL, else searches ./models, ., $SERCE_MODEL_DIR,\n"
    "                       ~/.cache/serce/models; auto-downloads from Hugging Face if missing)\n"
    "  -a, --asr FILE       ASR weights ($SERCE_ASR, else serce-asr.weights next to model or in cache)\n"
    "  -d, --voices DIR     voice files, <name>.bin made by clone_voice.py (default: voices/ next to weights)\n"
    "  -v, --voice NAME     a voice name or a voice file (default: default)\n"
    "  -s, --speed X        0.25 to 4 (default 1)\n"
    "  -F, --format FMT     pcm, wav, mp3, opus, aac, flac\n"
    "      --max-chars N    characters per synthesized chunk (default 140)\n"
    "      --seed N         fixed noise seed, for repeatable output\n"
    "      --pitch-temp X   pitch variation, 0 to 2 (default 0.75 for bilingual weights)\n"
    "      --rhythm-temp X  rhythm variation, 0 to 2 (default 0.6 for bilingual weights)\n"
    "      --steady-switches  reduce pitch and timing variation around language switches\n"
    "      --word-gap-ms N  minimum duration of a space between words, 0 to 100 ms\n"
    "      --repo ID        Hugging Face repo id for download ($SERCE_HF_REPO)\n"
    "      --dir DIR        target directory for download ($SERCE_MODEL_DIR)\n"
    "      --no-asr         skip downloading serce-asr.weights\n"
    "      --force          re-download files even if they already exist\n";

typedef struct {
    const char *model, *voices, *voice, *file, *out, *format, *host, *asr, *repo, *dir, *cors;
    double speed, pitch_temp, rhythm_temp; /* temperatures: negative = model default */
    int port, seeded, steady_switches, word_gap_ms, no_asr, force, fast, quant;
    size_t max_chars;
    uint64_t seed;
} opts;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

static char *read_all(FILE *f, int *io_err) {
    size_t len = 0, cap = 4096;
    char *s = malloc(cap);
    *io_err = 0;
    for (size_t k; s && (k = fread(s + len, 1, cap - len - 1, f)) > 0;) {
        len += k;
        if (len + 1 == cap) {
            char *g = realloc(s, cap *= 2);
            if (!g) free(s);
            s = g;
        }
    }
    if (s && ferror(f)) {
        free(s);
        *io_err = 1;
        return NULL;
    }
    if (s) s[len] = 0;
    return s;
}

static const char *format_for(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot || strchr(dot, '/')) return "wav";
    static const char *map[][2] = {{".wav", "wav"},   {".mp3", "mp3"}, {".opus", "opus"}, {".ogg", "opus"},
                                   {".flac", "flac"}, {".aac", "aac"}, {".pcm", "pcm"},   {".raw", "pcm"}};
    for (size_t i = 0; i < sizeof map / sizeof *map; i++)
        if (!strcasecmp(dot, map[i][0])) return map[i][1];
    return NULL;
}

static int file_write(void *ctx, const void *p, size_t n) { return fwrite(p, 1, n, ctx) == n ? 0 : -1; }

static int auto_download_allowed(void) {
    const char *env = getenv("SERCE_NO_AUTO_DOWNLOAD");
    return !(env && (!strcmp(env, "1") || !strcasecmp(env, "true")));
}

/* name: the weights' path inside a model directory. */
static int find_existing_tts(const char *name, char *buf, size_t len) {
    const char *env_dir = getenv("SERCE_MODEL_DIR");
    if (env_dir && *env_dir) {
        snprintf(buf, len, "%s/%s", env_dir, name);
        if (access(buf, R_OK) == 0) return 1;
    }
    snprintf(buf, len, "models/%s", name);
    if (access(buf, R_OK) == 0) return 1;
    snprintf(buf, len, "%s", name);
    if (access(buf, R_OK) == 0) return 1;
    char dir[4000];
    if (serce_default_model_dir(dir, sizeof dir) && strlen(dir) + strlen(name) + 2 <= len) {
        snprintf(buf, len, "%s/%s", dir, name);
        if (access(buf, R_OK) == 0) return 1;
    }
    return 0;
}

static int find_existing_asr(const char *model_hint, const char *asr_name, char *buf, size_t len) {
    if (model_hint && *model_hint) {
        const char *slash = strrchr(model_hint, '/');
        snprintf(buf, len, "%.*s%s", slash ? (int)(slash - model_hint + 1) : 0, model_hint, asr_name);
        if (access(buf, R_OK) == 0) return 1;
    }
    const char *env_dir = getenv("SERCE_MODEL_DIR");
    if (env_dir && *env_dir) {
        snprintf(buf, len, "%s/%s", env_dir, asr_name);
        if (access(buf, R_OK) == 0) return 1;
    }
    snprintf(buf, len, "models/%s", asr_name);
    if (access(buf, R_OK) == 0) return 1;
    snprintf(buf, len, "%s", asr_name);
    if (access(buf, R_OK) == 0) return 1;
    char dir[4000];
    if (serce_default_model_dir(dir, sizeof dir)) {
        const size_t dl = strlen(dir), al = strlen(asr_name);
        if (dl + al + 2 <= len) {
            memcpy(buf, dir, dl);
            buf[dl] = '/';
            memcpy(buf + dl + 1, asr_name, al + 1);
            if (access(buf, R_OK) == 0) return 1;
        }
    }
    return 0;
}

static int say(const serce_engine *e, const opts *o, const char *text) {
    serce_voice own = {0};
    const serce_voice *v = serce_voice_find(e, o->voice);
    if (!v && (own.emb = serce_voice_load(o->voice, &own.n_ref))) v = &own; /* freed at exit */
    if (!v) {
        fprintf(stderr, "unknown voice '%s' (not a voice name or a voice file). Voices:", o->voice);
        for (size_t i = 0; i < e->n_voices; i++) fprintf(stderr, "%s %s", i ? "," : "", e->voices[i].name);
        return fputc('\n', stderr), 1;
    }
    const char *fmt = o->format ? o->format : o->out ? format_for(o->out) : NULL;
    if (o->out && (!fmt || serce_format_available(fmt) != 1))
        return fprintf(stderr, "cannot write %s: format %s %s\n", o->out, fmt ? fmt : "unknown",
                       fmt && serce_format_available(fmt) == 0 ? "is not in this build" : "(use -F)"),
               1;
    uint64_t rng = o->seeded ? o->seed : (uint64_t)time(NULL) ^ (uint64_t)getpid() << 32;
    serce_speech sp;
    if (!serce_speech_start(&sp, e->model, v->emb, v->n_ref, text, o->speed, o->max_chars, &rng))
        return fprintf(stderr, "nothing to speak\n"), 1;

    FILE *f = NULL;
    serce_player *player = NULL;
    serce_encoder *enc = NULL;
    char err[256];
    if (!o->out) {
        if (!(player = serce_play_open(err, sizeof err))) return serce_speech_end(&sp), fprintf(stderr, "%s\n", err), 1;
    } else {
        f = strcmp(o->out, "-") ? fopen(o->out, "wb") : stdout;
        struct stat st;
        const int seekable = f && fstat(fileno(f), &st) == 0 && S_ISREG(st.st_mode) &&
                             !(fcntl(fileno(f), F_GETFL) & O_APPEND) && ftello(f) == 0;
        if (!f || !(enc = serce_encoder_open(fmt, (serce_sink){file_write, f, seekable ? f : NULL}))) {
            fprintf(stderr, "cannot write %s\n", o->out);
            if (f && f != stdout) fclose(f);
            return serce_speech_end(&sp), 1;
        }
    }
    int rc = 0, got;
    float *pcm;
    size_t n;
    double synth = 0, t0 = now();
    while ((got = serce_speech_next(&sp, &pcm, &n)) > 0) {
        synth += now() - t0;
        if (player) rc = serce_play_push(player, pcm, n);
        else rc = serce_encoder_write(enc, pcm, n), free(pcm);
        if (rc) break;
        t0 = now();
    }
    if (got < 0) fprintf(stderr, "synthesis failed\n"), rc = -1;
    if (player && serce_play_close(player)) fprintf(stderr, "playback failed\n"), rc = -1;
    if (enc && serce_encoder_close(enc, rc == 0)) rc = -1;
    if (f && (f == stdout ? fflush(f) || ferror(f) : fclose(f))) rc = -1;
    if (f && rc) fprintf(stderr, "writing %s failed\n", o->out);
    if (f && f != stdout && !rc)
        fprintf(stderr, "%s: %.2f s of audio, synthesized in %.2f s (%.1fx real time)\n", o->out,
                (double)sp.samples / SERCE_SR, synth, synth > 0.0 ? (double)sp.samples / SERCE_SR / synth : 0.0);
    serce_speech_end(&sp);
    return rc ? 1 : 0;
}

static int transcribe(const serce_asr *a, char **files, int n) {
    int rc = 0;
    for (int i = 0; i < n; i++) {
        char err[512];
        float *pcm;
        size_t len;
        if (serce_audio_read(files[i], NULL, 0, SERCE_FILE_SECONDS, &pcm, &len, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            rc = 1;
            continue;
        }
        const double t0 = now();
        serce_asr_piece *pieces = NULL;
        const long np = serce_asr_transcribe(a, pcm, len, &pieces);
        char *text = np > 0 ? serce_asr_join(pieces, np) : NULL;
        const double took = now() - t0;
        if (!text) {
            fprintf(stderr, "%s: recognition failed\n", files[i]);
            rc = 1;
        } else if ((n > 1 && printf("%s: ", files[i]) < 0) || puts(text) < 0 || fflush(stdout)) {
            rc = 1;
        } else {
            fprintf(stderr, "%s: %.2f s of audio, recognized in %.2f s (%.0fx real time)\n", files[i],
                    (double)len / SERCE_ASR_SR, took, took > 0.0 ? (double)len / SERCE_ASR_SR / took : 0.0);
        }
        free(text), serce_asr_pieces_free(pieces, np > 0 ? np : 0), free(pcm);
    }
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) return fputs(USAGE, argc < 2 ? stderr : stdout), argc < 2;
    const char *cmd = argv[1];
    if (strcmp(cmd, "say") && strcmp(cmd, "serve") && strcmp(cmd, "voices") && strcmp(cmd, "transcribe") &&
        strcmp(cmd, "listen") && strcmp(cmd, "download"))
        return fprintf(stderr, "unknown command '%s'\n\n%s", cmd, USAGE), 2;
    opts o = {.voice = "default", .host = "127.0.0.1", .speed = 1.0, .pitch_temp = -1, .rhythm_temp = -1,
              .port = 8880, .max_chars = SERCE_MAX_CHARS};
    enum { O_HOST = 256, O_PORT, O_MAX, O_SEED, O_PTEMP, O_RTEMP, O_STEADY, O_WORD_GAP, O_REPO, O_DIR, O_NO_ASR, O_FORCE, O_CORS, O_FAST, O_QUANT };
    static const struct option longs[] = {
        {"model", 1, 0, 'm'}, {"voices", 1, 0, 'd'},     {"voice", 1, 0, 'v'},   {"file", 1, 0, 'f'}, {"asr", 1, 0, 'a'},
        {"out", 1, 0, 'o'},   {"format", 1, 0, 'F'},     {"speed", 1, 0, 's'},   {"host", 1, 0, O_HOST},
        {"port", 1, 0, O_PORT}, {"max-chars", 1, 0, O_MAX}, {"seed", 1, 0, O_SEED}, {"help", 0, 0, 'h'},
        {"pitch-temp", 1, 0, O_PTEMP}, {"rhythm-temp", 1, 0, O_RTEMP}, {"steady-switches", 0, 0, O_STEADY},
        {"word-gap-ms", 1, 0, O_WORD_GAP}, {"repo", 1, 0, O_REPO}, {"dir", 1, 0, O_DIR},
        {"no-asr", 0, 0, O_NO_ASR}, {"force", 0, 0, O_FORCE}, {"cors", 1, 0, O_CORS}, {"fast", 0, 0, O_FAST}, {"quant", 0, 0, O_QUANT}, {0, 0, 0, 0}};
    char *end;
    long num;
    for (int c; (c = getopt_long(argc - 1, argv + 1, "m:d:v:f:o:F:s:ha:", longs, NULL)) != -1;) {
        switch (c) {
        case 'm': o.model = optarg; break;
        case 'a': o.asr = optarg; break;
        case 'd': o.voices = optarg; break;
        case 'v': o.voice = optarg; break;
        case 'f': o.file = optarg; break;
        case 'o': o.out = optarg; break;
        case 'F': o.format = optarg; break;
        case 's': o.speed = strtod(optarg, &end); if (end == optarg || *end || !(o.speed >= 0.25 && o.speed <= 4)) return fprintf(stderr, "--speed: 0.25 to 4\n"), 2; break;
        case O_HOST: o.host = optarg; break;
        case O_CORS: { /* browsers compare origins exactly, so a path or trailing slash would never match */
            const char *host = strstr(optarg, "://");
            if (strcmp(optarg, "*") && (!host || !host[3] || strpbrk(host + 3, "/, \r\n")))
                return fprintf(stderr, "--cors: '*' or one origin like http://localhost:3000 (no path or trailing slash)\n"), 2;
            o.cors = optarg;
            break;
        }
        case O_PORT: num = strtol(optarg, &end, 10); if (end == optarg || *end || num < 1 || num > 65535) return fprintf(stderr, "--port: 1 to 65535\n"), 2; o.port = (int)num; break;
        case O_MAX: num = strtol(optarg, &end, 10); if (end == optarg || *end || num < 10 || num > 1000) return fprintf(stderr, "--max-chars: 10 to 1000\n"), 2; o.max_chars = (size_t)num; break;
        case O_SEED: if (*optarg < '0' || *optarg > '9') return fprintf(stderr, "--seed: a number\n"), 2; o.seed = strtoull(optarg, &end, 10), o.seeded = 1; if (end == optarg || *end) return fprintf(stderr, "--seed: a number\n"), 2; break;
        case O_RTEMP: o.rhythm_temp = strtod(optarg, &end); if (end == optarg || *end || !(o.rhythm_temp >= 0 && o.rhythm_temp <= 2)) return fprintf(stderr, "--rhythm-temp: 0 to 2\n"), 2; break;
        case O_STEADY: o.steady_switches = 1; break;
        case O_WORD_GAP:
            num = strtol(optarg, &end, 10);
            if (end == optarg || *end || num < 0 || num > 100) return fprintf(stderr, "--word-gap-ms: 0 to 100\n"), 2;
            o.word_gap_ms = (int)num;
            break;
        case O_PTEMP: o.pitch_temp = strtod(optarg, &end); if (end == optarg || *end || !(o.pitch_temp >= 0 && o.pitch_temp <= 2)) return fprintf(stderr, "--pitch-temp: 0 to 2\n"), 2; break;
        case O_REPO: o.repo = optarg; break;
        case O_DIR: o.dir = optarg; break;
        case O_NO_ASR: o.no_asr = 1; break;
        case O_FORCE: o.force = 1; break;
        case O_FAST: o.fast = 1; break;
        case O_QUANT: o.quant = 1; break;
        case 'h': return fputs(USAGE, stdout), 0;
        default: return fputs(USAGE, stderr), 2;
        }
    }
    if (o.fast && o.model) return fprintf(stderr, "give --fast or -m FILE, not both\n"), 2;
    if (o.quant) setenv("SERCE_QUANT", "1", 1);
    int first_arg = optind + 1;
    if (strcmp(cmd, "say") && strcmp(cmd, "transcribe") && first_arg < argc) return fprintf(stderr, "%s takes no arguments\n", cmd), 2;

    char err[512], model_buf[4096], asr_buf[4096], dir_buf[4000];
    if (!strcmp(cmd, "download")) {
        const char *repo = o.repo ? o.repo : serce_default_hf_repo();
        const char *dir = o.dir ? o.dir : serce_default_model_dir(dir_buf, sizeof dir_buf);
        if (!dir) return fprintf(stderr, "cannot determine model directory\n"), 1;
        if (serce_download_models(repo, dir, o.fast, o.quant, !o.no_asr, o.force, err, sizeof err) != 0)
            return fprintf(stderr, "download failed: %s\n", err), 1;
        fprintf(stderr, "Models ready in %s\n", dir);
        return 0;
    }

    if (!strcmp(cmd, "transcribe") || !strcmp(cmd, "listen")) {
        if (!strcmp(cmd, "transcribe") && first_arg >= argc) return fprintf(stderr, "transcribe: give audio files\n"), 2;
        const char *env_asr = getenv("SERCE_ASR");
        const char *asr_name = o.quant ? SERCE_ASR_QUANT_WEIGHTS : "serce-asr.weights";
        const char *asr_path = o.asr ? o.asr : (env_asr && *env_asr ? env_asr : NULL);
        if (!asr_path) {
            if (!find_existing_asr(o.model, asr_name, asr_buf, sizeof asr_buf)) {
                if (!auto_download_allowed() || !serce_default_model_dir(dir_buf, sizeof dir_buf))
                    return fprintf(stderr, "ASR weights not found; run 'serce download%s' or pass -a FILE\n",
                                   o.quant ? " --quant" : ""),
                           1;
                fprintf(stderr, "Model not found locally; downloading from %s into %s...\n", serce_default_hf_repo(), dir_buf);
                if (serce_download_models(serce_default_hf_repo(), dir_buf, o.fast, o.quant, 1, 0, err, sizeof err) != 0)
                    return fprintf(stderr, "download failed: %s\n", err), 1;
                snprintf(asr_buf, sizeof asr_buf, "%s/%s", dir_buf, asr_name);
            }
            asr_path = asr_buf;
        }
        serce_asr *a = serce_asr_load(asr_path, err, sizeof err);
        if (!a) return fprintf(stderr, "%s\n", err), 1;
        const int rc = !strcmp(cmd, "listen") ? serce_listen(a, o.file, stdout) : transcribe(a, argv + first_arg, argc - first_arg);
        serce_asr_free(a);
        return rc;
    }

    if (o.format && serce_format_available(o.format) < 0) return fprintf(stderr, "unknown format '%s'\n", o.format), 2;

    char *text = NULL;
    if (!strcmp(cmd, "say")) {
        int io_err = 0;
        const char *src = NULL;
        if (o.file && first_arg < argc) return fprintf(stderr, "give text or -f FILE, not both\n"), 2;
        if (first_arg < argc) {
            size_t len = 1;
            for (int i = first_arg; i < argc; i++) len += strlen(argv[i]) + 1;
            text = calloc(1, len);
            for (int i = first_arg; text && i < argc; i++) strcat(strcat(text, argv[i]), i + 1 < argc ? " " : "");
        } else if (o.file && strcmp(o.file, "-")) {
            src = o.file;
            FILE *f = fopen(o.file, "rb");
            if (!f) return fprintf(stderr, "cannot open %s\n", o.file), 1;
            text = read_all(f, &io_err);
            fclose(f);
        } else {
            if (!o.file && isatty(STDIN_FILENO)) return fputs(USAGE, stderr), 2;
            src = "standard input";
            text = read_all(stdin, &io_err);
        }
        if (!text) return fprintf(stderr, io_err ? "cannot read %s\n" : "out of memory\n", src ? src : ""), 1;
        if (!strncmp(text, "\xEF\xBB\xBF", 3)) memmove(text, text + 3, strlen(text) - 2);
    }

    const char *env_model = getenv("SERCE_MODEL");
    const char *tts_name = o.fast ? (o.quant ? SERCE_FAST_QUANT_WEIGHTS : SERCE_FAST_WEIGHTS)
                                  : (o.quant ? SERCE_QUANT_WEIGHTS : "serce.weights");
    const char *model_path = o.model ? o.model : (!o.fast && env_model && *env_model ? env_model : NULL);
    if (!model_path) {
        if (!find_existing_tts(tts_name, model_buf, sizeof model_buf)) {
            if (!auto_download_allowed() || !serce_default_model_dir(dir_buf, sizeof dir_buf))
                return free(text), fprintf(stderr, "TTS weights not found; run 'serce download%s%s' or pass -m FILE\n",
                                           o.fast ? " --fast" : "", o.quant ? " --quant" : ""),
                       1;
            fprintf(stderr, "Model not found locally; downloading from %s into %s...\n", serce_default_hf_repo(), dir_buf);
            if (serce_download_models(serce_default_hf_repo(), dir_buf, o.fast, o.quant, !strcmp(cmd, "serve"), 0, err,
                                      sizeof err) != 0)
                return free(text), fprintf(stderr, "download failed: %s\n", err), 1;
            snprintf(model_buf, sizeof model_buf, "%s/%s", dir_buf, tts_name);
        }
        model_path = model_buf;
    }

    serce_engine *e = serce_engine_open(model_path, o.voices, err, sizeof err);
    if (!e) return free(text), fprintf(stderr, "%s\n", err), 1;
    if (o.pitch_temp >= 0) serce_set_pitch_temp(e->model, (float)o.pitch_temp);
    if (o.rhythm_temp >= 0) serce_set_rhythm_temp(e->model, (float)o.rhythm_temp);
    if (o.steady_switches && !serce_set_steady_switches(e->model, 1))
        return free(text), serce_engine_close(e), fprintf(stderr, "--steady-switches requires bilingual TTS weights\n"), 2;
    if (o.word_gap_ms && !serce_set_word_gap(e->model, o.word_gap_ms))
        return free(text), serce_engine_close(e), fprintf(stderr, "--word-gap-ms requires bilingual TTS weights\n"), 2;
    int rc = 0;
    if (!strcmp(cmd, "say")) {
        rc = say(e, &o, text);
    } else if (!strcmp(cmd, "voices")) {
        for (size_t i = 0; i < e->n_voices; i++) puts(e->voices[i].name);
    } else {
        struct stat st;
        const char *key = getenv("SERCE_API_KEY");
        const char *env_asr = getenv("SERCE_ASR");
        const char *asr_name = o.quant ? SERCE_ASR_QUANT_WEIGHTS : "serce-asr.weights";
        const char *asr_path = o.asr ? o.asr : (env_asr && *env_asr ? env_asr : NULL);
        if (!asr_path && (find_existing_asr(model_path, asr_name, asr_buf, sizeof asr_buf) ||
                          (o.quant && find_existing_asr(model_path, "serce-asr.weights", asr_buf, sizeof asr_buf))))
            asr_path = asr_buf;
        serce_asr *a = NULL;
        if (asr_path && (o.asr || (env_asr && *env_asr) || access(asr_path, R_OK) == 0) &&
            !(a = serce_asr_load(asr_path, err, sizeof err)))
            return serce_engine_close(e), fprintf(stderr, "%s\n", err), 1;
        serce_server_opts so = {e, o.host, o.port, o.max_chars, stat(model_path, &st) ? 0 : (long)st.st_mtime,
                                key && *key ? key : NULL, a, o.cors};
        rc = serce_serve(&so);
        serce_asr_free(a);
    }
    free(text);
    serce_engine_close(e);
    return rc;
}
