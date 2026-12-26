/* serce listen: the default capture device (or an audio file, as if spoken) through the recognizer's endpointer
 * (serce_listener_new), each utterance written as a line as soon as the speaker pauses; on a terminal the utterance
 * so far is shown on stderr while it is being spoken. Capture runs on its own thread and recognition takes whatever
 * has arrived since, so a slow recognition never makes capture drop audio. */
#include "app.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define BLOCK (SERCE_ASR_SR / 50) /* 20 ms reads */

typedef struct {
    FILE *out;
    int live, failed;
} display_t;

static volatile sig_atomic_t stop;
static void on_signal(int sig) { (void)sig, stop = 1; }

static void on_text(void *ctx, const char *text, int final) {
    display_t *d = ctx;
    if (!final) { /* partial: the last screen-width of characters (UTF-8 code points), redrawn in place */
        struct winsize ws;
        const int cols = ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 1 ? ws.ws_col - 1 : 79;
        const char *p = text + strlen(text);
        for (int k = 0; p > text && k < cols; k++)
            while (--p > text && ((unsigned char)*p & 0xC0) == 0x80) {}
        fprintf(stderr, "\r\033[K%s", p);
        fflush(stderr);
        return;
    }
    if (d->live) fputs("\r\033[K", stderr);
    if (*text && (fprintf(d->out, "%s\n", text) < 0 || fflush(d->out))) d->failed = 1;
}

#ifdef HAVE_ALSA
#include <alsa/asoundlib.h>
#include <pthread.h>

typedef struct {
    snd_pcm_t *pcm;
    pthread_mutex_t lock;
    pthread_cond_t ready;
    float *q; /* captured since the recognizer last took it */
    size_t len, cap;
    int done, failed, oom;
} capture_t;

/* Ctrl-C and SIGTERM: blocked everywhere but in the capture thread, so they interrupt its read (SND_PCM_EINTR) */
static void stop_signals(int how, sigset_t *old) {
    sigset_t sigs;
    sigemptyset(&sigs), sigaddset(&sigs, SIGINT), sigaddset(&sigs, SIGTERM);
    pthread_sigmask(how, &sigs, old);
}

static void *capture_run(void *arg) {
    capture_t *c = arg;
    int16_t s[BLOCK];
    stop_signals(SIG_UNBLOCK, NULL);
    for (int idle = 0; !stop && !c->failed;) {
        /* running: wait at most 0.1 s for audio, so a signal just missed still sees stop; after 5 s without any, read
         * anyway: a stalled device then fails it (-EIO) and is reported */
        const int ready = snd_pcm_state(c->pcm) == SND_PCM_STATE_RUNNING ? snd_pcm_wait(c->pcm, 100) : 1;
        if (ready == -EINTR || (ready == 0 && ++idle < 50)) continue;
        idle = 0;
        snd_pcm_sframes_t k = snd_pcm_readi(c->pcm, s, BLOCK);
        if (k < 0 && (k = snd_pcm_recover(c->pcm, (int)k, 1)) < 0) { /* recover: overruns, signals */
            c->failed = !stop;
            break;
        }
        pthread_mutex_lock(&c->lock);
        if (c->len + (size_t)k > c->cap) {
            const size_t cap = (c->len + (size_t)k) * 2;
            float *g = realloc(c->q, sizeof(float) * cap);
            if (g) c->q = g, c->cap = cap;
            else c->failed = c->oom = 1;
        }
        for (snd_pcm_sframes_t i = 0; !c->failed && i < k; i++) c->q[c->len++] = s[i] / 32768.0f;
        pthread_cond_signal(&c->ready);
        pthread_mutex_unlock(&c->lock);
    }
    pthread_mutex_lock(&c->lock);
    c->done = 1;
    pthread_cond_signal(&c->ready);
    pthread_mutex_unlock(&c->lock);
    return NULL;
}

static int listen_device(serce_listener *L, display_t *d) {
    capture_t c = {0};
    sigset_t old;
    stop_signals(SIG_BLOCK, &old); /* before the open: threads ALSA plugins start inherit the mask */
    int rc = snd_pcm_open(&c.pcm, "default", SND_PCM_STREAM_CAPTURE, SND_PCM_EINTR);
    if (rc >= 0) rc = snd_pcm_set_params(c.pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED, 1, SERCE_ASR_SR, 1, 100000);
    if (rc < 0) {
        fprintf(stderr, "cannot open the microphone: %s\n", snd_strerror(rc));
        if (c.pcm) snd_pcm_close(c.pcm);
        return pthread_sigmask(SIG_SETMASK, &old, NULL), 1;
    }
    pthread_mutex_init(&c.lock, NULL);
    pthread_cond_init(&c.ready, NULL);
    pthread_t th;
    if (pthread_create(&th, NULL, capture_run, &c)) {
        snd_pcm_close(c.pcm);
        pthread_sigmask(SIG_SETMASK, &old, NULL);
        return fprintf(stderr, "cannot start the capture thread\n"), 1;
    }
    if (d->live) fprintf(stderr, "Listening (Ctrl-C to stop)...\n");
    float *spare = NULL; /* the buffer capture gets back while the recognizer works on the other */
    size_t spare_cap = 0;
    int failed = 0;
    for (int done = 0; !done && !failed && !d->failed;) { /* a lost transcript ends it too */
        pthread_mutex_lock(&c.lock);
        while (!c.len && !c.done) pthread_cond_wait(&c.ready, &c.lock);
        done = c.done;
        float *got = c.q;
        const size_t n = c.len, got_cap = c.cap;
        c.q = spare, c.cap = spare_cap, c.len = 0;
        pthread_mutex_unlock(&c.lock);
        failed = n && serce_listener_feed(L, got, n);
        spare = got, spare_cap = got_cap;
    }
    stop = 1;
    pthread_join(th, NULL);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    if (!failed) failed = serce_listener_end(L) != 0; /* Ctrl-C mid-sentence: still write what was said */
    if (failed) fprintf(stderr, "recognition failed\n");
    if (c.failed) fprintf(stderr, c.oom ? "out of memory\n" : "the microphone stopped working\n");
    failed |= c.failed || d->failed;
    free(spare), free(c.q);
    snd_pcm_close(c.pcm);
    pthread_mutex_destroy(&c.lock);
    pthread_cond_destroy(&c.ready);
    return failed;
}

#else

static int listen_device(serce_listener *L, display_t *d) {
    (void)L, (void)d;
    fprintf(stderr, "built without ALSA: install libasound2-dev and rebuild to listen on the microphone\n");
    return 1;
}

#endif

int serce_listen(const serce_asr *a, const char *path, FILE *out) {
    display_t d = {out, !path && isatty(STDERR_FILENO), 0};
    serce_listener *L = serce_listener_new(a, d.live, on_text, &d);
    if (!L) return fprintf(stderr, "out of memory\n"), 1;
    int failed = 0;
    if (path) { /* the file at once: the endpointer cuts it exactly as if it were heard */
        char err[512];
        float *pcm;
        size_t n;
        if (serce_audio_read(path, NULL, 0, SERCE_FILE_SECONDS, &pcm, &n, err, sizeof err)) {
            serce_listener_free(L);
            return fprintf(stderr, "%s\n", err), 1;
        }
        const int rec = serce_listener_feed(L, pcm, n) || serce_listener_end(L);
        if (rec) fprintf(stderr, "recognition failed\n");
        failed = rec || d.failed;
        free(pcm);
    } else {
        struct sigaction sa = {0};
        sa.sa_handler = on_signal; /* the capture thread sees stop */
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
        failed = listen_device(L, &d);
    }
    if (d.failed) fprintf(stderr, "cannot write the transcript\n");
    serce_listener_free(L);
    return failed ? 1 : 0;
}
