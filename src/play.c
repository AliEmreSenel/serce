#include "app.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef HAVE_ALSA
#include <alsa/asoundlib.h>
#include <pthread.h>

#define MAX_QUEUED (30 * SERCE_SR) /* synthesis runs far ahead of playback: keep at most 30 s waiting */

typedef struct item {
    float *pcm;
    size_t n;
    struct item *next;
} item;

struct serce_player {
    snd_pcm_t *pcm;
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t cond, space;
    item *head, *tail;
    size_t queued; /* samples waiting */
    int closing, failed;
};

static int play_item(snd_pcm_t *pcm, const item *it) {
    int16_t buf[4096];
    for (size_t i = 0; i < it->n;) {
        const size_t k = it->n - i < 4096 ? it->n - i : 4096;
        serce_to_s16(it->pcm + i, k, buf);
        for (size_t done = 0; done < k;) {
            snd_pcm_sframes_t w = snd_pcm_writei(pcm, buf + done, k - done);
            if (w < 0 && (w = snd_pcm_recover(pcm, (int)w, 1)) < 0) return -1; /* recovers underruns between chunks */
            if (w > 0) done += (size_t)w;
        }
        i += k;
    }
    return 0;
}

static void *run(void *arg) {
    serce_player *p = arg;
    for (;;) {
        pthread_mutex_lock(&p->lock);
        while (!p->head && !p->closing) pthread_cond_wait(&p->cond, &p->lock);
        item *it = p->head;
        if (it && !(p->head = it->next)) p->tail = NULL;
        pthread_mutex_unlock(&p->lock);
        if (!it) return NULL; /* closing and drained */
        const int failed = !p->failed && play_item(p->pcm, it);
        pthread_mutex_lock(&p->lock);
        p->failed |= failed;
        p->queued -= it->n;
        pthread_cond_signal(&p->space);
        pthread_mutex_unlock(&p->lock);
        free(it->pcm), free(it);
    }
}

serce_player *serce_play_open(char *err, size_t errlen) {
    serce_player *p = calloc(1, sizeof *p);
    if (!p) return snprintf(err, errlen, "out of memory"), NULL;
    int rc = snd_pcm_open(&p->pcm, "default", SND_PCM_STREAM_PLAYBACK, 0);
    if (rc >= 0) rc = snd_pcm_set_params(p->pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED, 1, SERCE_SR, 1, 200000);
    if (rc < 0) {
        snprintf(err, errlen, "cannot open the sound device: %s", snd_strerror(rc));
        if (p->pcm) snd_pcm_close(p->pcm);
        free(p);
        return NULL;
    }
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->cond, NULL);
    pthread_cond_init(&p->space, NULL);
    if (pthread_create(&p->thread, NULL, run, p)) {
        snprintf(err, errlen, "cannot start the playback thread");
        pthread_mutex_destroy(&p->lock);
        pthread_cond_destroy(&p->cond);
        pthread_cond_destroy(&p->space);
        snd_pcm_close(p->pcm);
        free(p);
        return NULL;
    }
    return p;
}

int serce_play_push(serce_player *p, float *pcm, size_t n) {
    item *it = malloc(sizeof *it);
    pthread_mutex_lock(&p->lock);
    while (it && !p->failed && p->queued > MAX_QUEUED) pthread_cond_wait(&p->space, &p->lock);
    const int ok = it && !p->failed;
    if (ok) {
        *it = (item){pcm, n, NULL};
        p->queued += n;
        if (p->tail) p->tail->next = it;
        else p->head = it;
        p->tail = it;
        pthread_cond_signal(&p->cond);
    }
    pthread_mutex_unlock(&p->lock);
    if (!ok) free(it), free(pcm);
    return ok ? 0 : -1;
}

int serce_play_close(serce_player *p) {
    pthread_mutex_lock(&p->lock);
    p->closing = 1;
    pthread_cond_signal(&p->cond);
    pthread_mutex_unlock(&p->lock);
    pthread_join(p->thread, NULL);
    if (!p->failed) snd_pcm_drain(p->pcm);
    snd_pcm_close(p->pcm);
    pthread_mutex_destroy(&p->lock);
    pthread_cond_destroy(&p->cond);
    pthread_cond_destroy(&p->space);
    const int rc = p->failed ? -1 : 0;
    free(p);
    return rc;
}

#else

serce_player *serce_play_open(char *err, size_t errlen) {
    snprintf(err, errlen, "built without ALSA: write a file with -o (or -o - | aplay)");
    return NULL;
}
int serce_play_push(serce_player *p, float *pcm, size_t n) { return (void)p, (void)n, free(pcm), -1; }
int serce_play_close(serce_player *p) { return (void)p, -1; }

#endif
