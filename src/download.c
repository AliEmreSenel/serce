/* Direct Hugging Face model downloader using curl via fork/execvp. */
#include "download.h"

#include <cjson/cJSON.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int valid_repo_char(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '.' || c == '_' || c == '-' || c == '/';
}

static int valid_repo(const char *repo) {
    if (!repo || !*repo || strlen(repo) > 128) return 0;
    int slashes = 0;
    const char *slash = NULL;
    for (const char *p = repo; *p; p++) {
        if (!valid_repo_char((unsigned char)*p)) return 0;
        if (*p == '/') slashes++, slash = p;
    }
    if (slashes != 1 || slash == repo || !slash[1]) return 0;
    if (strstr(repo, "..")) return 0;
    return 1;
}

static int valid_rel_path(const char *rel) {
    if (!rel || !*rel || strlen(rel) > 128 || rel[0] == '/') return 0;
    const char *seg = rel;
    for (const char *p = rel;; p++) {
        if (*p == '/' || *p == '\0') {
            const size_t n = (size_t)(p - seg);
            if (n == 0 || (n == 1 && seg[0] == '.') || (n == 2 && seg[0] == '.' && seg[1] == '.')) return 0;
            if (*p == '\0') return 1;
            seg = p + 1;
        } else if (!valid_repo_char((unsigned char)*p)) {
            return 0;
        }
    }
}

static int mkdir_p(const char *path) {
    char tmp[4096];
    const size_t len = strlen(path);
    if (len == 0 || len >= sizeof tmp) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    return mkdir(tmp, 0755) && errno != EEXIST ? -1 : 0;
}

static int mkdir_parent(const char *path) {
    const char *slash = strrchr(path, '/');
    if (!slash) return 0;
    char dir[4096];
    const size_t n = (size_t)(slash - path);
    if (n == 0 || n >= sizeof dir) return n == 0 ? 0 : -1;
    memcpy(dir, path, n);
    dir[n] = '\0';
    return mkdir_p(dir);
}

static int file_nonempty(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

static const char *base_url(void) {
    const char *env = getenv("SERCE_HF_BASE_URL");
    return (env && *env) ? env : SERCE_DEFAULT_HF_BASE;
}

static void join_url(const char *repo, const char *rel, char *out, size_t len) {
    const char *b = base_url();
    size_t bl = strlen(b);
    while (bl > 0 && b[bl - 1] == '/') bl--;
    snprintf(out, len, "%.*s/%s/resolve/main/%s", (int)bl, b, repo, rel);
}

static int run_curl(const char *url, const char *dst, int quiet, char *err, size_t errlen) {
    pid_t pid = fork();
    if (pid < 0) {
        snprintf(err, errlen, "fork failed: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        char *args[] = {
            "curl", "-fL", quiet ? "-sS" : "--progress-bar", "--retry", "2", "-o", (char *)dst, (char *)url, NULL,
        };
        execvp("curl", args);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            snprintf(err, errlen, "waitpid failed: %s", strerror(errno));
            return -1;
        }
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        if (code == 127)
            snprintf(err, errlen, "curl is required for downloading models (install curl or download manually)");
        else
            snprintf(err, errlen, "curl failed (exit %d) fetching %s", code, url);
        return -1;
    }
    return 0;
}

static int fetch_to(const char *repo, const char *dir, const char *rel, int force, int quiet, char *err, size_t errlen) {
    if (!valid_rel_path(rel)) {
        snprintf(err, errlen, "refusing unsafe path in manifest: %s", rel ? rel : "(null)");
        return -1;
    }
    char dest[4096], part[4096], url[4096];
    const int n1 = snprintf(dest, sizeof dest, "%s/%s", dir, rel);
    const int n2 = snprintf(part, sizeof part, "%s.part", dest);
    if (n1 < 0 || (size_t)n1 >= sizeof dest || n2 < 0 || (size_t)n2 >= sizeof part) {
        snprintf(err, errlen, "path too long for %s", rel);
        return -1;
    }
    if (!force && file_nonempty(dest)) return 0;
    if (mkdir_parent(dest)) {
        snprintf(err, errlen, "cannot create directory for %s: %s", dest, strerror(errno));
        return -1;
    }
    join_url(repo, rel, url, sizeof url);
    if (!quiet) fprintf(stderr, "Downloading %s...\n", rel);
    if (run_curl(url, part, quiet, err, errlen) != 0) {
        unlink(part);
        return -1;
    }
    if (!file_nonempty(part)) {
        unlink(part);
        snprintf(err, errlen, "downloaded file is empty: %s", url);
        return -1;
    }
    if (rename(part, dest) != 0) {
        unlink(part);
        snprintf(err, errlen, "cannot move %s into place: %s", dest, strerror(errno));
        return -1;
    }
    return 0;
}

static char *read_file_text(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) return fclose(f), NULL;
    long n = ftell(f);
    if (n < 0 || n > 4 * 1024 * 1024) return fclose(f), NULL;
    rewind(f);
    char *buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) return free(buf), fclose(f), NULL;
    fclose(f);
    buf[n] = '\0';
    if (out_len) *out_len = (size_t)n;
    return buf;
}

static int fetch_group(const cJSON *manifest, const char *group, const char *repo, const char *dir, int force, char *err, size_t errlen) {
    const cJSON *arr = cJSON_GetObjectItemCaseSensitive(manifest, group);
    if (!cJSON_IsArray(arr)) return 0;
    for (const cJSON *item = arr->child; item; item = item->next) {
        if (!cJSON_IsString(item) || !item->valuestring) {
            snprintf(err, errlen, "invalid entry in manifest group '%s'", group);
            return -1;
        }
        if (fetch_to(repo, dir, item->valuestring, force, 0, err, errlen) != 0) return -1;
    }
    return 0;
}

char *serce_default_model_dir(char *buf, size_t len) {
    const char *env = getenv("SERCE_MODEL_DIR");
    int n;
    if (env && *env) {
        n = snprintf(buf, len, "%s", env);
    } else if ((env = getenv("XDG_CACHE_HOME")) && *env) {
        n = snprintf(buf, len, "%s/serce/models", env);
    } else if ((env = getenv("HOME")) && *env) {
        n = snprintf(buf, len, "%s/.cache/serce/models", env);
    } else {
        n = snprintf(buf, len, "models");
    }
    return (n > 0 && (size_t)n < len) ? buf : NULL;
}

const char *serce_default_hf_repo(void) {
    const char *env = getenv("SERCE_HF_REPO");
    return (env && *env) ? env : SERCE_DEFAULT_REPO;
}

int serce_download_file(const char *repo, const char *dir, const char *rel, int force, char *err, size_t errlen) {
    if (!valid_repo(repo)) {
        snprintf(err, errlen, "invalid Hugging Face repo id '%s' (expected owner/name)", repo ? repo : "");
        return -1;
    }
    if (mkdir_p(dir)) {
        snprintf(err, errlen, "cannot create model directory %s: %s", dir, strerror(errno));
        return -1;
    }
    return fetch_to(repo, dir, rel, force, 0, err, errlen);
}

int serce_download_models(const char *repo, const char *dir, int fast, int quant, int include_asr, int force, char *err, size_t errlen) {
    if (!valid_repo(repo)) {
        snprintf(err, errlen, "invalid Hugging Face repo id '%s' (expected owner/name)", repo ? repo : "");
        return -1;
    }
    if (mkdir_p(dir)) {
        snprintf(err, errlen, "cannot create model directory %s: %s", dir, strerror(errno));
        return -1;
    }
    char mpath[4096];
    const int mn = snprintf(mpath, sizeof mpath, "%s/manifest.json", dir);
    if (mn < 0 || (size_t)mn >= sizeof mpath) {
        snprintf(err, errlen, "model directory path is too long");
        return -1;
    }
    if (fetch_to(repo, dir, "manifest.json", 1, 1, err, errlen) != 0) return -1;
    char *text = read_file_text(mpath, NULL);
    if (!text) {
        snprintf(err, errlen, "cannot read %s", mpath);
        return -1;
    }
    cJSON *manifest = cJSON_Parse(text);
    free(text);
    if (!cJSON_IsObject(manifest)) {
        cJSON_Delete(manifest);
        snprintf(err, errlen, "invalid manifest.json from %s", repo);
        return -1;
    }
    const char *tts_group = fast ? (quant ? "fast_quant" : "fast") : (quant ? "tts_quant" : "tts");
    const char *asr_group = quant ? "asr_quant" : "asr";
    if ((fast || quant) && !cJSON_IsArray(cJSON_GetObjectItemCaseSensitive(manifest, tts_group))) {
        cJSON_Delete(manifest);
        snprintf(err, errlen, "%s has no %s model", repo,
                 fast && quant ? "quantized fast" : (fast ? "fast" : "quantized"));
        return -1;
    }
    if (quant && include_asr && !cJSON_IsArray(cJSON_GetObjectItemCaseSensitive(manifest, asr_group))) {
        cJSON_Delete(manifest);
        snprintf(err, errlen, "%s has no quantized ASR model", repo);
        return -1;
    }
    int rc = 0;
    if (fetch_group(manifest, tts_group, repo, dir, force, err, errlen) != 0 ||
        (!fast && fetch_group(manifest, "voices", repo, dir, force, err, errlen) != 0) ||
        (include_asr && fetch_group(manifest, asr_group, repo, dir, force, err, errlen) != 0)) {
        rc = -1;
    }
    cJSON_Delete(manifest);
    return rc;
}
