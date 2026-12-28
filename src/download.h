/* Direct model download from Hugging Face (using curl via fork/execvp, no shell interpolation). */
#ifndef SERCE_DOWNLOAD_H
#define SERCE_DOWNLOAD_H

#include <stddef.h>

#define SERCE_DEFAULT_REPO "aliemresenel/serce"
#define SERCE_DEFAULT_HF_BASE "https://huggingface.co"

/* Writes the default model directory ($SERCE_MODEL_DIR, else $XDG_CACHE_HOME/serce/models,
 * else $HOME/.cache/serce/models, else ./models) into buf. Returns buf on success, NULL if too small. */
char *serce_default_model_dir(char *buf, size_t len);

/* Returns the configured Hugging Face repo ($SERCE_HF_REPO, else SERCE_DEFAULT_REPO). */
const char *serce_default_hf_repo(void);

/* Model paths relative to the model directory; voices sit next to them. */
#define SERCE_FAST_WEIGHTS "tr/serce-tr.weights"
#define SERCE_QUANT_WEIGHTS "serce-q.weights"
#define SERCE_FAST_QUANT_WEIGHTS "tr/serce-tr-q.weights"
#define SERCE_ASR_QUANT_WEIGHTS "serce-asr-q.weights"

/* Downloads manifest.json and its listed files (tts + voices, or fast when fast != 0, quantized groups when quant != 0,
 * plus asr / asr_quant when include_asr != 0) from <base>/<repo>/resolve/main/ into dir. Skips existing non-empty files
 * unless force != 0. Returns 0 on success, -1 on failure with a message in err. */
int serce_download_models(const char *repo, const char *dir, int fast, int quant, int include_asr, int force, char *err,
                          size_t errlen);

/* Downloads a single validated relative file from the repo into <dir>/<rel> if missing or force != 0. */
int serce_download_file(const char *repo, const char *dir, const char *rel, int force, char *err, size_t errlen);

#endif
