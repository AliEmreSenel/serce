# Serçe

A lightweight, CPU-first bilingual **Turkish–English** text-to-speech engine, speech recognizer, and zero-shot voice cloning runtime written in plain C11.

- **Bilingual TTS (`serce.weights`, 12.7 MB / `serce-q.weights`, 7.0 MB)**: Turkish, English, and mid-sentence code-switching at 24 kHz with a Wavehax direct-mel vocoder (2.90M parameters total including the speaker encoder).
- **Fast Turkish TTS (`serce --fast`, 7.6 MB / `tr/serce-tr-q.weights`, 3.9 MB)**: A Turkish-only model that runs over 300× real time (nearly 400× with `--quant`) on one desktop core.
- **Bilingual ASR (`serce-asr.weights`, 20.7 MB / `serce-asr-q.weights`, 4.8 MB)**: Distilled Conformer/transducer speech recognizer (16 kHz, 512-token BPE) for files, live microphone input, and HTTP uploads.
- **Quantized models (`--quant`)**: Mixed-precision `SERCEW02` weights (`serce-q.weights`, `tr/serce-tr-q.weights`, `serce-asr-q.weights`) cut total model size by **2.6×** and run **1.3×–1.7× faster** across AVX2, SSSE3, and SSE2 CPUs (with dedicated ARM64, ARMv7 NEON, and ARMv6 `SMLAD` kernels).
- **Zero-shot Voice Cloning (`clone_voice.py`, 2.98 MB weights)**: Turns a few seconds of clean speech into a 124 KB `.bin` voice file usable directly by the C engine.
- **OpenAI-compatible HTTP server (`serce serve`)**: Drop-in `/v1/audio/speech` and `/v1/audio/transcriptions` endpoints with streaming output.
- **Automatic model download**: Fetches the latest model bundle directly from Hugging Face ([`aliemresenel/serce`](https://huggingface.co/aliemresenel/serce)) on first run.

## Quality & Speed

Held-out v2 benchmarks (defaults: 8 Euler steps, guidance 1.6, sound temp 0.25, rhythm temp 0.6, pitch temp 0.75):

| Benchmark | TTS UTMOS (EN / TR) | ECAPA Similarity | ASR WER / CER |
| --- | ---: | ---: | ---: |
| `speakers-test` (25 speakers) | **3.892** (4.281 / 3.471) | **0.744** | — |
| Antalia (12 clean TR clips) | **3.122** | 0.609 | — |
| RUEG (22 real code-switch clips) | **3.318** | 0.255 | **42.78% / 13.18%** |

ASR held-out FLEURS test WER (native C engine): **23.81% Turkish**, **37.79% English**.

Single-core benchmarks on a Ryzen 5 5600H (9.1 s bilingual paragraph, 8.8 s fast Turkish paragraph, ASR on the 9.1 s clip):

| ISA | Bilingual TTS (FP32 → `--quant`) | Fast Turkish TTS (FP32 → `--quant`) | Bilingual ASR (FP32 → `--quant`) |
| --- | ---: | ---: | ---: |
| AVX2 (GCC) | **10.3× → 14.2×** | **309× → 390×** | **108× → 159×** |
| SSSE3 | **4.0× → 6.6×** | **131× → 202×** | **47× → 81×** |
| SSE2 | **3.9× → 6.0×** | **129× → 184×** | **47× → 70×** |

Quantized (`SERCEW02`) keeps ASR at **5/5 exact match** (`0.0000` avg CER vs FP32) and long-term spectral envelope bias around `0.39–0.56 dB`. You can convert your own `SERCEW01` weights with `scripts/quantize_weights.py`.

## Build from Source

Only `libfftw3-dev` and `libcjson-dev` are required; the other packages enable optional features:

| Package | Feature |
| --- | --- |
| `libfftw3-dev`, `libcjson-dev` | Required core |
| `libmicrohttpd-dev` | `serce serve` HTTP server |
| `libasound2-dev` | Direct speaker playback (`serce say`) and microphone (`serce listen`) |
| `libsndfile1-dev` | Audio file input (`serce transcribe`, `/v1/audio/transcriptions`) |
| `libmp3lame-dev` | MP3 output |
| `libopus-dev`, `libogg-dev` | Opus/Ogg output |
| `libflac-dev` | FLAC output |

Install dependencies and build on Debian / Ubuntu:

```sh
sudo apt install build-essential cmake pkg-config curl libfftw3-dev libcjson-dev \
     libmicrohttpd-dev libasound2-dev libmp3lame-dev libopus-dev libogg-dev libflac-dev libsndfile1-dev

git clone https://github.com/AliEmreSenel/serce.git
cd serce
cmake -B build && cmake --build build -j
(cd build && ctest --output-on-failure)
sudo cmake --install build   # optional: installs serce to /usr/local/bin
```

### Raspberry Pi

Serçe uses plain C11 with no x86 intrinsics and builds cleanly on 64-bit Raspberry Pi OS (ARM64 with NEON):

```sh
sudo apt install build-essential cmake pkg-config curl libfftw3-dev libcjson-dev \
     libmicrohttpd-dev libasound2-dev libmp3lame-dev libopus-dev libogg-dev libflac-dev libsndfile1-dev
git clone https://github.com/AliEmreSenel/serce.git
cd serce
cmake -B build && cmake --build build -j$(nproc)
```

When cross-compiling, pass `-DSERCE_NATIVE=OFF` to disable `-march=native`.

On 32-bit **Raspberry Pi 2/3/4 (ARMv7 with NEON)**, Serçe uses explicit NEON FP32 and INT8/INT6 kernels (if your OS defaults to VFP without NEON, configure with `cmake -B build -DCMAKE_C_FLAGS="-mfpu=neon"`).

On a 32-bit **Pi 1 or Zero (ARMv6l, one core, no NEON)**, use the fast Turkish model (`--fast`). Before the quantized `SMLAD` kernels, optimized FP32 measured ~4 s for 6 s of `--fast` audio and ~2.4 min for 6 s of bilingual audio on a Pi 1 (down from 26 s and 9 min); quantized ARMv6/ARMv7 timings have not been benchmarked on hardware yet.

## Downloading Models

By default, `serce` automatically downloads the latest files listed in `manifest.json` from Hugging Face into `~/.cache/serce/models` on first run (using `curl`).

```sh
serce download                     # download TTS, built-in voices, and ASR (FP32)
serce download --quant             # download compact mixed-precision SERCEW02 models
serce download --fast              # the fast Turkish model instead of the bilingual one, and ASR
serce download --fast --quant      # compact quantized fast Turkish model and ASR
serce download --no-asr            # skip ASR weights
serce download --dir ./models      # custom directory
serce download --force             # re-download existing files
```

Environment variables:

- `SERCE_MODEL_DIR`: override the model cache directory (default: `$XDG_CACHE_HOME/serce/models` or `~/.cache/serce/models`).
- `SERCE_HF_REPO`: override the Hugging Face repository (default: `aliemresenel/serce`).
- `SERCE_NO_AUTO_DOWNLOAD=1`: disable automatic download when weights are missing.
- `SERCE_MODEL` / `SERCE_ASR`: explicit path to `serce.weights` / `serce-asr.weights`.

You can also use the standalone shell script:

```sh
./scripts/download_model.sh ~/.cache/serce/models
```

## Usage

### Text-to-Speech

```sh
serce say "Merhaba dünya. Bugün hava çok güzel!"
serce say "Bu akşamki meeting'i kaçırdım ama the slides look great." -o out.wav
serce say -f story.txt -o story.mp3 -v woman-2 -s 1.05
echo "Merhaba!" | serce say -o - | aplay
serce voices
```

Built-in voices: `default` (`woman-1`), `woman-1`, `woman-2`, `woman-3`, `man-1`.

#### Fast Turkish model

Add `--fast` to `say`, `serve` or `voices` to use the Turkish-only model, downloaded on first use:

```sh
serce say --fast "Merhaba dünya. Bugün hava çok güzel!"
serce serve --fast
serce voices --fast
```

It has its own voices: `default` (`woman-1`), `woman-1` to `woman-6` and `man-1` to `man-5`. They are different speakers
from the bilingual model's voices of the same names. Use the bilingual model for English or mixed text, and for
cloned voices.

Useful options:

- `--fast`: the fast Turkish-only model.
- `--quant`: use compact mixed-precision `SERCEW02` models (auto-downloads them when no `-m`/`-a` is given, or quantizes an explicit FP32 file on load).
- `-v, --voice NAME`: built-in voice name or path to a `.bin` voice file.
- `-s, --speed X`: playback speed (`0.25` to `4`, default `1.0`).
- `-F, --format FMT`: `pcm`, `wav`, `mp3`, `opus`, `flac`.
- `--seed N`: fixed seed for repeatable synthesis.
- `--pitch-temp X`: pitch variation (`0` to `2`, default `0.75`).
- `--rhythm-temp X`: rhythm variation (`0` to `2`, default `0.6`).
- `--steady-switches`: reduce pitch and timing variation around language switches.
- `--word-gap-ms N`: minimum duration of spaces between words (`0` to `100` ms).

### Speech Recognition

```sh
serce transcribe clip.flac talk.mp3
serce listen                 # live microphone transcription, one line per sentence
serce listen -f recording.wav
```

### OpenAI-Compatible Server

```sh
serce serve                         # http://127.0.0.1:8880 (--host 0.0.0.0 for LAN)
SERCE_API_KEY=secret serce serve    # require Authorization: Bearer secret on /v1/*
serce serve --cors http://localhost:3000   # let web pages from that origin call it ('*': any origin)
```

Browsers block web pages from calling the server unless it was started with `--cors`. With `'*'` any site you visit can
use it, so prefer your page's own origin or set an API key. The server speaks with the model it was started with; the
request's `model` field is ignored.

Endpoints: `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `GET /v1/models`, `GET /v1/audio/voices`, `GET /health`.

```sh
curl http://127.0.0.1:8880/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"serce","input":"Merhaba dünya, the server is ready.","voice":"woman-1"}' -o out.mp3

curl http://127.0.0.1:8880/v1/audio/transcriptions \
  -F file=@out.mp3 -F model=serce-asr
```

## Voice Cloning

`clone_voice.py` is standalone and has no training dependencies. Provide 5–10 seconds of clear, single-speaker audio (WAV, FLAC, Ogg, or MP3); `voice_clone.pt` (2.98 MB) is downloaded automatically from Hugging Face on first run:

```sh
uv run clone_voice.py sample1.wav sample2.flac --name myvoice
serce say -v myvoice "Merhaba! Bu benim klonlanmış sesim." -o cloned.wav
```

Or specify an explicit output file:

```sh
python3 clone_voice.py sample.wav -o myvoice.bin
serce say -v myvoice.bin "Hello from a custom voice." -o cloned.wav
```

## Licenses & Disclaimers

- **Inference engine & scripts**: [MIT License](./LICENSE).
- **FFTW (GPLv2+)**: This source code is MIT-licensed, but building links against system `libfftw3f` (GPLv2+). Compiling from source for your own use is unaffected; distributing precompiled binaries linked against `libfftw3f` requires compliance with GPLv2+.
- **Model weights & voices (`aliemresenel/serce`)**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [`NOTICE`](./NOTICE) for full dataset attributions, including CMUdict (BSD-2-Clause, shipped as `cmudict.LICENSE`).
- **Language router disclosure**: The embedded `lang.*` network was trained on Tatoeba (CC BY 2.0 FR), WMT16, OPUS-100 (mixed-license public parallel corpora), and code-switched transcripts.
- **Voice cloning**: The bilingual model's four built-in voices derive from CC BY 4.0 speaker recordings; see `NOTICE` for the fast model's. Only clone voices with the speaker's explicit consent and in compliance with applicable law.
