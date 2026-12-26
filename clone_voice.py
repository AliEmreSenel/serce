#!/usr/bin/env python3
"""Create a Serce voice file (<name>.bin) from one or more reference recordings.

Examples:
    uv run clone_voice.py sample1.wav sample2.flac --name myvoice
    uv run clone_voice.py sample.wav -o myvoice.bin
    python3 clone_voice.py sample.wav --weights path/to/voice_clone.pt --name myvoice

The output is a little-endian float32 file: 256-d speaker embedding followed by
96-d reference tokens (~124 KB for 8 seconds of clean speech). Place it in
<model_dir>/voices/<name>.bin and pass `-v <name>` to `serce say`.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from huggingface_hub import hf_hub_download

SR = 24000
SPK_SR = 16000
SPK_DIM = 256
N_FFT = 1200
HOP_LENGTH = 300
N_MELS = 80
REF_BANDS = 64
REF_DIM = 96
REF_SECONDS = 8.0
MAX_AUDIO_SEC = 12.0
DEFAULT_HF_REPO = "AliEmreSenel/serce"


def default_model_dir() -> Path:
    env = os.environ.get("SERCE_MODEL_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "serce" / "models"
    return Path.home() / ".cache" / "serce" / "models"


def check_audio_format(audio: sf.SoundFile, target_sr: int) -> None:
    sr = audio.samplerate
    ratio_product = sr * target_sr // math.gcd(sr, target_sr) ** 2
    if not 1 <= audio.channels <= 32 or not 1000 <= sr <= 192000 or ratio_product > 4_000_000:
        raise ValueError(f"{audio.name}: unsupported format ({sr} Hz, {audio.channels} channels)")


def tidy_chunk(wav: np.ndarray, sr: int, target_rms: float = 0.1) -> np.ndarray:
    """Trim edge silence (-40 dB re. loudest 10 ms frame), normalize RMS, cap peaks at 0.95, 5 ms fades."""
    frame = sr // 100
    n = len(wav) // frame
    if n == 0:
        return wav
    rms = np.sqrt((wav[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    active = np.nonzero(rms > rms.max() * 0.01)[0]
    if active.size == 0:
        return wav
    start = max(0, (active[0] - 3) * frame)
    end = min(len(wav), (active[-1] + 4) * frame)
    wav = wav[start:end] * (target_rms / float(np.sqrt(np.mean(rms[active] ** 2))))
    peak = float(np.abs(wav).max())
    if peak > 0.95:
        wav *= 0.95 / peak
    fade = min(sr // 200, len(wav) // 2)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    wav[:fade] *= ramp
    wav[len(wav) - fade :] *= ramp[::-1]
    return wav


def mean_speaker(embeddings) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32).reshape(-1, SPK_DIM)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not len(x) or not np.isfinite(lengths).all() or (lengths < 1e-8).any():
        raise ValueError("expected finite, nonzero speaker embeddings")
    avg = (x / lengths).mean(axis=0)
    norm = np.linalg.norm(avg)
    if norm < 1e-8:
        raise ValueError("speaker embeddings cancel each other out")
    return avg / norm


def phone_band(wav: torch.Tensor) -> bool:
    """Return True if a 24 kHz clip stops near 3.4 kHz (telephone bandwidth)."""
    power = (
        torch.stft(wav, 1200, 600, window=torch.hann_window(1200, device=wav.device), return_complex=True)
        .abs()
        .square()
        .mean(-1)
    )
    return bool(power[125:165].mean() > 1000 * power[250:350].mean())


class _ResNetBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class SpeakerEncoder(nn.Module):
    """Quarter-width ResNet34-TSTP-emb256 speaker encoder."""

    def __init__(self, m_channels: int = 8, feat_dim: int = 80, embed_dim: int = SPK_DIM):
        super().__init__()
        self.in_planes = m_channels
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(_ResNetBasicBlock, m_channels, 3, stride=1)
        self.layer2 = self._make_layer(_ResNetBasicBlock, m_channels * 2, 4, stride=2)
        self.layer3 = self._make_layer(_ResNetBasicBlock, m_channels * 4, 6, stride=2)
        self.layer4 = self._make_layer(_ResNetBasicBlock, m_channels * 8, 3, stride=2)
        stats_dim = (feat_dim // 8) * (m_channels * 8) * 2
        self.seg_1 = nn.Linear(stats_dim, embed_dim)

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, fbanks: torch.Tensor) -> torch.Tensor:
        x = fbanks.permute(0, 2, 1).unsqueeze(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        h = out.flatten(1, 2).float()
        std, mean = torch.std_mean(h, dim=-1)
        return F.normalize(self.seg_1(torch.cat([mean, std], -1)).float(), dim=-1)


class SpeakerFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.resample = torchaudio.transforms.Resample(SR, SPK_SR)
        bank, _ = kaldi.get_mel_banks(80, 512, SPK_SR, 20, 0, 100, -500, 1.0)
        self.register_buffer("bank", F.pad(bank, (0, 1)).T.contiguous())
        self.register_buffer("window", torch.hamming_window(400, periodic=False))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        frames = (self.resample(wav) * 32768).unfold(-1, 400, 160)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        frames = frames - 0.97 * F.pad(frames, (1, 0), mode="replicate")[..., :-1]
        power = torch.fft.rfft(frames * self.window, n=512).abs().square()
        fbanks = (power @ self.bank).clamp_min(torch.finfo(torch.float32).eps).log()
        return fbanks - fbanks.mean(dim=1, keepdim=True)


class AudioFeatureExtractor(nn.Module):
    def __init__(self, sr: int = SR, n_fft: int = N_FFT, hop: int = HOP_LENGTH, n_mels: int = N_MELS):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop = hop
        self.f0_win = 1024
        self.lag_min = int(sr / 550.0)
        self.lag_max = int(sr / 65.0)
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop,
            n_mels=n_mels,
            f_min=40.0,
            f_max=sr // 2,
            power=2.0,
            center=True,
        )

    def get_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.mel_spec(wav)
        mel = 0.5 * torch.log(torch.clamp(mel, min=1e-7))
        return mel.transpose(1, 2)

    @torch.no_grad()
    def get_f0_and_uv(self, wav: torch.Tensor, target_frames: int) -> torch.Tensor:
        half = self.f0_win // 2
        frames = F.pad(wav, (half, half)).unfold(1, self.f0_win, self.hop)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        energy = frames.square().cumsum(-1)
        rms = torch.sqrt(energy[..., -1] / self.f0_win + 1e-8)
        lo, hi = self.lag_min, self.lag_max
        spec = torch.fft.rfft(frames, n=self.f0_win * 2)
        ac = torch.fft.irfft(spec.real.square() + spec.imag.square(), n=self.f0_win * 2)[..., lo - 1 : hi + 2]
        overlap = energy[..., -1:] - energy[..., lo - 2 : hi + 1] + energy[..., -hi - 2 : -lo + 1].flip(-1)
        corr = 2 * ac / overlap.clamp_min(1e-6)
        mid = corr[..., 1:-1]
        peaks = (mid > corr[..., :-2]) & (mid >= corr[..., 2:])
        pcorr = mid.masked_fill(~peaks, -1.0)
        penalty = torch.linspace(0, 0.05, mid.size(-1), device=wav.device, dtype=mid.dtype)
        mx, idx1 = (pcorr - penalty).max(-1, keepdim=True)
        hi_uv = (mx.squeeze(-1) > 0.70) & (rms > 0.012)
        lags = torch.arange(lo, hi + 1, device=wav.device, dtype=mid.dtype)
        log_lags = lags.log()
        med_in = log_lags[idx1.squeeze(-1)].masked_fill(~hi_uv, float("nan"))
        has_med = hi_uv.sum(dim=-1, keepdim=True) >= 3
        med_log = torch.where(has_med, med_in.nanmedian(dim=-1, keepdim=True).values, torch.zeros_like(rms[:, :1]))
        prior = torch.where(
            has_med.unsqueeze(-1),
            0.35 * (log_lags[None, None] - med_log.unsqueeze(-1)).abs(),
            penalty[None, None],
        )
        score, idx = (pcorr - prior).max(-1, keepdim=True)
        left, peak, right = (corr.gather(-1, idx + offset) for offset in range(3))
        offset = 0.5 * (right - left) / (2 * peak - left - right).clamp_min(1e-6)
        lag = (idx + lo + offset.clamp(-0.5, 0.5)).squeeze(-1)
        uv = ((peak.squeeze(-1) > 0.55) & (score.squeeze(-1) > 0) & (rms > 0.012)).float()
        f0_hz = torch.where(uv > 0.5, float(self.sr) / lag, torch.zeros_like(lag))
        log_f0 = torch.log1p(f0_hz)
        if log_f0.size(1) >= 3:
            v3 = (uv[:, :-2] > 0.5) & (uv[:, 1:-1] > 0.5) & (uv[:, 2:] > 0.5)
            med3 = torch.stack([log_f0[:, :-2], log_f0[:, 1:-1], log_f0[:, 2:]], dim=-1).median(dim=-1).values
            spike = v3 & ((log_f0[:, 1:-1] - med3).abs() > 0.35)
            log_f0 = torch.cat([log_f0[:, :1], torch.where(spike, med3, log_f0[:, 1:-1]), log_f0[:, -1:]], dim=1)
        out = torch.stack([log_f0, uv], dim=-1)
        if out.size(1) != target_frames:
            out = F.interpolate(out.transpose(1, 2), size=target_frames, mode="nearest").transpose(1, 2)
        return out


@torch.no_grad()
def acoustic_profile(wav: torch.Tensor, features: AudioFeatureExtractor) -> torch.Tensor:
    wav = wav / wav.abs().amax(dim=1, keepdim=True).clamp_min(1e-5)
    mel = features.get_mel(wav)
    peak = mel.amax(dim=-1)
    active = peak > peak.amax(dim=1, keepdim=True) - 3
    spectrum = (mel * active[..., None]).sum(1) / active.sum(1, keepdim=True).clamp_min(1)
    spectrum = spectrum - spectrum.mean(1, keepdim=True)
    pitch, voiced = features.get_f0_and_uv(wav, mel.size(1)).unbind(-1)
    count = voiced.sum(1, keepdim=True)
    mean = (pitch * voiced).sum(1, keepdim=True) / count.clamp_min(1)
    sd = (((pitch - mean).square() * voiced).sum(1, keepdim=True) / count.clamp_min(1)).sqrt()
    return torch.cat([spectrum, torch.where(count >= 4, mean, 5.1), torch.where(count >= 4, sd, 0.16)], dim=-1)


class VoiceAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(N_MELS + 2))
        self.proj = nn.Linear(N_MELS + 2, SPK_DIM, bias=False)

    def forward(self, speaker: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        x = profile - self.center
        x = torch.cat([x[..., :-2] * 0.1, x[..., -2:-1] * 2, x[..., -1:] * 5], dim=-1)
        return F.normalize(F.normalize(speaker, dim=-1) + self.proj(x), dim=-1)


class ReferenceEncoder(nn.Module):
    def __init__(self, dim: int = REF_DIM):
        super().__init__()
        self.down = nn.Conv1d(REF_BANDS, dim, 5, 2, 2)
        self.dw = nn.Conv1d(dim, dim, 5, padding=2, groups=dim)
        self.norm, self.pw = nn.LayerNorm(dim), nn.Linear(dim, dim)
        self.none = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.last = nn.LayerNorm(dim)

    def enroll(self, wavs, feats: AudioFeatureExtractor) -> torch.Tensor:
        n = int(REF_SECONDS / len(wavs) * SR)
        w = np.concatenate([np.asarray(x, dtype=np.float32)[:n] for x in wavs])
        mel = feats.get_mel(torch.from_numpy(w)[None].to(self.down.weight.device))
        x = mel[..., :REF_BANDS]
        level = x.mean((1, 2), keepdim=True)
        h = F.gelu(self.down(((x - level) / 1.5).transpose(1, 2)))
        h = h + self.pw(F.gelu(self.norm(self.dw(h).transpose(1, 2)))).transpose(1, 2)
        return self.last(h.transpose(1, 2))[0]


def resolve_weights(explicit: Path | None, model_dir: Path, repo: str) -> Path:
    if explicit is not None:
        return explicit
    local = model_dir / "voice_clone.pt"
    if local.is_file():
        return local
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading voice_clone.pt from {repo}...")
    path = hf_hub_download(repo_id=repo, filename="voice_clone.pt", local_dir=str(model_dir))
    return Path(path)


@torch.inference_mode()
def clone_voice(audio_paths, weights_path: Path, device: torch.device) -> np.ndarray:
    ck = torch.load(weights_path, map_location="cpu", weights_only=True)
    if ck.get("format") != "serce-voice-clone-v1":
        raise ValueError(f"{weights_path}: unexpected format {ck.get('format')!r}")
    encoder = SpeakerEncoder().eval().to(device)
    encoder.load_state_dict(ck["speaker"])
    adapter = VoiceAdapter().eval().to(device)
    adapter.load_state_dict(ck["voice_adapter"])
    ref_enc = ReferenceEncoder().eval().to(device)
    ref_enc.load_state_dict(ck["ref_encoder"])
    bank = SpeakerFeatures().to(device)
    features = AudioFeatureExtractor().to(device)

    recordings, profiles, clips = [], [], []
    for path in audio_paths:
        parts, stats = [], []
        with sf.SoundFile(path) as audio:
            check_audio_format(audio, SR)
            sr = audio.samplerate
            for block in audio.blocks(blocksize=int(sr * MAX_AUDIO_SEC), dtype="float32", always_2d=True):
                mono = block.mean(axis=1)
                if not np.isfinite(mono).all():
                    raise ValueError(f"{path}: non-finite audio samples")
                if len(mono) < 0.6 * sr or np.ptp(mono) < 1e-4:
                    continue
                wav = torchaudio.functional.resample(torch.from_numpy(mono)[None], sr, SR)
                clean = tidy_chunk(wav[0].numpy(), SR)
                if len(clean) < 0.6 * SR:
                    continue
                wav_t = torch.from_numpy(clean)[None].to(device)
                parts.append(encoder(bank(wav_t))[0].cpu().numpy())
                stats.append(acoustic_profile(wav_t, features)[0])
                if len(parts) == 1 and not phone_band(wav_t[0]):
                    clips.append(clean)
        if not parts:
            raise ValueError(f"{path}: reference is silent or too short; provide clear speech")
        recordings.append(mean_speaker(parts))
        profiles.append(torch.stack(stats).mean(0))

    voice = mean_speaker(recordings)
    voice = adapter(torch.from_numpy(voice).to(device), torch.stack(profiles).mean(0)).cpu().numpy()
    if clips:
        ref_tokens = ref_enc.enroll(clips, features).cpu().numpy().ravel()
        voice = np.concatenate([voice, ref_tokens])
    return voice.astype("<f4")


def main() -> None:
    ap = argparse.ArgumentParser(description="Create a Serce voice file (.bin) from reference speech recordings.")
    ap.add_argument("audio", nargs="+", type=Path, help="Input recording(s) of one speaker (WAV, FLAC, Ogg, MP3)")
    ap.add_argument("--name", help="Save to <model_dir>/voices/<name>.bin")
    ap.add_argument("-o", "--out", type=Path, help="Explicit output .bin path")
    ap.add_argument("--weights", type=Path, default=None, help="Path to voice_clone.pt (auto-downloaded if omitted)")
    ap.add_argument("--model-dir", type=Path, default=default_model_dir(), help="Model directory ($SERCE_MODEL_DIR)")
    ap.add_argument("--repo", default=os.environ.get("SERCE_HF_REPO", DEFAULT_HF_REPO), help="Hugging Face repo ID")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()

    if bool(args.name) == bool(args.out):
        ap.error("provide either --name NAME or -o PATH")
    out_path = args.out if args.out else args.model_dir / "voices" / f"{args.name}.bin"
    weights = resolve_weights(args.weights, args.model_dir, args.repo)
    voice = clone_voice(args.audio, weights, torch.device(args.device))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    voice.tofile(out_path)
    n_ref = (len(voice) - SPK_DIM) // REF_DIM
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes, {n_ref} reference tokens)")


if __name__ == "__main__":
    main()
