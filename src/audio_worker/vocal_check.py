# Spectral Pre-Check + Conditional Demucs
import warnings
from pathlib import Path

import librosa
import numpy as np


def _fast_spectral_vocal_score(y: np.ndarray, sr: int) -> float:
    """Fast (~0.2s CPU) vocal-band ratio + spectral flatness pre-check."""
    if y.size == 0 or np.max(np.abs(y)) < 1e-6:
        return 0.0

    # Sample up to 30s from the middle of the track for speed
    max_samples = sr * 30
    if len(y) > max_samples:
        mid = len(y) // 2
        y = y[mid - max_samples // 2 : mid + max_samples // 2]

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    total_energy = float(np.sum(S)) + 1e-12
    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    vocal_band_ratio = float(np.sum(S[vocal_mask])) / total_energy

    # Vocals tend to have moderate harmonicity (lower flatness) and pitch modulation
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=S + 1e-12)))
    harmonic_factor = float(np.clip(1.0 - flatness * 3.0, 0.0, 1.0))

    # Empirical soft score in [0, 1]
    score = float(np.clip((vocal_band_ratio - 0.18) / 0.55, 0.0, 1.0)) * (
        0.5 + 0.5 * harmonic_factor
    )
    return float(np.clip(score, 0.0, 1.0))


def _demucs_vocal_ratio(filepath: Path, device: str = "cuda") -> float | None:
    """Optional light Demucs check run only on ambiguous tracks when installed."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError:
        return None

    model = get_model("htdemucs")
    use_dev = device if torch.cuda.is_available() else "cpu"
    model.to(use_dev).eval()

    y, _ = librosa.load(str(filepath), sr=model.samplerate, mono=False, duration=30.0)
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    wav = torch.tensor(y, dtype=torch.float32, device=use_dev).unsqueeze(0)

    with torch.no_grad():
        sources = apply_model(model, wav, split=True, shifts=0, overlap=0.1)[0]

    vocal_idx = model.sources.index("vocals")
    vocal_rms = float(torch.sqrt(torch.mean(sources[vocal_idx] ** 2)).item())
    total_rms = float(torch.sqrt(torch.mean(wav ** 2)).item()) + 1e-9
    return float(np.clip(vocal_rms / total_rms, 0.0, 1.0))


def estimate_vocal_ratio(
    filepath: Path | str,
    y_mono: np.ndarray,
    sr: int,
    use_demucs_if_ambiguous: bool = True,
    device: str = "cuda",
) -> float:
    fast_score = _fast_spectral_vocal_score(y_mono, sr)

    # Clear instrumental (<0.28) or clearly vocal (>0.68): skip Demucs
    if not use_demucs_if_ambiguous or fast_score < 0.28 or fast_score > 0.68:
        return round(fast_score, 4)

    demucs_score = _demucs_vocal_ratio(Path(filepath), device=device)
    if demucs_score is None:
        warnings.warn(
            "Ambiguous vocal ratio detected, but 'demucs' is not installed. "
            "Using fast spectral fallback. Install via `pip install -e .[audio-extra]` if desired.",
            RuntimeWarning,
            stacklevel=2,
        )
        return round(fast_score, 4)
    return round(demucs_score, 4)