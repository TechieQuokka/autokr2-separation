"""
Frequency-based blending utilities for vocal ensemble.

Implements intelligent spectral mixing that weights different models
based on their frequency-specific strengths.
"""
import numpy as np
import librosa
from typing import Tuple


def create_frequency_weights(
    n_fft: int,
    sr: int,
    mdx_ratio: float,
    demucs_ratio: float,
    crossover_low: float = 500.0,
    crossover_high: float = 3000.0,
    smoothness: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create frequency-dependent weight curves for ensemble blending.

    Strategy:
    - Low frequencies (<500Hz): Demucs excels at bass/drum separation
    - Mid frequencies (500-3000Hz): Smooth crossover blend
    - High frequencies (>3000Hz): MDX-Net excels at sibilants

    Args:
        n_fft: FFT size
        sr: Sample rate
        mdx_ratio: Base MDX-Net weight (0.0 - 1.0)
        demucs_ratio: Base Demucs weight (0.0 - 1.0)
        crossover_low: Low crossover frequency in Hz
        crossover_high: High crossover frequency in Hz
        smoothness: Smoothness of transition (0=sharp, 1=smooth)

    Returns:
        Tuple of (mdx_weights, demucs_weights) arrays of shape (n_fft//2 + 1,)
    """
    # Frequency bins
    n_bins = n_fft // 2 + 1
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Initialize with base ratios
    mdx_weights = np.full(n_bins, mdx_ratio, dtype=np.float32)
    demucs_weights = np.full(n_bins, demucs_ratio, dtype=np.float32)

    # Create smooth transition curves
    for i, freq in enumerate(freqs):
        if freq < crossover_low:
            # Low frequency: favor Demucs
            # Smooth transition from pure Demucs to base ratio
            transition = _smooth_step(freq / crossover_low, smoothness)
            mdx_weights[i] = mdx_ratio * transition
            demucs_weights[i] = demucs_ratio + (1.0 - demucs_ratio) * (1.0 - transition)

        elif freq > crossover_high:
            # High frequency: favor MDX-Net
            # Smooth transition from base ratio to pure MDX
            nyquist = sr / 2
            if nyquist > crossover_high:
                transition = _smooth_step(
                    (freq - crossover_high) / (nyquist - crossover_high),
                    smoothness
                )
                mdx_weights[i] = mdx_ratio + (1.0 - mdx_ratio) * transition
                demucs_weights[i] = demucs_ratio * (1.0 - transition)

    # Normalize to ensure weights sum to 1.0 at each frequency
    total_weights = mdx_weights + demucs_weights
    mdx_weights = mdx_weights / (total_weights + 1e-10)
    demucs_weights = demucs_weights / (total_weights + 1e-10)

    return mdx_weights, demucs_weights


def _smooth_step(x: float, smoothness: float = 0.5) -> float:
    """
    Smooth step function for transitions.

    Args:
        x: Input value (0.0 - 1.0)
        smoothness: Smoothness factor (0=linear, 1=very smooth)

    Returns:
        Smoothed value (0.0 - 1.0)
    """
    x = np.clip(x, 0.0, 1.0)

    if smoothness < 0.1:
        # Nearly linear
        return x

    # Smoothstep polynomial: 3x^2 - 2x^3
    # For higher smoothness, use higher order polynomial
    if smoothness > 0.5:
        # Smootherstep: 6x^5 - 15x^4 + 10x^3
        return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
    else:
        # Standard smoothstep
        return x * x * (3.0 - 2.0 * x)


def blend_spectrograms(
    mdx_stft: np.ndarray,
    demucs_stft: np.ndarray,
    mdx_weights: np.ndarray,
    demucs_weights: np.ndarray
) -> np.ndarray:
    """
    Blend two STFT spectrograms using frequency-dependent weights.

    Args:
        mdx_stft: MDX-Net STFT (complex, shape: [freq_bins, time_frames])
        demucs_stft: Demucs STFT (complex, shape: [freq_bins, time_frames])
        mdx_weights: MDX-Net weights (shape: [freq_bins])
        demucs_weights: Demucs weights (shape: [freq_bins])

    Returns:
        Blended STFT (complex, shape: [freq_bins, time_frames])
    """
    # Reshape weights for broadcasting
    mdx_weights = mdx_weights[:, np.newaxis]  # [freq_bins, 1]
    demucs_weights = demucs_weights[:, np.newaxis]  # [freq_bins, 1]

    # Weighted combination
    blended = mdx_stft * mdx_weights + demucs_stft * demucs_weights

    return blended


def blend_vocals(
    mdx_vocals: np.ndarray,
    demucs_vocals: np.ndarray,
    sr: int,
    mdx_ratio: float = 0.7,
    demucs_ratio: float = 0.3,
    crossover_low: float = 500.0,
    crossover_high: float = 3000.0,
    smoothness: float = 0.5,
    n_fft: int = 4096,
    hop_length: int = 1024
) -> np.ndarray:
    """
    Blend two vocal separations using frequency-weighted ensemble.

    This is the main entry point for vocal blending.

    Args:
        mdx_vocals: Vocals from MDX-Net
        demucs_vocals: Vocals from Demucs
        sr: Sample rate
        mdx_ratio: Base MDX-Net weight
        demucs_ratio: Base Demucs weight
        crossover_low: Low crossover frequency (Hz)
        crossover_high: High crossover frequency (Hz)
        smoothness: Transition smoothness
        n_fft: FFT size
        hop_length: Hop length for STFT

    Returns:
        Blended vocals audio
    """
    # Ensure same length
    min_len = min(len(mdx_vocals), len(demucs_vocals))
    mdx_vocals = mdx_vocals[:min_len]
    demucs_vocals = demucs_vocals[:min_len]

    # Compute STFTs
    mdx_stft = librosa.stft(mdx_vocals, n_fft=n_fft, hop_length=hop_length)
    demucs_stft = librosa.stft(demucs_vocals, n_fft=n_fft, hop_length=hop_length)

    # Create frequency weights
    mdx_weights, demucs_weights = create_frequency_weights(
        n_fft=n_fft,
        sr=sr,
        mdx_ratio=mdx_ratio,
        demucs_ratio=demucs_ratio,
        crossover_low=crossover_low,
        crossover_high=crossover_high,
        smoothness=smoothness
    )

    # Blend spectrograms
    blended_stft = blend_spectrograms(mdx_stft, demucs_stft, mdx_weights, demucs_weights)

    # Inverse STFT
    blended_vocals = librosa.istft(blended_stft, hop_length=hop_length, length=min_len)

    return blended_vocals


def compute_snr(vocals: np.ndarray, accompaniment: np.ndarray) -> float:
    """
    Compute Signal-to-Noise Ratio between vocals and accompaniment.

    Args:
        vocals: Separated vocals
        accompaniment: Separated accompaniment (noise/bgm)

    Returns:
        SNR in dB (higher is better, negative means vocals louder than BGM)
    """
    vocals_power = np.mean(vocals ** 2)
    acc_power = np.mean(accompaniment ** 2)

    if acc_power < 1e-10:
        return float('inf')

    snr = 10 * np.log10(vocals_power / acc_power)
    return float(snr)


def estimate_separation_quality(
    original: np.ndarray,
    vocals: np.ndarray,
    accompaniment: np.ndarray
) -> dict:
    """
    Estimate quality metrics for source separation.

    Args:
        original: Original mixed audio
        vocals: Separated vocals
        accompaniment: Separated accompaniment

    Returns:
        Dictionary with quality metrics
    """
    # Reconstruction error
    reconstructed = vocals + accompaniment
    min_len = min(len(original), len(reconstructed))
    mse = np.mean((original[:min_len] - reconstructed[:min_len]) ** 2)

    # SNR
    snr = compute_snr(vocals, accompaniment)

    # Vocal preservation (energy ratio)
    original_energy = np.sum(original ** 2)
    vocals_energy = np.sum(vocals ** 2)
    preservation = vocals_energy / (original_energy + 1e-10)

    return {
        'snr_db': snr,
        'reconstruction_mse': float(mse),
        'vocal_preservation_ratio': float(preservation)
    }
