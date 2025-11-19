"""Audio I/O utilities for source separation."""
import numpy as np
import librosa
import soundfile as sf
from typing import Tuple
from pathlib import Path


def load_audio(file_path: str, sr: int = 44100, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    Load audio file.

    Args:
        file_path: Path to audio file
        sr: Target sample rate (None to preserve original)
        mono: Convert to mono if True

    Returns:
        Tuple of (audio, sample_rate)
    """
    audio, sample_rate = librosa.load(file_path, sr=sr, mono=mono)
    return audio, sample_rate


def save_audio(
    file_path: str,
    audio: np.ndarray,
    sr: int,
    subtype: str = 'PCM_16'
) -> None:
    """
    Save audio to file.

    Args:
        file_path: Output file path
        audio: Audio data
        sr: Sample rate
        subtype: Audio format subtype (PCM_16, PCM_24, FLOAT, etc.)
    """
    # Ensure output directory exists
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)

    # Clip audio to prevent clipping
    audio = np.clip(audio, -1.0, 1.0)

    sf.write(file_path, audio, sr, subtype=subtype)


def normalize_audio(audio: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """
    Normalize audio to target dB level.

    Args:
        audio: Input audio
        target_db: Target peak level in dB (default: -1 dB to prevent clipping)

    Returns:
        Normalized audio
    """
    peak = np.abs(audio).max()

    if peak < 1e-10:
        return audio

    target_amplitude = 10 ** (target_db / 20)
    gain = target_amplitude / peak

    return audio * gain


def match_length(audio1: np.ndarray, audio2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match lengths of two audio arrays by truncating to minimum length.

    Args:
        audio1: First audio array
        audio2: Second audio array

    Returns:
        Tuple of (audio1_matched, audio2_matched)
    """
    min_len = min(len(audio1), len(audio2))
    return audio1[:min_len], audio2[:min_len]
