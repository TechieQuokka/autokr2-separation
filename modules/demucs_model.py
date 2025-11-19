"""
Demucs HT model wrapper for vocal separation.

Demucs excels at:
- Low frequency separation (bass, kick drum)
- Complex musical arrangements
- Time-domain accuracy
"""
import numpy as np
import torch
from typing import Optional, Literal
import warnings
import logging

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Raised when model loading fails."""
    pass


class DemucsModel:
    """
    Wrapper for Demucs Hybrid Transformer model.

    Uses the official demucs library for high-quality source separation.
    """

    def __init__(
        self,
        model_name: str = 'htdemucs_ft',
        device: Literal['auto', 'cpu', 'cuda'] = 'auto'
    ):
        """
        Initialize Demucs model.

        Args:
            model_name: Demucs model variant (htdemucs, htdemucs_ft, etc.)
            device: Device to run model on
        """
        self.model_name = model_name
        self.device = self._get_device(device)
        self.model = None
        self.sample_rate = 44100  # Demucs default

        self._load_model()

    def _get_device(self, device: str) -> torch.device:
        """Determine device to use."""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        elif device == 'cuda':
            if not torch.cuda.is_available():
                warnings.warn("CUDA not available, falling back to CPU")
                return torch.device('cpu')
            return torch.device('cuda')
        else:
            return torch.device('cpu')

    def _load_model(self) -> None:
        """
        Load Demucs model from torch hub.

        Raises:
            ModelLoadError: If model loading fails
        """
        try:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model

            # Load model
            logger.info(f"Loading Demucs model: {self.model_name}")
            self.model = get_model(self.model_name)
            self.model.to(self.device)
            self.model.eval()

            # Store apply function
            self._apply_model = apply_model

            logger.info(f"✓ Demucs model '{self.model_name}' loaded on {self.device}")
            print(f"✓ Demucs model '{self.model_name}' loaded on {self.device}")

        except ImportError as e:
            error_msg = (
                f"Failed to load Demucs model: demucs library not found.\n"
                f"Install with: pip install demucs\n"
                f"Error: {e}"
            )
            logger.error(error_msg)
            raise ModelLoadError(error_msg) from e

        except Exception as e:
            error_msg = f"Failed to load Demucs model '{self.model_name}': {e}"
            logger.error(error_msg)
            raise ModelLoadError(error_msg) from e

    def separate(
        self,
        audio: np.ndarray,
        sr: int = 44100
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Separate vocals from accompaniment.

        Args:
            audio: Input audio (mono or stereo)
            sr: Sample rate

        Returns:
            Tuple of (vocals, accompaniment)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Resample if necessary
        if sr != self.sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        # Ensure stereo for Demucs (it expects stereo input)
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=0)  # [2, samples]
        elif audio.ndim == 2 and audio.shape[0] != 2:
            # If [samples, channels], transpose
            audio = audio.T

        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)  # [1, 2, samples]
        audio_tensor = audio_tensor.to(self.device)

        # Apply model
        with torch.no_grad():
            sources = self._apply_model(
                self.model,
                audio_tensor,
                device=self.device,
                progress=False
            )

        # Demucs outputs: [batch, sources, channels, samples]
        # sources order: drums, bass, other, vocals
        sources = sources.cpu().numpy()[0]  # [4, 2, samples]

        vocals = sources[3]  # [2, samples] - vocals

        # Sum other sources for accompaniment
        drums = sources[0]
        bass = sources[1]
        other = sources[2]
        accompaniment = drums + bass + other

        # Convert to mono by averaging channels
        vocals_mono = np.mean(vocals, axis=0)  # [samples]
        acc_mono = np.mean(accompaniment, axis=0)  # [samples]

        return vocals_mono, acc_mono

    def get_vocals_only(self, audio: np.ndarray, sr: int = 44100) -> np.ndarray:
        """
        Extract vocals only (convenience method).

        Args:
            audio: Input audio
            sr: Sample rate

        Returns:
            Vocals audio
        """
        vocals, _ = self.separate(audio, sr)
        return vocals

    @property
    def info(self) -> dict:
        """Get model information."""
        return {
            'model_name': self.model_name,
            'device': str(self.device),
            'sample_rate': self.sample_rate,
            'loaded': self.model is not None
        }
