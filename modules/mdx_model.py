"""
MDX-Net model wrapper for vocal separation.

MDX-Net excels at:
- High frequency precision (sibilants, consonants)
- Fast processing speed
- Low artifact introduction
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


class MDXNetModel:
    """
    Wrapper for MDX-Net (Music Demixing Challenge) model.

    MDX-Net is excellent for high-frequency content and fast processing.
    """

    def __init__(
        self,
        model_name: str = 'UVR-MDX-NET-Inst_HQ_3',
        device: Literal['auto', 'cpu', 'cuda'] = 'auto',
        model_path: Optional[str] = None,
        allow_mock: bool = False
    ):
        """
        Initialize MDX-Net model.

        Args:
            model_name: MDX-Net model variant
            device: Device to run model on
            model_path: Optional path to model weights
            allow_mock: Allow fallback to mock implementation (for testing only)

        Raises:
            ModelLoadError: If model loading fails and allow_mock=False
        """
        self.model_name = model_name
        self.model_path = model_path
        self.device = self._get_device(device)
        self.model = None
        self.sample_rate = 44100  # MDX-Net default
        self.allow_mock = allow_mock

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
        Load MDX-Net model.

        Raises:
            ModelLoadError: If model loading fails and allow_mock=False
        """
        try:
            # Try loading via demucs (some MDX models available there)
            from demucs.pretrained import get_model
            from demucs.apply import apply_model

            # Map model names
            model_mapping = {
                'UVR-MDX-NET-Inst_HQ_3': 'mdx_extra',
                'mdx_net': 'mdx',
                'mdx_extra': 'mdx_extra'
            }

            demucs_model = model_mapping.get(self.model_name, 'mdx')

            logger.info(f"Loading MDX-Net model: {demucs_model}")
            self.model = get_model(demucs_model)
            self.model.to(self.device)
            self.model.eval()

            self._apply_model = apply_model
            self._impl = 'demucs'

            logger.info(f"✓ MDX-Net model '{self.model_name}' loaded on {self.device}")
            print(f"✓ MDX-Net model '{self.model_name}' loaded on {self.device}")

        except ImportError as e:
            error_msg = (
                f"Failed to load MDX-Net model: demucs library not found.\n"
                f"Install with: pip install demucs\n"
                f"Error: {e}"
            )
            logger.error(error_msg)

            if not self.allow_mock:
                raise ModelLoadError(error_msg) from e

            logger.warning("⚠️  Using MOCK implementation (testing only, not for production)")
            warnings.warn(
                "⚠️  MDX-Net using MOCK implementation. "
                "This is NOT suitable for production use. "
                "Results will be significantly degraded."
            )
            self._impl = 'mock'
            self.model = 'mock'

        except Exception as e:
            error_msg = f"Failed to load MDX-Net model: {e}"
            logger.error(error_msg)

            if not self.allow_mock:
                raise ModelLoadError(error_msg) from e

            logger.warning("⚠️  Using MOCK implementation (testing only, not for production)")
            warnings.warn(
                "⚠️  MDX-Net using MOCK implementation. "
                "This is NOT suitable for production use. "
                "Results will be significantly degraded."
            )
            self._impl = 'mock'
            self.model = 'mock'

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

        Raises:
            RuntimeError: If model not loaded properly
        """
        if self.model is None and self._impl != 'mock':
            raise RuntimeError("Model not loaded")

        if self._impl == 'mock':
            logger.warning("Using MOCK separation - results will be poor quality")

        # Resample if necessary
        if sr != self.sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        if self._impl == 'mock':
            # Mock implementation: simple high-pass/low-pass filtering
            return self._mock_separation(audio, sr)

        # Ensure stereo
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=0)
        elif audio.ndim == 2 and audio.shape[0] != 2:
            audio = audio.T

        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
        audio_tensor = audio_tensor.to(self.device)

        # Apply model
        with torch.no_grad():
            sources = self._apply_model(
                self.model,
                audio_tensor,
                device=self.device,
                progress=False
            )

        # Extract vocals
        sources = sources.cpu().numpy()[0]

        if sources.shape[0] == 4:
            # Full separation: drums, bass, other, vocals
            vocals = sources[3]
            accompaniment = sources[0] + sources[1] + sources[2]
        elif sources.shape[0] == 2:
            # Simple separation: vocals, accompaniment
            vocals = sources[0]
            accompaniment = sources[1]
        else:
            raise ValueError(f"Unexpected source shape: {sources.shape}")

        # Convert to mono
        vocals_mono = np.mean(vocals, axis=0)
        acc_mono = np.mean(accompaniment, axis=0)

        return vocals_mono, acc_mono

    def _mock_separation(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Mock separation using simple filtering (for development/testing).

        This is NOT a real separation model, just a placeholder.
        """
        import scipy.signal as signal

        # Simple high-pass for vocals (>200Hz)
        sos_high = signal.butter(4, 200, 'hp', fs=sr, output='sos')
        vocals = signal.sosfilt(sos_high, audio)

        # Simple low-pass for accompaniment (<200Hz) + mid
        sos_low = signal.butter(4, 4000, 'lp', fs=sr, output='sos')
        accompaniment = signal.sosfilt(sos_low, audio)

        return vocals * 0.7, accompaniment * 0.3  # Reduce amplitude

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
            'implementation': self._impl,
            'loaded': self.model is not None or self._impl == 'mock'
        }
