"""
Vocal ensemble module for combining MDX-Net and Demucs outputs.

Implements intelligent frequency-weighted blending for optimal vocal separation.
"""
import numpy as np
import sys
import os
from typing import Optional, Tuple
import logging
import torch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.mdx_model import MDXNetModel
from modules.demucs_model import DemucsModel
from utils.frequency_blending import blend_vocals
from config.separation_config import EnsembleConfig, SeparationResult
import time

logger = logging.getLogger(__name__)


class VocalEnsemble:
    """
    Ensemble system for combining MDX-Net and Demucs vocal separations.

    Strategy:
    - MDX-Net: 70% base weight, excels at high frequencies
    - Demucs HT: 30% base weight, excels at low frequencies
    - Frequency-weighted blending for optimal results
    """

    def __init__(
        self,
        mdx_model: Optional[MDXNetModel] = None,
        demucs_model: Optional[DemucsModel] = None,
        config: Optional[EnsembleConfig] = None
    ):
        """
        Initialize vocal ensemble.

        Args:
            mdx_model: MDX-Net model instance (creates new if None)
            demucs_model: Demucs model instance (creates new if None)
            config: Ensemble configuration (uses defaults if None)
        """
        self.mdx_model = mdx_model or MDXNetModel()
        self.demucs_model = demucs_model or DemucsModel()
        self.config = config or EnsembleConfig()

    def _check_gpu_memory(self) -> None:
        """Check GPU memory availability and warn if low."""
        if torch.cuda.is_available():
            try:
                total_memory = torch.cuda.get_device_properties(0).total_memory
                allocated_memory = torch.cuda.memory_allocated(0)
                free_memory = total_memory - allocated_memory

                free_gb = free_memory / (1024**3)

                logger.info(f"GPU memory: {free_gb:.2f} GB free")

                if free_gb < 2.0:
                    logger.warning(
                        f"⚠️  Low GPU memory: {free_gb:.2f} GB free. "
                        f"Processing may fail for long audio files."
                    )
            except Exception as e:
                logger.debug(f"Could not check GPU memory: {e}")

    def _clear_gpu_cache(self) -> None:
        """Clear GPU cache to free memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("GPU cache cleared")

    def separate(
        self,
        audio: np.ndarray,
        sr: int = 44100,
        return_intermediate: bool = False
    ) -> Tuple[np.ndarray, Optional[dict]]:
        """
        Separate vocals using ensemble of models.

        Memory-efficient: Intermediate results are deleted immediately if not needed.

        Args:
            audio: Input audio
            sr: Sample rate
            return_intermediate: Whether to return intermediate results

        Returns:
            Tuple of (vocals, intermediate_results)
            intermediate_results is None unless return_intermediate=True

        Raises:
            RuntimeError: If GPU memory is insufficient
        """
        import gc
        start_time = time.time()

        # Check GPU memory before processing
        self._check_gpu_memory()

        try:
            # Run MDX-Net separation only if ratio > 0
            if self.config.mdx_ratio > 0:
                logger.info("Running MDX-Net separation...")
                print("Running MDX-Net separation...")
                mdx_vocals, mdx_acc = self.mdx_model.separate(audio, sr)

                # Clear cache between models
                self._clear_gpu_cache()

                # Delete accompaniment immediately if not needed
                if not return_intermediate:
                    del mdx_acc
                    gc.collect()
            else:
                logger.info("Skipping MDX-Net separation (ratio = 0.0)")
                print("⏭️  Skipping MDX-Net separation (ratio = 0.0)")
                mdx_vocals = np.zeros_like(audio)
                mdx_acc = np.zeros_like(audio) if return_intermediate else None

            # Run Demucs separation only if ratio > 0
            if self.config.demucs_ratio > 0:
                logger.info("Running Demucs separation...")
                print("Running Demucs separation...")
                demucs_vocals, demucs_acc = self.demucs_model.separate(audio, sr)

                # Clear cache after processing
                self._clear_gpu_cache()

                # Delete accompaniment immediately if not needed
                if not return_intermediate:
                    del demucs_acc
                    gc.collect()
            else:
                logger.info("Skipping Demucs separation (ratio = 0.0)")
                print("⏭️  Skipping Demucs separation (ratio = 0.0)")
                demucs_vocals = np.zeros_like(audio)
                demucs_acc = np.zeros_like(audio) if return_intermediate else None

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                error_msg = (
                    f"❌ GPU out of memory during separation!\n"
                    f"   Try: python modules/source_separator.py --device cpu\n"
                    f"   Or reduce chunk size in config"
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            else:
                raise

        # Blend vocals using frequency weighting
        logger.info("Blending vocals with frequency-weighted ensemble...")
        print("Blending vocals with frequency-weighted ensemble...")
        final_vocals = blend_vocals(
            mdx_vocals=mdx_vocals,
            demucs_vocals=demucs_vocals,
            sr=sr,
            mdx_ratio=self.config.mdx_ratio,
            demucs_ratio=self.config.demucs_ratio,
            crossover_low=self.config.crossover_low,
            crossover_high=self.config.crossover_high,
            smoothness=self.config.blend_smoothness
        )

        # Cleanup intermediate vocals if not needed
        if not return_intermediate:
            del mdx_vocals, demucs_vocals
            gc.collect()

        # Optionally blend accompaniments
        final_acc = None
        if return_intermediate:
            final_acc = (
                mdx_acc * self.config.mdx_ratio +
                demucs_acc * self.config.demucs_ratio
            )

        processing_time = time.time() - start_time
        logger.info(f"Separation completed in {processing_time:.2f}s")

        intermediate = None
        if return_intermediate:
            intermediate = {
                'mdx_vocals': mdx_vocals,
                'mdx_accompaniment': mdx_acc,
                'demucs_vocals': demucs_vocals,
                'demucs_accompaniment': demucs_acc,
                'final_accompaniment': final_acc,
                'processing_time': processing_time
            }

        return final_vocals, intermediate

    def separate_with_result(
        self,
        audio: np.ndarray,
        sr: int = 44100,
        save_intermediate: bool = False
    ) -> SeparationResult:
        """
        Separate vocals and return full result object.

        Args:
            audio: Input audio
            sr: Sample rate
            save_intermediate: Whether to include intermediate results

        Returns:
            SeparationResult object
        """
        vocals, intermediate = self.separate(
            audio, sr, return_intermediate=save_intermediate
        )

        result = SeparationResult(
            vocals=vocals,
            accompaniment=intermediate['final_accompaniment'] if intermediate else None,
            sample_rate=sr,
            mdx_vocals=intermediate['mdx_vocals'] if save_intermediate else None,
            demucs_vocals=intermediate['demucs_vocals'] if save_intermediate else None,
            mdx_ratio_used=self.config.mdx_ratio,
            demucs_ratio_used=self.config.demucs_ratio,
            processing_time=intermediate['processing_time'] if intermediate else 0.0
        )

        return result

    def update_config(self, config: EnsembleConfig) -> None:
        """Update ensemble configuration."""
        self.config = config

    def update_ratios(self, mdx_ratio: float, demucs_ratio: float) -> None:
        """
        Update model ratios.

        Args:
            mdx_ratio: MDX-Net weight (0.0 - 1.0)
            demucs_ratio: Demucs weight (0.0 - 1.0)
        """
        # Normalize to ensure sum = 1.0
        total = mdx_ratio + demucs_ratio
        if total > 0:
            mdx_ratio = mdx_ratio / total
            demucs_ratio = demucs_ratio / total

        self.config.mdx_ratio = mdx_ratio
        self.config.demucs_ratio = demucs_ratio

    @property
    def info(self) -> dict:
        """Get ensemble information."""
        return {
            'mdx_model': self.mdx_model.info,
            'demucs_model': self.demucs_model.info,
            'ensemble_config': {
                'mdx_ratio': self.config.mdx_ratio,
                'demucs_ratio': self.config.demucs_ratio,
                'crossover_low': self.config.crossover_low,
                'crossover_high': self.config.crossover_high,
                'blend_smoothness': self.config.blend_smoothness
            }
        }
