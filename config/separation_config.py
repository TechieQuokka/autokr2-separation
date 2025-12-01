"""
Configuration models for source separation module.
"""
from typing import Optional, Dict, Literal
from pathlib import Path
from pydantic import BaseModel, Field, field_validator
import numpy as np


class ModelConfig(BaseModel):
    """Configuration for individual separation models."""
    model_name: str = Field(..., description="Model identifier")
    model_path: Optional[Path] = Field(None, description="Path to model weights")
    device: Literal['auto', 'cpu', 'cuda'] = Field('auto', description="Device to run model on")

    class Config:
        arbitrary_types_allowed = True


class EnsembleConfig(BaseModel):
    """Configuration for ensemble blending."""
    mdx_ratio: float = Field(0.7, ge=0.0, le=1.0, description="MDX-Net weight ratio")
    demucs_ratio: float = Field(0.3, ge=0.0, le=1.0, description="Demucs weight ratio")
    crossover_low: float = Field(500.0, gt=0, description="Low crossover frequency (Hz)")
    crossover_high: float = Field(3000.0, gt=0, description="High crossover frequency (Hz)")
    blend_smoothness: float = Field(0.5, ge=0.0, le=1.0, description="Smoothness of frequency blending")

    @field_validator('mdx_ratio')
    @classmethod
    def validate_mdx_ratio_range(cls, v):
        """Ensure MDX ratio is reasonable (not too extreme)."""
        if v < 0.3:
            raise ValueError(
                f"mdx_ratio too low ({v:.2f}). MDX-Net should have at least 30% weight "
                f"for high-frequency quality."
            )
        return v

    @field_validator('demucs_ratio')
    @classmethod
    def validate_ratios_sum(cls, v, info):
        """Ensure ratios sum to approximately 1.0."""
        mdx_ratio = info.data.get('mdx_ratio', 0.7)
        total = mdx_ratio + v
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"mdx_ratio + demucs_ratio must equal 1.0 (got {total:.2f})")
        return v

    @field_validator('crossover_low')
    @classmethod
    def validate_crossover_low_range(cls, v):
        """Ensure low crossover is in audible range."""
        if not (20 <= v <= 2000):
            raise ValueError(
                f"crossover_low must be 20-2000 Hz (audible range), got {v:.1f}"
            )
        return v

    @field_validator('crossover_high')
    @classmethod
    def validate_crossover_high_range(cls, v, info):
        """Ensure high crossover is above low crossover and in valid range."""
        crossover_low = info.data.get('crossover_low', 500.0)

        if not (1000 <= v <= 20000):
            raise ValueError(
                f"crossover_high must be 1000-20000 Hz, got {v:.1f}"
            )

        if v <= crossover_low:
            raise ValueError(
                f"crossover_high ({v:.1f}) must be > crossover_low ({crossover_low:.1f})"
            )

        if v - crossover_low < 500:
            raise ValueError(
                f"Crossover range too narrow ({v - crossover_low:.1f} Hz). "
                f"Need at least 500 Hz gap for smooth blending."
            )

        return v


class ChunkingConfig(BaseModel):
    """Configuration for audio chunking (long file processing)."""
    enabled: bool = Field(True, description="Enable automatic chunking for long files")
    chunk_duration: float = Field(1800.0, gt=0, description="Chunk size in seconds (default: 30 min)")
    overlap_duration: float = Field(10.0, ge=0, description="Overlap between chunks in seconds")
    crossfade_duration: float = Field(5.0, ge=0, description="Crossfade duration in seconds")
    min_duration: float = Field(1800.0, gt=0, description="Minimum duration to trigger chunking")

    @field_validator('crossfade_duration')
    @classmethod
    def validate_crossfade(cls, v, info):
        """Ensure crossfade is within overlap duration."""
        overlap = info.data.get('overlap_duration', 10.0)
        if v > overlap:
            raise ValueError(
                f"crossfade_duration ({v}s) must be <= overlap_duration ({overlap}s)"
            )
        return v

    @field_validator('overlap_duration')
    @classmethod
    def validate_overlap(cls, v, info):
        """Ensure overlap is reasonable relative to chunk size."""
        chunk_duration = info.data.get('chunk_duration', 1800.0)
        if v >= chunk_duration / 2:
            raise ValueError(
                f"overlap_duration ({v}s) must be < chunk_duration/2 ({chunk_duration/2}s)"
            )
        return v


class SeparationConfig(BaseModel):
    """Main configuration for source separation."""
    # Model configurations
    mdx_config: ModelConfig = Field(
        default_factory=lambda: ModelConfig(
            model_name='UVR-MDX-NET-Inst_HQ_3',
            device='auto'
        ),
        description="MDX-Net model configuration"
    )
    demucs_config: ModelConfig = Field(
        default_factory=lambda: ModelConfig(
            model_name='htdemucs_ft',
            device='auto'
        ),
        description="Demucs model configuration"
    )

    # Ensemble configuration
    ensemble: EnsembleConfig = Field(
        default_factory=EnsembleConfig,
        description="Ensemble blending configuration"
    )

    # Chunking configuration
    chunking: ChunkingConfig = Field(
        default_factory=ChunkingConfig,
        description="Audio chunking configuration for long files"
    )

    # Audio processing
    sample_rate: int = Field(44100, gt=0, description="Target sample rate")
    n_fft: int = Field(4096, gt=0, description="FFT size for spectral processing")
    hop_length: int = Field(1024, gt=0, description="Hop length for STFT")

    # Output options
    save_intermediate: bool = Field(False, description="Save intermediate model outputs")
    output_dir: Optional[Path] = Field(None, description="Directory for outputs")

    @field_validator('sample_rate')
    @classmethod
    def validate_sample_rate(cls, v):
        """Ensure sample rate is in valid range."""
        valid_rates = [8000, 16000, 22050, 44100, 48000]
        if v not in valid_rates:
            raise ValueError(
                f"sample_rate must be one of {valid_rates}, got {v}. "
                f"Using non-standard rates may cause quality degradation."
            )
        return v

    @field_validator('n_fft')
    @classmethod
    def validate_n_fft(cls, v):
        """Ensure n_fft is power of 2."""
        if v & (v - 1) != 0:
            raise ValueError(
                f"n_fft must be power of 2 for FFT efficiency, got {v}"
            )
        if v < 512 or v > 8192:
            raise ValueError(
                f"n_fft should be 512-8192 for audio quality, got {v}"
            )
        return v

    @field_validator('hop_length')
    @classmethod
    def validate_hop_length(cls, v, info):
        """Ensure hop_length is reasonable relative to n_fft."""
        n_fft = info.data.get('n_fft', 4096)
        if v >= n_fft:
            raise ValueError(
                f"hop_length ({v}) must be < n_fft ({n_fft})"
            )
        if v < n_fft // 8:
            raise ValueError(
                f"hop_length too small ({v}). "
                f"Should be at least n_fft/8 ({n_fft//8}) for quality."
            )
        return v

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def from_preanalysis(cls, preanalysis_config: Dict) -> 'SeparationConfig':
        """
        Create SeparationConfig from pre-analysis results.

        Args:
            preanalysis_config: Dictionary from PreAnalysisResult.to_pipeline_config()

        Returns:
            SeparationConfig with optimized parameters
        """
        sep_config = preanalysis_config.get('source_separation', {})

        mdx_ratio = sep_config.get('mdx_ratio', 0.7)
        demucs_ratio = sep_config.get('demucs_ratio', 0.3)

        # Normalize ratios to ensure they sum to 1.0
        total = mdx_ratio + demucs_ratio
        if total > 0:
            mdx_ratio = mdx_ratio / total
            demucs_ratio = demucs_ratio / total

        return cls(
            ensemble=EnsembleConfig(
                mdx_ratio=mdx_ratio,
                demucs_ratio=demucs_ratio
            )
        )


class SeparationResult(BaseModel):
    """Results from source separation."""
    vocals: np.ndarray = Field(..., description="Separated vocal audio")
    accompaniment: Optional[np.ndarray] = Field(None, description="Separated accompaniment")
    sample_rate: int = Field(..., description="Sample rate of output audio")

    # Intermediate results (if saved)
    mdx_vocals: Optional[np.ndarray] = Field(None, description="MDX-Net vocals")
    demucs_vocals: Optional[np.ndarray] = Field(None, description="Demucs vocals")

    # Metadata
    mdx_ratio_used: float = Field(..., description="MDX-Net ratio used")
    demucs_ratio_used: float = Field(..., description="Demucs ratio used")
    processing_time: float = Field(..., description="Processing time in seconds")

    class Config:
        arbitrary_types_allowed = True

    def print_summary(self) -> None:
        """Print formatted separation summary."""
        print("\n" + "=" * 60)
        print("Source Separation Results")
        print("=" * 60)

        # Ensemble ratios
        print(f"├─ Ensemble Ratios:")
        print(f"│  ├─ MDX-Net: {self.mdx_ratio_used*100:.1f}%")
        print(f"│  └─ Demucs HT: {self.demucs_ratio_used*100:.1f}%")

        # Audio properties
        duration = len(self.vocals) / self.sample_rate
        print(f"├─ Audio Properties:")
        print(f"│  ├─ Duration: {duration:.2f}s")
        print(f"│  ├─ Sample Rate: {self.sample_rate} Hz")
        print(f"│  └─ Samples: {len(self.vocals):,}")

        # Quality metrics
        vocals_rms = np.sqrt(np.mean(self.vocals ** 2))
        vocals_peak = np.max(np.abs(self.vocals))
        print(f"├─ Vocals Quality:")
        print(f"│  ├─ RMS Level: {20*np.log10(vocals_rms+1e-10):.1f} dB")
        print(f"│  └─ Peak Level: {20*np.log10(vocals_peak+1e-10):.1f} dB")

        # Performance
        print(f"└─ Performance:")
        print(f"   ├─ Processing Time: {self.processing_time:.2f}s")
        print(f"   └─ Real-time Factor: {self.processing_time/duration:.2f}x")

        print("=" * 60 + "\n")

    def save(
        self,
        output_path: str,
        save_intermediate: bool = False,
        input_path: Optional[str] = None
    ) -> None:
        """
        Save separation results to disk.

        Args:
            output_path: Path to save main vocals output
            save_intermediate: Whether to save intermediate results
            input_path: Original input file path (for naming intermediate files)
        """
        import soundfile as sf
        from pathlib import Path

        output_path = Path(output_path)

        # Determine base name for intermediate files
        if input_path:
            # Use input filename as base
            base_name = Path(input_path).stem
            output_dir = output_path.parent
            suffix = output_path.suffix
        else:
            # Fallback to output path
            base_name = output_path.stem
            output_dir = output_path.parent
            suffix = output_path.suffix

        # Save main vocals
        sf.write(output_path, self.vocals, self.sample_rate)
        print(f"Vocals saved to: {output_path}")

        # Save intermediate results if requested
        if save_intermediate:
            if self.mdx_vocals is not None:
                mdx_path = output_dir / f"{base_name}_mdx{suffix}"
                sf.write(mdx_path, self.mdx_vocals, self.sample_rate)
                print(f"MDX-Net vocals saved to: {mdx_path}")

            if self.demucs_vocals is not None:
                demucs_path = output_dir / f"{base_name}_dmc{suffix}"
                sf.write(demucs_path, self.demucs_vocals, self.sample_rate)
                print(f"Demucs vocals saved to: {demucs_path}")
