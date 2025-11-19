"""
Unit tests for source separation module.
"""
import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.separation_config import (
    SeparationConfig,
    EnsembleConfig,
    ModelConfig,
    SeparationResult
)
from utils.frequency_blending import (
    create_frequency_weights,
    blend_spectrograms,
    blend_vocals,
    compute_snr
)


def generate_test_audio(duration=3.0, sr=44100, freq=440.0):
    """Generate synthetic test audio."""
    t = np.linspace(0, duration, int(sr * duration))
    audio = np.sin(2 * np.pi * freq * t)
    audio = audio / np.max(np.abs(audio)) * 0.8
    return audio


class TestSeparationConfig:
    """Test suite for configuration models."""

    def test_ensemble_config_defaults(self):
        """Test default ensemble configuration."""
        config = EnsembleConfig()

        assert config.mdx_ratio == 0.7
        assert config.demucs_ratio == 0.3
        assert config.crossover_low == 500.0
        assert config.crossover_high == 3000.0

    def test_ensemble_config_ratio_validation(self):
        """Test ratio validation (should sum to ~1.0)."""
        # Valid configuration
        config = EnsembleConfig(mdx_ratio=0.65, demucs_ratio=0.35)
        assert abs((config.mdx_ratio + config.demucs_ratio) - 1.0) < 0.01

        # Invalid configuration (should raise error)
        with pytest.raises(Exception):
            EnsembleConfig(mdx_ratio=0.5, demucs_ratio=0.3)  # Sum = 0.8

    def test_ensemble_config_crossover_validation(self):
        """Test crossover frequency validation."""
        # Valid configuration
        config = EnsembleConfig(crossover_low=500.0, crossover_high=3000.0)
        assert config.crossover_high > config.crossover_low

        # Invalid configuration
        with pytest.raises(Exception):
            EnsembleConfig(crossover_low=3000.0, crossover_high=500.0)

    def test_separation_config_from_preanalysis(self):
        """Test loading configuration from pre-analysis."""
        preanalysis_data = {
            'source_separation': {
                'mdx_ratio': 0.65,
                'demucs_ratio': 0.35,
                'reason': 'Test configuration'
            }
        }

        config = SeparationConfig.from_preanalysis(preanalysis_data)

        assert config.ensemble.mdx_ratio == 0.65
        assert config.ensemble.demucs_ratio == 0.35


class TestFrequencyBlending:
    """Test suite for frequency blending utilities."""

    def setup_method(self):
        """Setup test fixtures."""
        self.sr = 44100
        self.n_fft = 4096

    def test_create_frequency_weights(self):
        """Test frequency weight curve generation."""
        mdx_weights, demucs_weights = create_frequency_weights(
            n_fft=self.n_fft,
            sr=self.sr,
            mdx_ratio=0.7,
            demucs_ratio=0.3
        )

        # Check shapes
        expected_bins = self.n_fft // 2 + 1
        assert mdx_weights.shape == (expected_bins,)
        assert demucs_weights.shape == (expected_bins,)

        # Check weights sum to ~1.0 at each frequency
        total_weights = mdx_weights + demucs_weights
        assert np.allclose(total_weights, 1.0, atol=0.01)

        # Check low frequencies favor Demucs
        # First 10 bins should have higher Demucs weight
        assert np.mean(demucs_weights[:10]) > 0.4

        # Check high frequencies favor MDX-Net
        # Last 10 bins should have higher MDX weight
        assert np.mean(mdx_weights[-10:]) > 0.6

    def test_blend_spectrograms(self):
        """Test STFT spectrogram blending."""
        # Create mock STFTs
        n_bins = self.n_fft // 2 + 1
        n_frames = 100

        mdx_stft = np.random.randn(n_bins, n_frames) + 1j * np.random.randn(n_bins, n_frames)
        demucs_stft = np.random.randn(n_bins, n_frames) + 1j * np.random.randn(n_bins, n_frames)

        mdx_weights = np.full(n_bins, 0.7)
        demucs_weights = np.full(n_bins, 0.3)

        # Blend
        blended = blend_spectrograms(mdx_stft, demucs_stft, mdx_weights, demucs_weights)

        # Check shape
        assert blended.shape == mdx_stft.shape

        # Check blending is correct (approximately)
        expected = mdx_stft * 0.7 + demucs_stft * 0.3
        assert np.allclose(blended, expected, rtol=0.1)

    def test_blend_vocals(self):
        """Test complete vocal blending pipeline."""
        # Generate test audio
        mdx_vocals = generate_test_audio(duration=1.0, sr=self.sr, freq=500.0)
        demucs_vocals = generate_test_audio(duration=1.0, sr=self.sr, freq=600.0)

        # Blend
        blended = blend_vocals(
            mdx_vocals=mdx_vocals,
            demucs_vocals=demucs_vocals,
            sr=self.sr,
            mdx_ratio=0.7,
            demucs_ratio=0.3
        )

        # Check output shape
        assert len(blended) == len(mdx_vocals)

        # Check output is not just copy of one input
        assert not np.allclose(blended, mdx_vocals)
        assert not np.allclose(blended, demucs_vocals)

    def test_compute_snr(self):
        """Test SNR computation."""
        # Create vocals with high energy
        vocals = generate_test_audio(duration=1.0, sr=self.sr) * 0.8

        # Create quiet accompaniment
        accompaniment = generate_test_audio(duration=1.0, sr=self.sr) * 0.1

        snr = compute_snr(vocals, accompaniment)

        # SNR should be positive (vocals louder than accompaniment)
        assert snr > 0

        # Approximately 18 dB difference (0.8 vs 0.1)
        assert 15 < snr < 25


class TestSeparationResult:
    """Test suite for SeparationResult."""

    def test_separation_result_creation(self):
        """Test creating separation result."""
        vocals = generate_test_audio(duration=1.0, sr=44100)

        result = SeparationResult(
            vocals=vocals,
            sample_rate=44100,
            mdx_ratio_used=0.7,
            demucs_ratio_used=0.3,
            processing_time=5.0
        )

        assert len(result.vocals) == len(vocals)
        assert result.sample_rate == 44100
        assert result.processing_time == 5.0

    def test_print_summary(self):
        """Test summary printing (should not crash)."""
        vocals = generate_test_audio(duration=1.0, sr=44100)

        result = SeparationResult(
            vocals=vocals,
            sample_rate=44100,
            mdx_ratio_used=0.7,
            demucs_ratio_used=0.3,
            processing_time=5.0
        )

        # Should not raise exception
        result.print_summary()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
