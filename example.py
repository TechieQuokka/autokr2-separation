"""
Example usage of SourceSeparator module.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.source_separator import SourceSeparator
from config.separation_config import SeparationConfig, EnsembleConfig
import numpy as np
import soundfile as sf


def create_sample_audio(output_path='sample_mix.wav', duration=5.0, sr=44100):
    """Create a sample mixed audio file for testing."""
    t = np.linspace(0, duration, int(sr * duration))

    # Simulate vocals (mid frequencies)
    vocals = np.sin(2 * np.pi * 440 * t)  # A4 note
    vocals += np.sin(2 * np.pi * 550 * t) * 0.5  # Harmonic

    # Simulate bass (low frequency)
    bass = np.sin(2 * np.pi * 100 * t) * 0.4

    # Simulate cymbals (high frequency)
    cymbals = np.random.randn(len(t)) * 0.1
    # High-pass filter
    from scipy import signal
    sos = signal.butter(4, 4000, 'hp', fs=sr, output='sos')
    cymbals = signal.sosfilt(sos, cymbals)

    # Mix
    mix = vocals + bass + cymbals

    # Normalize
    mix = mix / np.max(np.abs(mix)) * 0.8

    # Save
    sf.write(output_path, mix, sr)
    print(f"✓ Sample audio created: {output_path}")
    print(f"  Duration: {duration:.1f}s, Sample rate: {sr} Hz")
    return output_path


def example_basic_separation():
    """Example 1: Basic vocal separation."""
    print("\n" + "=" * 70)
    print("Example 1: Basic Vocal Separation")
    print("=" * 70)

    # Create sample audio
    sample_path = create_sample_audio()

    # Initialize separator with default configuration
    print("\nInitializing separator...")
    separator = SourceSeparator()

    # Run separation
    print("\nRunning separation...")
    result = separator.separate(
        input_path=sample_path,
        output_path='vocals_basic.wav'
    )

    print("\n✓ Example 1 completed!")
    print(f"  Output: vocals_basic.wav")


def example_custom_ratios():
    """Example 2: Separation with custom model ratios."""
    print("\n" + "=" * 70)
    print("Example 2: Custom Model Ratios")
    print("=" * 70)

    sample_path = 'sample_mix.wav'
    if not os.path.exists(sample_path):
        sample_path = create_sample_audio()

    # Create custom configuration
    config = SeparationConfig(
        ensemble=EnsembleConfig(
            mdx_ratio=0.8,      # Favor MDX-Net (better for high freq)
            demucs_ratio=0.2    # Lower Demucs weight
        )
    )

    print(f"\nCustom ratios:")
    print(f"  MDX-Net: {config.ensemble.mdx_ratio*100:.0f}%")
    print(f"  Demucs: {config.ensemble.demucs_ratio*100:.0f}%")

    separator = SourceSeparator(config=config)

    result = separator.separate(
        input_path=sample_path,
        output_path='vocals_custom.wav'
    )

    print("\n✓ Example 2 completed!")
    print(f"  Output: vocals_custom.wav")


def example_with_preanalysis():
    """Example 3: Using pre-analysis configuration."""
    print("\n" + "=" * 70)
    print("Example 3: Pre-Analysis Integration")
    print("=" * 70)

    sample_path = 'sample_mix.wav'
    if not os.path.exists(sample_path):
        sample_path = create_sample_audio()

    # Simulate pre-analysis result
    import json
    preanalysis_config = {
        "source_separation": {
            "mdx_ratio": 0.65,
            "demucs_ratio": 0.35,
            "reason": "Moderate BGM intensity"
        },
        "noise_reduction": {
            "strength": 0.8
        }
    }

    # Save to JSON
    config_path = 'sample_preanalysis.json'
    with open(config_path, 'w') as f:
        json.dump(preanalysis_config, f, indent=2)

    print(f"\n✓ Created pre-analysis config: {config_path}")

    # Load separator from pre-analysis
    separator = SourceSeparator.from_preanalysis(config_path)

    result = separator.separate(
        input_path=sample_path,
        output_path='vocals_preanalysis.wav'
    )

    print("\n✓ Example 3 completed!")
    print(f"  Output: vocals_preanalysis.wav")


def example_save_intermediate():
    """Example 4: Save intermediate model outputs."""
    print("\n" + "=" * 70)
    print("Example 4: Save Intermediate Outputs")
    print("=" * 70)

    sample_path = 'sample_mix.wav'
    if not os.path.exists(sample_path):
        sample_path = create_sample_audio()

    separator = SourceSeparator()

    result = separator.separate(
        input_path=sample_path,
        output_path='vocals_full.wav',
        save_intermediate=True  # Save MDX and Demucs outputs separately
    )

    print("\n✓ Example 4 completed!")
    print(f"  Main output: vocals_full.wav")
    print(f"  MDX-Net output: vocals_full_mdx.wav")
    print(f"  Demucs output: vocals_full_demucs.wav")
    print(f"  Accompaniment: vocals_full_accompaniment.wav")


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("Source Separation Examples")
    print("=" * 70)

    try:
        # Run examples
        example_basic_separation()
        example_custom_ratios()
        example_with_preanalysis()
        example_save_intermediate()

        print("\n" + "=" * 70)
        print("All examples completed successfully!")
        print("=" * 70)

        print("\nGenerated files:")
        print("  - sample_mix.wav (input)")
        print("  - vocals_basic.wav")
        print("  - vocals_custom.wav")
        print("  - vocals_preanalysis.wav")
        print("  - vocals_full.wav + intermediate files")
        print("  - sample_preanalysis.json")

    except Exception as e:
        print(f"\n✗ Error running examples: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
