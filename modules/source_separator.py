"""
Main source separator module with CLI interface.

Provides high-level API and command-line interface for vocal separation
using MDX-Net + Demucs ensemble.
"""
import numpy as np
import sys
import os
import json
import logging
from pathlib import Path
from typing import Optional, Union

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.ensemble import VocalEnsemble
from modules.mdx_model import MDXNetModel, ModelLoadError
from modules.demucs_model import DemucsModel
from config.separation_config import (
    SeparationConfig,
    SeparationResult,
    EnsembleConfig,
    ModelConfig
)
from utils.audio_io import load_audio, save_audio
from utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


class SourceSeparator:
    """
    High-level source separation interface.

    Combines MDX-Net and Demucs models with intelligent ensemble for
    optimal vocal separation.
    """

    def __init__(
        self,
        config: Optional[SeparationConfig] = None,
        allow_mock: bool = False
    ):
        """
        Initialize source separator.

        Args:
            config: Separation configuration (uses defaults if None)
            allow_mock: Allow MDX-Net mock fallback (for testing only)

        Raises:
            ModelLoadError: If model loading fails
        """
        self.config = config or SeparationConfig()

        # Initialize models
        logger.info("Initializing source separation models...")
        print("\nInitializing source separation models...")
        print("-" * 60)

        try:
            self.mdx_model = MDXNetModel(
                model_name=self.config.mdx_config.model_name,
                device=self.config.mdx_config.device,
                allow_mock=allow_mock
            )

            self.demucs_model = DemucsModel(
                model_name=self.config.demucs_config.model_name,
                device=self.config.demucs_config.device
            )

            # Initialize ensemble
            self.ensemble = VocalEnsemble(
                mdx_model=self.mdx_model,
                demucs_model=self.demucs_model,
                config=self.config.ensemble
            )

            logger.info("Source separator initialization complete")
            print("-" * 60)
            print("✓ Source separator ready\n")

        except ModelLoadError as e:
            logger.error(f"Failed to initialize models: {e}")
            raise

    def separate(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        save_intermediate: bool = False
    ) -> SeparationResult:
        """
        Separate vocals from audio file.

        Args:
            input_path: Path to input audio file
            output_path: Path to save vocals (optional)
            save_intermediate: Whether to save intermediate results

        Returns:
            SeparationResult object
        """
        # Load audio
        print(f"\nLoading audio: {input_path}")
        audio, sr = load_audio(str(input_path), sr=self.config.sample_rate)

        # Run separation
        print("\nRunning source separation...")
        result = self.ensemble.separate_with_result(
            audio=audio,
            sr=sr,
            save_intermediate=save_intermediate or self.config.save_intermediate
        )

        # Print summary
        result.print_summary()

        # Save output if path provided
        if output_path:
            result.save(
                output_path=str(output_path),
                save_intermediate=save_intermediate or self.config.save_intermediate,
                input_path=str(input_path)
            )

        return result

    @classmethod
    def from_preanalysis(
        cls,
        preanalysis_json: Union[str, Path]
    ) -> 'SourceSeparator':
        """
        Create separator from pre-analysis configuration.

        Args:
            preanalysis_json: Path to pre-analysis JSON file

        Returns:
            SourceSeparator instance with optimized configuration
        """
        with open(preanalysis_json, 'r') as f:
            preanalysis_config = json.load(f)

        config = SeparationConfig.from_preanalysis(preanalysis_config)

        print(f"✓ Loaded pre-analysis configuration from: {preanalysis_json}")
        print(f"  MDX ratio: {config.ensemble.mdx_ratio:.2f}")
        print(f"  Demucs ratio: {config.ensemble.demucs_ratio:.2f}")

        return cls(config=config)


def main():
    """Command-line interface for source separation."""
    import argparse

    # Setup logging first
    setup_logging(level='INFO')

    parser = argparse.ArgumentParser(
        description='Audio Source Separation (MDX-Net + Demucs Ensemble)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (default ratios: MDX 70%, Demucs 30%)
  python source_separator.py input.wav --output vocals.wav

  # Use pre-analysis configuration
  python source_separator.py input.wav --config ../analysis/input.json --output vocals.wav

  # Manual ratio adjustment
  python source_separator.py input.wav --mdx-ratio 0.65 --demucs-ratio 0.35 --output vocals.wav

  # Save intermediate outputs for inspection
  python source_separator.py input.wav --output vocals.wav --save-intermediate

  # Specify device
  python source_separator.py input.wav --output vocals.wav --device cuda

Pre-Analysis Integration:
  1. Run pre-analysis: python ../analysis/modules/pre_analyzer.py input.wav
  2. Use generated config: python source_separator.py input.wav --config input.json --output vocals.wav

Output Files:
  - vocals.wav: Final blended vocals
  - vocals_accompaniment.wav: Separated accompaniment (if saved)
  - vocals_mdx.wav: MDX-Net vocals only (if --save-intermediate)
  - vocals_demucs.wav: Demucs vocals only (if --save-intermediate)
        """)

    parser.add_argument(
        'input',
        type=str,
        help='Input audio file path'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='Output vocals file path'
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        help='Pre-analysis JSON configuration file'
    )
    parser.add_argument(
        '--mdx-ratio',
        type=float,
        default=None,
        help='MDX-Net weight ratio (0.0-1.0, default: 0.7)'
    )
    parser.add_argument(
        '--demucs-ratio',
        type=float,
        default=None,
        help='Demucs weight ratio (0.0-1.0, default: 0.3)'
    )
    parser.add_argument(
        '--save-intermediate',
        action='store_true',
        help='Save intermediate model outputs'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['auto', 'cpu', 'cuda'],
        default='auto',
        help='Device to run models on (default: auto)'
    )
    parser.add_argument(
        '--sample-rate',
        type=int,
        default=44100,
        help='Target sample rate (default: 44100)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging (DEBUG level)'
    )
    parser.add_argument(
        '--log-file',
        type=str,
        help='Write logs to file'
    )

    args = parser.parse_args()

    # Update logging level if verbose
    if args.verbose:
        setup_logging(level='DEBUG', log_file=args.log_file)
    elif args.log_file:
        setup_logging(level='INFO', log_file=args.log_file)

    # Validate input file
    if not Path(args.input).exists():
        logger.error(f"Input file not found: {args.input}")
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Create separator
    if args.config:
        # Load from pre-analysis configuration
        separator = SourceSeparator.from_preanalysis(args.config)

        # Override ratios if specified
        if args.mdx_ratio is not None or args.demucs_ratio is not None:
            mdx = args.mdx_ratio if args.mdx_ratio is not None else separator.config.ensemble.mdx_ratio
            demucs = args.demucs_ratio if args.demucs_ratio is not None else separator.config.ensemble.demucs_ratio
            separator.ensemble.update_ratios(mdx, demucs)
            print(f"✓ Ratios overridden: MDX {mdx:.2f}, Demucs {demucs:.2f}")

    else:
        # Create with manual configuration
        ensemble_config = EnsembleConfig()

        if args.mdx_ratio is not None or args.demucs_ratio is not None:
            mdx = args.mdx_ratio if args.mdx_ratio is not None else 0.7
            demucs = args.demucs_ratio if args.demucs_ratio is not None else 0.3

            # Normalize ratios
            total = mdx + demucs
            if total > 0:
                mdx = mdx / total
                demucs = demucs / total

            ensemble_config.mdx_ratio = mdx
            ensemble_config.demucs_ratio = demucs

        config = SeparationConfig(
            ensemble=ensemble_config,
            sample_rate=args.sample_rate,
            save_intermediate=args.save_intermediate,
            mdx_config=ModelConfig(
                model_name='UVR-MDX-NET-Inst_HQ_3',
                device=args.device
            ),
            demucs_config=ModelConfig(
                model_name='htdemucs_ft',
                device=args.device
            )
        )

        separator = SourceSeparator(config=config)

    # Run separation
    try:
        result = separator.separate(
            input_path=args.input,
            output_path=args.output,
            save_intermediate=args.save_intermediate
        )

        print("\n✓ Separation completed successfully!")
        print(f"  Output: {args.output}")

        if args.save_intermediate:
            output_dir = Path(args.output).parent
            output_stem = Path(args.output).stem
            print(f"  Intermediate files saved in: {output_dir}")

    except Exception as e:
        print(f"\n✗ Error during separation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
