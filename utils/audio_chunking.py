"""
Audio chunking utilities for processing long audio files.

Provides functions to split long audio into overlapping chunks and merge
the processed results with crossfading to avoid boundary artifacts.
"""
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


def split_audio_into_chunks(
    audio: np.ndarray,
    sr: int,
    chunk_duration: float = 1800.0,  # 30 minutes
    overlap_duration: float = 10.0,  # 10 seconds overlap
    min_chunk_duration: float = 1800.0  # Don't split if shorter than this
) -> List[Tuple[np.ndarray, float, float]]:
    """
    Split audio into evenly-sized overlapping chunks.

    Args:
        audio: Audio signal (samples,) or (channels, samples)
        sr: Sample rate
        chunk_duration: Target chunk length in seconds (default: 30 minutes)
        overlap_duration: Overlap between chunks in seconds (default: 10s)
        min_chunk_duration: Minimum duration to trigger chunking (default: 30min)

    Returns:
        List of (chunk_audio, start_time, end_time) tuples
        - chunk_audio: Audio chunk
        - start_time: Start time in seconds (for reference)
        - end_time: End time in seconds (for reference)

    Note:
        Chunks are evenly distributed. For example:
        - 31min → 15.5min + 15.5min (not 30min + 1min)
        - 61min → 20.33min + 20.33min + 20.34min (not 30min + 30min + 1min)
    """
    import math

    # Get audio duration
    if audio.ndim == 1:
        total_samples = len(audio)
    else:
        total_samples = audio.shape[1]

    total_duration = total_samples / sr

    # Don't chunk if audio is shorter than minimum duration
    if total_duration < min_chunk_duration:
        logger.info(f"Audio duration ({total_duration:.1f}s) < minimum ({min_chunk_duration:.1f}s) - no chunking needed")
        return [(audio, 0.0, total_duration)]

    # Calculate number of chunks needed (evenly distributed)
    num_chunks = math.ceil(total_duration / chunk_duration)

    # Calculate actual chunk duration (equal distribution)
    actual_chunk_duration = total_duration / num_chunks
    actual_chunk_samples = int(actual_chunk_duration * sr)
    overlap_samples = int(overlap_duration * sr)

    chunks = []

    logger.info(f"Splitting {total_duration:.1f}s audio into {num_chunks} evenly-sized chunks of ~{actual_chunk_duration/60:.1f}min with {overlap_duration}s overlap")

    for i in range(num_chunks):
        # Calculate chunk boundaries
        start_sample = int(i * actual_chunk_duration * sr)

        if i == num_chunks - 1:
            # Last chunk: extend to the end
            end_sample = total_samples
        else:
            # Middle chunks: include overlap for smooth merging
            end_sample = min(start_sample + actual_chunk_samples + overlap_samples, total_samples)

        # Extract chunk
        if audio.ndim == 1:
            chunk = audio[start_sample:end_sample]
        else:
            chunk = audio[:, start_sample:end_sample]

        # Calculate time boundaries
        start_time = start_sample / sr
        end_time = end_sample / sr

        chunks.append((chunk, start_time, end_time))

        logger.debug(f"Chunk {i+1}/{num_chunks}: {start_time:.1f}s - {end_time:.1f}s ({(end_sample-start_sample)/sr:.1f}s)")

    logger.info(f"Created {len(chunks)} evenly-sized chunks")
    return chunks


def merge_chunks_with_crossfade(
    chunks: List[Tuple[np.ndarray, float, float]],
    sr: int,
    crossfade_duration: float = 5.0  # 5 seconds crossfade
) -> np.ndarray:
    """
    Merge overlapping audio chunks with crossfade blending.

    Args:
        chunks: List of (chunk_audio, start_time, end_time) tuples
        sr: Sample rate
        crossfade_duration: Crossfade duration in seconds (default: 5s)

    Returns:
        Merged audio signal
    """
    if len(chunks) == 0:
        raise ValueError("No chunks to merge")

    if len(chunks) == 1:
        logger.info("Single chunk - no merging needed")
        return chunks[0][0]

    logger.info(f"Merging {len(chunks)} chunks with {crossfade_duration}s crossfade")

    # Get audio shape
    first_chunk = chunks[0][0]
    is_stereo = first_chunk.ndim == 2

    # Calculate total output length
    last_chunk_audio, _, end_time = chunks[-1]
    total_samples = int(end_time * sr)

    # Initialize output array
    if is_stereo:
        merged = np.zeros((first_chunk.shape[0], total_samples), dtype=np.float32)
    else:
        merged = np.zeros(total_samples, dtype=np.float32)

    crossfade_samples = int(crossfade_duration * sr)

    for i, (chunk, start_time, end_time) in enumerate(chunks):
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        chunk_length = end_sample - start_sample

        if i == 0:
            # First chunk: no crossfade at start
            if is_stereo:
                merged[:, start_sample:end_sample] = chunk
            else:
                merged[start_sample:end_sample] = chunk

            logger.debug(f"Chunk {i+1}: Direct copy (first chunk)")

        else:
            # Subsequent chunks: crossfade with previous chunk
            # The overlap region is at the start of this chunk

            # Calculate crossfade region
            fade_start = start_sample
            fade_end = min(start_sample + crossfade_samples, end_sample)
            fade_length = fade_end - fade_start

            # Create fade curves
            fade_out = np.linspace(1, 0, fade_length)
            fade_in = np.linspace(0, 1, fade_length)

            # Apply crossfade in overlap region
            if is_stereo:
                for ch in range(chunk.shape[0]):
                    # Fade out existing audio
                    merged[ch, fade_start:fade_end] *= fade_out
                    # Fade in new chunk
                    merged[ch, fade_start:fade_end] += chunk[ch, :fade_length] * fade_in

                # Copy rest of chunk (after crossfade region)
                if fade_end < end_sample:
                    chunk_offset = fade_length
                    merged[:, fade_end:end_sample] = chunk[:, chunk_offset:chunk_offset + (end_sample - fade_end)]
            else:
                # Fade out existing audio
                merged[fade_start:fade_end] *= fade_out
                # Fade in new chunk
                merged[fade_start:fade_end] += chunk[:fade_length] * fade_in

                # Copy rest of chunk (after crossfade region)
                if fade_end < end_sample:
                    chunk_offset = fade_length
                    merged[fade_end:end_sample] = chunk[chunk_offset:chunk_offset + (end_sample - fade_end)]

            logger.debug(f"Chunk {i+1}: Crossfade {crossfade_duration}s at {start_time:.1f}s")

    logger.info("✓ Chunks merged successfully")
    return merged


def get_chunk_info(
    audio_duration: float,
    chunk_duration: float = 1800.0,
    overlap_duration: float = 10.0,
    min_chunk_duration: float = 1800.0
) -> dict:
    """
    Get information about how audio will be chunked without actually chunking.

    Args:
        audio_duration: Total audio duration in seconds
        chunk_duration: Target chunk length in seconds
        overlap_duration: Overlap between chunks in seconds
        min_chunk_duration: Minimum duration to trigger chunking

    Returns:
        Dictionary with chunking information:
        - will_chunk: bool
        - num_chunks: int
        - chunk_boundaries: List of (start, end) tuples in seconds

    Note:
        Chunks are evenly distributed. For example:
        - 31min → 15.5min + 15.5min (not 30min + 1min)
        - 61min → 20.33min + 20.33min + 20.34min (not 30min + 30min + 1min)
    """
    import math

    if audio_duration < min_chunk_duration:
        return {
            'will_chunk': False,
            'num_chunks': 1,
            'chunk_boundaries': [(0.0, audio_duration)]
        }

    # Calculate number of chunks needed (evenly distributed)
    num_chunks = math.ceil(audio_duration / chunk_duration)

    # Calculate actual chunk duration (equal distribution)
    actual_chunk_duration = audio_duration / num_chunks

    # Calculate boundaries
    boundaries = []
    for i in range(num_chunks):
        start_time = i * actual_chunk_duration

        if i == num_chunks - 1:
            # Last chunk: extend to the end
            end_time = audio_duration
        else:
            # Middle chunks: include overlap
            end_time = min(start_time + actual_chunk_duration + overlap_duration, audio_duration)

        boundaries.append((start_time, end_time))

    return {
        'will_chunk': True,
        'num_chunks': len(boundaries),
        'chunk_boundaries': boundaries
    }


def create_crossfade_curves(
    fade_length: int,
    curve_type: str = 'cosine'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create fade in/out curves optimized for audio quality.

    Args:
        fade_length: Number of samples in crossfade region
        curve_type: 'linear' or 'cosine' (recommended for audio)

    Returns:
        (fade_out, fade_in) curves that sum to 1.0 (constant power)

    Note:
        Cosine-squared crossfade provides equal power and smoother transitions
        compared to linear crossfade, preventing amplitude dips at the center.
    """
    if curve_type == 'cosine':
        # Cosine-squared crossfade (equal power, smoother transition)
        # cos²(t) + sin²(t) = 1 → no amplitude dip
        t = np.linspace(0, np.pi / 2, fade_length)
        fade_out = np.cos(t) ** 2  # 1 → 0
        fade_in = np.sin(t) ** 2   # 0 → 1
    else:
        # Linear crossfade (simpler but can cause amplitude dips)
        fade_out = np.linspace(1, 0, fade_length)
        fade_in = np.linspace(0, 1, fade_length)

    return fade_out, fade_in


def validate_chunk_compatibility(
    chunk1: np.ndarray,
    chunk2: np.ndarray,
    sr: int
) -> bool:
    """
    Check if chunks are compatible for concatenation.

    Args:
        chunk1: First audio chunk
        chunk2: Second audio chunk
        sr: Sample rate (for logging)

    Returns:
        True if chunks are safe to merge, False otherwise
    """
    # Check channel count matches
    if chunk1.ndim != chunk2.ndim:
        logger.error(f"Channel count mismatch: {chunk1.ndim}D vs {chunk2.ndim}D")
        return False

    if chunk1.ndim == 2 and chunk1.shape[0] != chunk2.shape[0]:
        logger.error(f"Stereo channel count mismatch: {chunk1.shape[0]} vs {chunk2.shape[0]}")
        return False

    # Check for NaN or Inf values
    if not np.isfinite(chunk1).all():
        logger.error("Chunk 1 contains NaN or Inf values")
        return False

    if not np.isfinite(chunk2).all():
        logger.error("Chunk 2 contains NaN or Inf values")
        return False

    # Check amplitude sanity (prevent extreme values)
    max_amp = max(np.abs(chunk1).max(), np.abs(chunk2).max())
    if max_amp > 10.0:  # Unlikely for normalized audio
        logger.warning(f"Unusual amplitude detected: {max_amp:.2f}")

    return True


def append_chunk_with_crossfade(
    merged_audio: np.ndarray,
    new_chunk: np.ndarray,
    sr: int,
    crossfade_duration: float = 5.0
) -> np.ndarray:
    """
    Incrementally append chunk with crossfade blending.

    Memory-efficient: Returns new merged array without accumulating chunks in list.

    Args:
        merged_audio: Accumulated audio so far (channels, samples) or (samples,)
        new_chunk: New chunk to append (includes overlap region at start)
        sr: Sample rate
        crossfade_duration: Crossfade duration in seconds

    Returns:
        Extended merged audio with new chunk blended in

    Note:
        The new chunk overlaps with the END of merged_audio.
        Crossfade region: last crossfade_samples of merged, first crossfade_samples of chunk
    """
    crossfade_samples = int(crossfade_duration * sr)

    # Detect stereo vs mono
    is_stereo = merged_audio.ndim == 2

    # Get lengths
    if is_stereo:
        merged_length = merged_audio.shape[1]
        chunk_length = new_chunk.shape[1]
        channels = merged_audio.shape[0]
    else:
        merged_length = len(merged_audio)
        chunk_length = len(new_chunk)

    # Validate compatibility
    if not validate_chunk_compatibility(merged_audio, new_chunk, sr):
        raise ValueError("Chunks are incompatible for merging")

    # Adjust crossfade length if necessary
    if crossfade_samples > merged_length:
        logger.warning(
            f"Crossfade duration ({crossfade_duration}s) exceeds merged audio length "
            f"({merged_length/sr:.2f}s) - reducing to {merged_length/sr:.2f}s"
        )
        crossfade_samples = merged_length

    if crossfade_samples > chunk_length:
        logger.warning(
            f"Crossfade duration ({crossfade_duration}s) exceeds chunk length "
            f"({chunk_length/sr:.2f}s) - reducing to {chunk_length/sr:.2f}s"
        )
        crossfade_samples = chunk_length

    # Create crossfade curves (equal power)
    fade_out, fade_in = create_crossfade_curves(crossfade_samples, curve_type='cosine')

    # Calculate output length
    # merged_length - crossfade_samples (overlap removed) + chunk_length
    output_length = merged_length - crossfade_samples + chunk_length

    # Allocate output
    if is_stereo:
        output = np.zeros((channels, output_length), dtype=np.float32)
    else:
        output = np.zeros(output_length, dtype=np.float32)

    # Copy non-overlapping part of merged audio
    overlap_start_in_merged = merged_length - crossfade_samples

    if is_stereo:
        # Copy everything before overlap
        output[:, :overlap_start_in_merged] = merged_audio[:, :overlap_start_in_merged]

        # Crossfade in overlap region
        for ch in range(channels):
            output[ch, overlap_start_in_merged:merged_length] = (
                merged_audio[ch, overlap_start_in_merged:] * fade_out +
                new_chunk[ch, :crossfade_samples] * fade_in
            )

        # Append rest of new chunk (after crossfade)
        output[:, merged_length:] = new_chunk[:, crossfade_samples:]
    else:
        # Mono version
        output[:overlap_start_in_merged] = merged_audio[:overlap_start_in_merged]

        output[overlap_start_in_merged:merged_length] = (
            merged_audio[overlap_start_in_merged:] * fade_out +
            new_chunk[:crossfade_samples] * fade_in
        )

        output[merged_length:] = new_chunk[crossfade_samples:]

    logger.debug(
        f"Appended chunk: merged {merged_length/sr:.1f}s + chunk {chunk_length/sr:.1f}s "
        f"= {output_length/sr:.1f}s (crossfade: {crossfade_samples/sr:.1f}s)"
    )

    return output
