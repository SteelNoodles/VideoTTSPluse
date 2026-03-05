"""Timeline correction module for TTS alignment"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
from scipy import signal

import torch
import torchaudio
from loguru import logger

from ..config import TimelineCorrectionConfig
from ..types import Segment


class TimelineCorrector:
    """Correct TTS timeline using cross-correlation alignment"""
    
    def __init__(self, config: TimelineCorrectionConfig):
        self.config = config
    
    def correct(
        self,
        segments: List[Segment],
        original_audio_path: str | Path,
        sample_rate: int = 16000
    ) -> List[Segment]:
        """
        Correct TTS segments timeline using original audio.
        
        Args:
            segments: List of segments with TTS audio
            original_audio_path: Path to original audio
            sample_rate: Sample rate for processing
            
        Returns:
            Corrected segments with adjusted timing
        """
        if not self.config.enabled:
            logger.info("Timeline correction disabled, skipping")
            return segments
        
        logger.info(f"Correcting timeline for {len(segments)} segments")
        
        # Load original audio
        original_waveform, sr = torchaudio.load(str(original_audio_path))
        
        # Convert to mono if stereo
        if original_waveform.shape[0] > 1:
            original_waveform = original_waveform.mean(dim=0, keepdim=True)
        
        # Resample if needed
        if sr != sample_rate:
            original_waveform = torchaudio.functional.resample(
                original_waveform, sr, sample_rate
            )
        
        original_audio = original_waveform.squeeze().numpy()
        
        for i, segment in enumerate(segments):
            if segment.tts_audio is None:
                continue
            
            logger.debug(f"Processing segment {i}: {segment.start:.2f}-{segment.end:.2f}")
            
            # Load TTS audio
            tts_audio = self._bytes_to_audio(segment.tts_audio, sample_rate)
            
            # Get original audio segment
            start_sample = int(segment.start * sample_rate)
            end_sample = int(segment.end * sample_rate)
            
            # Ensure valid range
            start_sample = max(0, start_sample)
            end_sample = min(len(original_audio), end_sample)
            
            if end_sample <= start_sample:
                continue
            
            original_segment = original_audio[start_sample:end_sample]
            
            # Calculate optimal shift using cross-correlation
            shift = self._calculate_optimal_shift(
                tts_audio,
                original_segment,
                max_shift_samples=int(self.config.max_shift * sample_rate)
            )
            
            # Apply shift correction
            shift_seconds = shift / sample_rate
            adjusted_start = segment.start + shift_seconds
            adjusted_end = adjusted_start + segment.duration
            
            logger.debug(
                f"Segment {i}: shift={shift_samples_to_time(shift, sample_rate):.3f}s, "
                f"original={segment.start:.3f}-{segment.end:.3f}, "
                f"adjusted={adjusted_start:.3f}-{adjusted_end:.3f}"
            )
            
            # Update segment timing
            segment.start = max(0, adjusted_start)
            segment.end = adjusted_end
        
        logger.info("Timeline correction complete")
        return segments
    
    def _bytes_to_audio(self, audio_bytes: bytes, sample_rate: int) -> np.ndarray:
        """Convert audio bytes to numpy array"""
        import io
        import soundfile as sf
        
        # Save bytes to temporary buffer
        buffer = io.BytesIO(audio_bytes)
        
        # Read audio
        audio, sr = sf.read(buffer)
        
        # Convert to mono if needed
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        
        # Resample if needed
        if sr != sample_rate:
            num_samples = int(len(audio) * sample_rate / sr)
            audio = signal.resample(audio, num_samples)
        
        return audio.astype(np.float32)
    
    def _calculate_optimal_shift(
        self,
        tts_audio: np.ndarray,
        original_audio: np.ndarray,
        max_shift_samples: int
    ) -> int:
        """
        Calculate optimal time shift using cross-correlation.
        
        Args:
            tts_audio: TTS generated audio
            original_audio: Original audio segment
            max_shift_samples: Maximum shift allowed
            
        Returns:
            Optimal shift in samples
        """
        # Normalize audio
        tts_audio = (tts_audio - np.mean(tts_audio)) / (np.std(tts_audio) + 1e-8)
        original_audio = (original_audio - np.mean(original_audio)) / (np.std(original_audio) + 1e-8)
        
        # Pad to avoid boundary effects
        tts_audio = np.pad(tts_audio, (0, max_shift_samples), mode='constant')
        original_audio = np.pad(original_audio, (max_shift_samples, max_shift_samples), mode='constant')
        
        # Compute cross-correlation
        correlation = signal.correlate(original_audio, tts_audio, mode='full')
        
        # Find peak
        lags = signal.correlation_lags(len(original_audio), len(tts_audio), mode='full')
        
        # Limit search range
        valid_mask = np.abs(lags) <= max_shift_samples
        lags = lags[valid_mask]
        correlation = correlation[valid_mask]
        
        # Find best shift
        best_idx = np.argmax(correlation)
        best_shift = lags[best_idx]
        
        return int(best_shift)


def shift_samples_to_time(shift: int, sample_rate: int) -> float:
    """Convert shift in samples to time in seconds"""
    return shift / sample_rate
