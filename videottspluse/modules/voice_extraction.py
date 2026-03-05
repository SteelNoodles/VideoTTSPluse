"""Voice reference extraction module"""

import numpy as np
import soundfile as sf
from pathlib import Path
from typing import List, Optional

import torchaudio
import torch
from loguru import logger

from ..config import VoiceExtractionConfig
from ..types import Speaker, Segment


class VoiceExtractor:
    """Extract reference voice samples for each speaker"""
    
    def __init__(self, config: VoiceExtractionConfig):
        self.config = config
    
    def extract_references(
        self,
        audio_path: str | Path,
        speakers: List[Speaker],
        output_dir: Optional[str | Path] = None
    ) -> List[Speaker]:
        """
        Extract reference voice samples for each speaker.
        
        Args:
            audio_path: Path to full audio file
            speakers: List of speakers with their segments
            output_dir: Directory to save reference audio files
            
        Returns:
            Updated speakers with reference audio
        """
        audio_path = Path(audio_path)
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Extracting voice references for {len(speakers)} speakers")
        
        # Load full audio
        waveform, sample_rate = torchaudio.load(str(audio_path))
        
        for speaker in speakers:
            logger.info(f"Processing speaker: {speaker.name}")
            
            # Get speaker's segments
            speaker_segments = speaker.segments
            
            if not speaker_segments:
                logger.warning(f"No segments found for speaker {speaker.name}")
                continue
            
            # Extract reference audio from best segments
            reference_audio = self._extract_best_segments(
                waveform,
                sample_rate,
                speaker_segments,
                self.config.max_reference_duration,
                self.config.min_quality_score
            )
            
            # Save reference audio
            if output_dir:
                ref_path = output_dir / f"reference_{speaker.name}.wav"
                torchaudio.save(
                    str(ref_path),
                    reference_audio,
                    sample_rate
                )
                speaker.reference_audio_path = str(ref_path)
                logger.info(f"Saved reference audio to {ref_path}")
            
            # Store as tensor
            speaker.reference_audio = reference_audio
        
        return speakers
    
    def _extract_best_segments(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        segments: List[Segment],
        max_duration: float,
        min_quality: float
    ) -> torch.Tensor:
        """
        Extract the best quality segments for voice reference.
        
        Args:
            waveform: Full audio waveform
            sample_rate: Audio sample rate
            segments: List of segments for this speaker
            max_duration: Maximum duration to extract
            min_quality: Minimum quality score
            
        Returns:
            Extracted reference audio
        """
        # Sort segments by duration (prefer longer segments)
        sorted_segments = sorted(
            segments,
            key=lambda s: s.duration,
            reverse=True
        )
        
        # Collect audio from best segments
        collected_samples = 0
        max_samples = int(max_duration * sample_rate)
        reference_chunks = []
        
        for segment in sorted_segments:
            if collected_samples >= max_samples:
                break
            
            # Extract segment
            start_sample = int(segment.start * sample_rate)
            end_sample = int(segment.end * sample_rate)
            
            # Ensure valid range
            start_sample = max(0, start_sample)
            end_sample = min(waveform.shape[1], end_sample)
            
            if end_sample <= start_sample:
                continue
            
            chunk = waveform[:, start_sample:end_sample]
            reference_chunks.append(chunk)
            collected_samples += chunk.shape[1]
        
        if not reference_chunks:
            # Return silence if no valid segments
            return torch.zeros(1, max_samples)
        
        # Concatenate chunks
        reference = torch.cat(reference_chunks, dim=1)
        
        # Truncate to max duration
        if reference.shape[1] > max_samples:
            reference = reference[:, :max_samples]
        
        return reference
    
    def analyze_voice_quality(
        self,
        audio: torch.Tensor,
        sample_rate: int
    ) -> float:
        """
        Analyze voice audio quality.
        
        Args:
            audio: Audio tensor
            sample_rate: Sample rate
            
        Returns:
            Quality score (0.0 to 1.0)
        """
        # Simple energy-based quality estimation
        # In practice, use more sophisticated methods
        
        if audio.shape[1] == 0:
            return 0.0
        
        # Calculate RMS energy
        rms = torch.sqrt(torch.mean(audio ** 2))
        
        # Normalize to 0-1 range (assuming typical speech levels)
        quality = min(1.0, rms * 10)
        
        return quality.item()
