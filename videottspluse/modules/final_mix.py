"""Final audio synthesis module"""

import numpy as np
from pathlib import Path
from typing import List, Optional

import torch
import torchaudio
from loguru import logger

from ..config import FinalMixConfig
from ..types import Segment


class AudioMixer:
    """Mix TTS audio with original audio"""
    
    def __init__(self, config: FinalMixConfig):
        self.config = config
    
    def mix(
        self,
        segments: List[Segment],
        original_audio_path: str | Path,
        output_path: Optional[str | Path] = None,
        sample_rate: Optional[int] = None
    ) -> str:
        """
        Mix TTS audio with original audio.
        
        Args:
            segments: List of segments with TTS audio
            original_audio_path: Path to original audio
            output_path: Path to save mixed audio
            sample_rate: Output sample rate
            
        Returns:
            Path to mixed audio file
        """
        sample_rate = sample_rate or self.config.sample_rate
        
        logger.info(f"Mixing audio for {len(segments)} segments")
        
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
        
        # Get duration
        total_duration = original_waveform.shape[1] / sample_rate
        
        # Create output buffer
        output_waveform = torch.zeros(1, original_waveform.shape[1])
        
        # Add original audio with volume adjustment
        output_waveform += original_waveform * self.config.original_volume
        
        # Add TTS segments
        for segment in segments:
            if segment.tts_audio_path is None:
                continue
            
            # Load TTS audio
            tts_waveform, tts_sr = torchaudio.load(segment.tts_audio_path)
            
            # Convert to mono
            if tts_waveform.shape[0] > 1:
                tts_waveform = tts_waveform.mean(dim=0, keepdim=True)
            
            # Resample if needed
            if tts_sr != sample_rate:
                tts_waveform = torchaudio.functional.resample(
                    tts_waveform, tts_sr, sample_rate
                )
            
            # Calculate position
            start_sample = int(segment.start * sample_rate)
            end_sample = start_sample + tts_waveform.shape[1]
            
            # Ensure valid range
            if start_sample < 0:
                tts_waveform = tts_waveform[:, -start_sample:]
                start_sample = 0
            
            if end_sample > output_waveform.shape[1]:
                tts_waveform = tts_waveform[:, :output_waveform.shape[1] - start_sample]
                end_sample = output_waveform.shape[1]
            
            if start_sample >= end_sample:
                continue
            
            # Apply fade
            fade_samples = int(self.config.fade_duration * sample_rate)
            tts_waveform = self._apply_fade(
                tts_waveform,
                fade_samples,
                sample_rate
            )
            
            # Add TTS with volume
            tts_audio = tts_waveform * self.config.tts_volume
            
            # Mix at correct position
            actual_end = min(end_sample, output_waveform.shape[1])
            output_waveform[:, start_sample:actual_end] += tts_audio[:, :actual_end - start_sample]
        
        # Normalize to prevent clipping
        max_val = output_waveform.abs().max()
        if max_val > 1.0:
            output_waveform = output_waveform / max_val
        
        # Save output
        if output_path is None:
            output_path = "output/final_audio.wav"
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        torchaudio.save(
            str(output_path),
            output_waveform,
            sample_rate,
            format=self.config.format.upper()
        )
        
        logger.info(f"Mixed audio saved to {output_path}")
        return str(output_path)
    
    def _apply_fade(
        self,
        waveform: torch.Tensor,
        fade_samples: int,
        sample_rate: int
    ) -> torch.Tensor:
        """Apply fade in/out to audio"""
        if fade_samples == 0 or waveform.shape[1] < fade_samples * 2:
            return waveform
        
        # Create fade curve
        fade_curve = torch.ones(waveform.shape[1])
        
        # Fade in
        fade_in = torch.linspace(0, 1, fade_samples)
        fade_curve[:fade_samples] = fade_in
        
        # Fade out
        fade_out = torch.linspace(1, 0, fade_samples)
        fade_curve[-fade_samples:] = fade_out
        
        # Apply
        return waveform * fade_curve.unsqueeze(0)
    
    def create_video_with_audio(
        self,
        video_path: str | Path,
        audio_path: str | Path,
        output_path: Optional[str | Path] = None
    ) -> str:
        """
        Create final video with new audio track.
        
        Args:
            video_path: Path to original video
            audio_path: Path to new audio
            output_path: Path to output video
            
        Returns:
            Path to output video
        """
        import ffmpeg
        
        video_path = Path(video_path)
        
        if output_path is None:
            output_path = video_path.with_stem(video_path.stem + "_dubbed")
        
        output_path = Path(output_path)
        
        logger.info(f"Creating video with new audio: {output_path}")
        
        try:
            # Get video info
            video_stream = ffmpeg.input(str(video_path))
            audio_stream = ffmpeg.input(str(audio_path))
            
            # Merge
            stream = ffmpeg.output(
                video_stream,
                audio_stream,
                str(output_path),
                vcodec="copy",
                acodec="aac",
                strict="experimental"
            )
            
            ffmpeg.run(stream, overwrite_output=True, quiet=True)
            
            logger.info(f"Final video saved to {output_path}")
            return str(output_path)
            
        except ffmpeg.Error as e:
            logger.error(f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}")
            raise
