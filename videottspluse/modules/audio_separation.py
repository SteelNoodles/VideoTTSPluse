"""Audio/Video separation module using FFmpeg"""

import subprocess
from pathlib import Path
from typing import Optional, Tuple

import ffmpeg
from loguru import logger

from ..config import AudioSeparationConfig


class AudioSeparator:
    """Extract audio from video using FFmpeg"""
    
    def __init__(self, config: AudioSeparationConfig):
        self.config = config
    
    def extract_audio(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None
    ) -> Tuple[str, int, int]:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to input video
            output_path: Path to output audio file (optional)
            
        Returns:
            Tuple of (audio_path, sample_rate, channels)
        """
        video_path = Path(video_path)
        
        if output_path is None:
            output_path = video_path.with_suffix(".wav")
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Extracting audio from {video_path}")
        
        try:
            # Use ffmpeg-python for audio extraction
            stream = ffmpeg.input(str(video_path))
            stream = ffmpeg.output(
                stream,
                str(output_path),
                acodec=self.config.audio_codec,
                ar=self.config.sample_rate,
                ac=self.config.channels,
                vn=None  # Disable video
            )
            ffmpeg.run(stream, overwrite_output=True, quiet=True)
            
            logger.info(f"Audio extracted to {output_path}")
            return str(output_path), self.config.sample_rate, self.config.channels
            
        except ffmpeg.Error as e:
            logger.error(f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}")
            raise
    
    def get_video_info(self, video_path: str | Path) -> dict:
        """Get video file information"""
        video_path = Path(video_path)
        
        try:
            probe = ffmpeg.probe(str(video_path))
            video_info = next(
                (s for s in probe["streams"] if s["codec_type"] == "video"),
                None
            )
            audio_info = next(
                (s for s in probe["streams"] if s["codec_type"] == "audio"),
                None
            )
            
            return {
                "duration": float(probe["format"].get("duration", 0)),
                "video_codec": video_info["codec_name"] if video_info else None,
                "audio_codec": audio_info["codec_name"] if audio_info else None,
                "width": int(video_info["width"]) if video_info else None,
                "height": int(video_info["height"]) if video_info else None,
                "fps": eval(video_info.get("r_frame_rate", "0/1")) if video_info else None,
            }
        except ffmpeg.Error as e:
            logger.error(f"Failed to probe video: {e}")
            return {}
    
    @staticmethod
    def merge_audio_video(
        video_path: str | Path,
        audio_path: str | Path,
        output_path: str | Path,
        audio_volume: float = 1.0
    ) -> str:
        """
        Merge audio with video.
        
        Args:
            video_path: Path to input video
            audio_path: Path to audio to merge
            output_path: Path to output video
            audio_volume: Audio volume (0.0 to 1.0)
            
        Returns:
            Path to output video
        """
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Merging video and audio")
        
        try:
            video_stream = ffmpeg.input(str(video_path))
            audio_stream = ffmpeg.input(str(audio_path))
            
            # Apply volume adjustment
            if audio_volume != 1.0:
                audio_stream = ffmpeg.filter(
                    audio_stream,
                    "volume",
                    audio_volume
                )
            
            stream = ffmpeg.output(
                video_stream,
                audio_stream,
                str(output_path),
                vcodec="copy",
                acodec="aac",
                strict="experimental"
            )
            ffmpeg.run(stream, overwrite_output=True, quiet=True)
            
            logger.info(f"Video with new audio saved to {output_path}")
            return str(output_path)
            
        except ffmpeg.Error as e:
            logger.error(f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}")
            raise
