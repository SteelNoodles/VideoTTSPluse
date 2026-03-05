"""Subtitle generation module"""

from pathlib import Path
from typing import List, Optional
from datetime import timedelta

from loguru import logger

from ..config import SubtitleConfig
from ..types import Segment, Speaker


class SubtitleGenerator:
    """Generate subtitles with speaker labels"""
    
    def __init__(self, config: SubtitleConfig):
        self.config = config
    
    def generate(
        self,
        segments: List[Segment],
        speakers: List[Speaker],
        output_path: Optional[str | Path] = None,
        format: Optional[str] = None
    ) -> str:
        """
        Generate subtitle file with speaker labels.
        
        Args:
            segments: List of segments with text and speaker info
            speakers: List of speakers
            output_path: Path to save subtitle file
            format: Output format (srt, vtt, ass)
            
        Returns:
            Subtitle content as string
        """
        format = format or self.config.format
        
        logger.info(f"Generating {format.upper()} subtitles for {len(segments)} segments")
        
        # Generate subtitle content based on format
        if format == "srt":
            content = self._generate_srt(segments)
        elif format == "vtt":
            content = self._generate_vtt(segments)
        elif format == "ass":
            content = self._generate_ass(segments)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        # Save to file if output_path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(content)
            
            logger.info(f"Subtitles saved to {output_path}")
        
        return content
    
    def _generate_srt(self, segments: List[Segment]) -> str:
        """Generate SRT format subtitles"""
        lines = []
        
        for i, segment in enumerate(segments, 1):
            # Subtitle index
            lines.append(str(i))
            
            # Timecode: HH:MM:SS,mmm --> HH:MM:SS,mmm
            start_time = self._format_srt_time(segment.start)
            end_time = self._format_srt_time(segment.end)
            lines.append(f"{start_time} --> {end_time}")
            
            # Text with speaker label
            text = self._format_text(segment)
            lines.append(text)
            
            lines.append("")  # Empty line between subtitles
        
        return "\n".join(lines)
    
    def _generate_vtt(self, segments: List[Segment]) -> str:
        """Generate WebVTT format subtitles"""
        lines = ["WEBVTT", ""]  # Header
        
        for segment in segments:
            # Timecode: HH:MM:SS.mmm --> HH:MM:SS.mmm
            start_time = self._format_vtt_time(segment.start)
            end_time = self._format_vtt_time(segment.end)
            lines.append(f"{start_time} --> {end_time}")
            
            # Text with speaker label
            text = self._format_text(segment)
            lines.append(text)
            
            lines.append("")  # Empty line between subtitles
        
        return "\n".join(lines)
    
    def _generate_ass(self, segments: List[Segment]) -> str:
        """Generate ASS/SSA format subtitles"""
        lines = [
            "[Script Info]",
            "ScriptType: v4.00+",
            "PlayResX: 1920",
            "PlayResY: 1080",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
        
        for segment in segments:
            start_time = self._format_ass_time(segment.start)
            end_time = self._format_ass_time(segment.end)
            
            text = self._format_text(segment).replace("\n", "\\N")
            
            # Speaker as style name or empty
            speaker = segment.speaker or "Default"
            
            line = f"Dialogue: 0,{start_time},{end_time},{speaker},,0,0,0,,{text}"
            lines.append(line)
        
        return "\n".join(lines)
    
    def _format_text(self, segment: Segment) -> str:
        """Format segment text with speaker label"""
        if self.config.include_speaker and segment.speaker:
            speaker_label = self.config.speaker_format.format(
                speaker=segment.speaker
            )
            return f"{speaker_label}: {segment.text}"
        return segment.text
    
    def _format_srt_time(self, seconds: float) -> str:
        """Format time for SRT (HH:MM:SS,mmm)"""
        td = timedelta(seconds=seconds)
        hours = td.seconds // 3600
        minutes = (td.seconds % 3600) // 60
        secs = td.seconds % 60
        millis = td.microseconds // 1000
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def _format_vtt_time(self, seconds: float) -> str:
        """Format time for WebVTT (HH:MM:SS.mmm)"""
        td = timedelta(seconds=seconds)
        hours = td.seconds // 3600
        minutes = (td.seconds % 3600) // 60
        secs = td.seconds % 60
        millis = td.microseconds // 1000
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    
    def _format_ass_time(self, seconds: float) -> str:
        """Format time for ASS (H:MM:SS.cc)"""
        td = timedelta(seconds=seconds)
        hours = td.seconds // 3600
        minutes = (td.seconds % 3600) // 60
        secs = td.seconds % 60
        centisecs = td.microseconds // 10000
        
        return f"{hours}:{minutes:02d}:{secs:02d}.{centisecs:02d}"
