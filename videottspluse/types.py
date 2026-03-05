"""Pipeline data structures and types"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import timedelta


@dataclass
class Segment:
    """Audio/video segment with timing"""
    start: float  # seconds
    end: float    # seconds
    text: str = ""
    speaker: Optional[str] = None
    speaker_id: Optional[int] = None
    embedding: Optional[List[float]] = None
    tts_audio: Optional[bytes] = None
    tts_audio_path: Optional[str] = None
    words: Optional[List[Dict[str, Any]]] = None  # Word-level timestamps
    
    @property
    def duration(self) -> float:
        return self.end - self.start
    
    @property
    def start_timedelta(self) -> timedelta:
        return timedelta(seconds=self.start)
    
    @property
    def end_timedelta(self) -> timedelta:
        return timedelta(seconds=self.end)


@dataclass
class Speaker:
    """Speaker/role information"""
    speaker_id: int
    name: str
    reference_audio: Optional[bytes] = None
    reference_audio_path: Optional[str] = None
    embedding: Optional[List[float]] = None
    tts_voice: Optional[str] = None
    segments: List[Segment] = field(default_factory=list)
    
    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.segments)


@dataclass
class TranscriptionResult:
    """ASR transcription result"""
    text: str
    segments: List[Segment]
    language: str
    model: str


@dataclass
class DiarizationResult:
    """Speaker diarization result"""
    segments: List[Segment]  # Segments with speaker labels
    speakers: List[Speaker]


@dataclass
class PipelineResult:
    """Complete pipeline result"""
    input_video: str
    output_dir: str
    
    # Intermediate results (optional, based on keep_intermediate)
    audio_path: Optional[str] = None
    transcription: Optional[TranscriptionResult] = None
    diarization: Optional[DiarizationResult] = None
    subtitle_path: Optional[str] = None
    
    # Final outputs
    final_audio_path: Optional[str] = None
    final_video_path: Optional[str] = None
    
    # Metadata
    speakers: List[Speaker] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    config: Optional[Dict[str, Any]] = None
