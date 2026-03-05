"""Configuration management for VideoTTSPluse"""

from pathlib import Path
from typing import Optional, Dict, Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
import yaml


class AudioSeparationConfig(BaseModel):
    """Audio/Video separation settings"""
    audio_codec: str = "pcm_s16le"
    sample_rate: int = 16000
    channels: int = 1


class ASRConfig(BaseModel):
    """ASR (Automatic Speech Recognition) settings"""
    model: str = "base"
    model_path: Optional[str] = None  # Custom model path (local weights)
    device: str = "cuda"
    initial_prompt: str = ""
    word_timestamps: bool = True


class DiarizationConfig(BaseModel):
    """Speaker diarization settings"""
    segmentation_model: str = "pyannote/segmentation-3.0"
    embedding_model: str = "pyannote/embedding-3.0"
    min_segment_duration: float = 0.5
    device: str = "cuda"


class RoleClusteringConfig(BaseModel):
    """Role clustering settings"""
    method: Literal["kmeans", "agglomerative", "dbscan"] = "agglomerative"
    num_speakers: Optional[int] = None
    similarity_threshold: float = 0.7


class VoiceExtractionConfig(BaseModel):
    """Voice reference extraction settings"""
    max_reference_duration: float = 30.0
    min_quality_score: float = 0.5


class SubtitleConfig(BaseModel):
    """Subtitle generation settings"""
    format: Literal["srt", "vtt", "ass"] = "srt"
    include_speaker: bool = True
    speaker_format: str = "{speaker}"


class EdgeTTSConfig(BaseModel):
    """Edge TTS settings"""
    voices: Dict[str, str] = Field(default_factory=dict)
    format: str = "audio-24khz-48kbitrate-mono-mp3"


class CoquiTTSConfig(BaseModel):
    """Coqui TTS settings"""
    model: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    device: str = "cuda"


class ElevenLabsTTSConfig(BaseModel):
    """ElevenLabs TTS settings"""
    api_key: Optional[str] = None
    voices: Dict[str, str] = Field(default_factory=dict)


class TTSConfig(BaseModel):
    """TTS settings"""
    provider: Literal["edge", "coqui", "elevenlabs"] = "edge"
    edge: EdgeTTSConfig = Field(default_factory=EdgeTTSConfig)
    coqui: CoquiTTSConfig = Field(default_factory=CoquiTTSConfig)
    elevenlabs: ElevenLabsTTSConfig = Field(default_factory=ElevenLabsTTSConfig)


class TimelineCorrectionConfig(BaseModel):
    """Timeline correction settings"""
    enabled: bool = True
    max_shift: float = 1.0
    reference: Literal["original", "asr"] = "original"


class FinalMixConfig(BaseModel):
    """Final audio mix settings"""
    original_volume: float = 0.3
    tts_volume: float = 1.0
    fade_duration: float = 0.05
    format: str = "wav"
    sample_rate: int = 48000


class OutputConfig(BaseModel):
    """Output settings"""
    keep_intermediate: bool = False
    output_dir: str = "output"


class PipelineSettings(BaseModel):
    """Pipeline stage settings"""
    language: str = "zh-CN"
    stages: Dict[str, bool] = Field(default_factory=lambda: {
        "audio_separation": True,
        "asr": True,
        "diarization": True,
        "role_clustering": True,
        "voice_extraction": True,
        "subtitle_generation": True,
        "tts_generation": True,
        "timeline_correction": True,
        "final_mix": True,
    })


class PipelineConfig(BaseSettings):
    """Main pipeline configuration"""
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    audio_separation: AudioSeparationConfig = Field(default_factory=AudioSeparationConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    role_clustering: RoleClusteringConfig = Field(default_factory=RoleClusteringConfig)
    voice_extraction: VoiceExtractionConfig = Field(default_factory=VoiceExtractionConfig)
    subtitle: SubtitleConfig = Field(default_factory=SubtitleConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    timeline_correction: TimelineCorrectionConfig = Field(default_factory=TimelineCorrectionConfig)
    final_mix: FinalMixConfig = Field(default_factory=FinalMixConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    class Config:
        env_prefix = "VIDEOTTS_"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        """Load configuration from YAML file"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(), f, allow_unicode=True, default_flow_style=False)
