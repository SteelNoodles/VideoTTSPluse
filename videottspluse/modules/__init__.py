"""Modules package"""

from .audio_separation import AudioSeparator
from .asr import WhisperASR
from .subtitle import SubtitleGenerator
from .tts import TTSGenerator
from .timeline_correction import TimelineCorrector
from .final_mix import AudioMixer

# These modules have optional heavy dependencies
try:
    from .diarization import SpeakerDiarizer
except Exception as e:
    # Provide a placeholder that raises helpful error when used
    class SpeakerDiarizer:
        def __init__(self, config):
            raise ImportError(
                f"SpeakerDiarizer unavailable: {e}\n"
                "Please ensure torch and torchaudio are compatible:\n"
                "pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu"
            )

try:
    from .role_clustering import RoleClusterer
except Exception:
    class RoleClusterer:
        def __init__(self, config):
            raise ImportError("RoleClusterer unavailable")

try:
    from .voice_extraction import VoiceExtractor
except Exception:
    class VoiceExtractor:
        def __init__(self, config):
            raise ImportError("VoiceExtractor unavailable")

__all__ = [
    "AudioSeparator",
    "WhisperASR",
    "SpeakerDiarizer",
    "RoleClusterer",
    "VoiceExtractor",
    "SubtitleGenerator",
    "TTSGenerator",
    "TimelineCorrector",
    "AudioMixer",
]
