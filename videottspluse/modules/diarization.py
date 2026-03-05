"""Speaker diarization module using pyannote.audio"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

from loguru import logger

from ..config import DiarizationConfig
from ..types import DiarizationResult, Segment as OurSegment, Speaker


def _check_pyannote_available() -> bool:
    """Check if pyannote.audio is properly installed"""
    try:
        import torchaudio
        # Check if torchaudio has the expected API
        if not hasattr(torchaudio, 'AudioMetaData'):
            logger.warning(
                "torchaudio version mismatch detected. "
                "pyannote.audio requires a compatible torchaudio version. "
                "Please reinstall: pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu"
            )
            return False
        return True
    except ImportError:
        return False


class SpeakerDiarizer:
    """Speaker diarization using pyannote.audio"""
    
    def __init__(self, config: DiarizationConfig):
        self.config = config
        self._pipeline = None
        self._pyannote_available = None
    
    @property
    def pyannote_available(self) -> bool:
        """Check if pyannote.audio is available"""
        if self._pyannote_available is None:
            self._pyannote_available = _check_pyannote_available()
        return self._pyannote_available
    
    @property
    def pipeline(self):
        """Lazy load pyannote pipeline"""
        if not self.pyannote_available:
            raise RuntimeError(
                "pyannote.audio is not available due to torchaudio version mismatch. "
                "Please reinstall torch and torchaudio with compatible versions."
            )
        
        if self._pipeline is None:
            from pyannote.audio import Pipeline
            
            logger.info(f"Loading diarization pipeline: {self.config.segmentation_model}")
            self._pipeline = Pipeline.from_pretrained(
                self.config.segmentation_model,
                use_auth_token=None  # Set HUGGINGFACE_TOKEN env var if needed
            )
            
            if self.config.device == "cuda":
                self._pipeline = self._pipeline.to("cuda")
            
            logger.info("Diarization pipeline loaded successfully")
        return self._pipeline
    
    def diarize(
        self,
        audio_path: str | Path,
        min_segment_duration: Optional[float] = None
    ) -> DiarizationResult:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file
            min_segment_duration: Minimum segment duration (seconds)
            
        Returns:
            DiarizationResult with speaker segments
        """
        if not self.pyannote_available:
            # Return empty result if pyannote is not available
            logger.warning("Speaker diarization skipped - pyannote.audio not available")
            return DiarizationResult(segments=[], speakers=[])
        
        audio_path = Path(audio_path)
        min_segment_duration = min_segment_duration or self.config.min_segment_duration
        
        logger.info(f"Running speaker diarization on {audio_path}")
        
        # Run diarization
        diarization = self.pipeline(
            str(audio_path),
            min_speakers=None,  # Auto-detect
            max_speakers=None,
        )
        
        # Convert pyannote segments to our format
        segments = []
        speakers_dict = {}
        
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segment = OurSegment(
                start=turn.start,
                end=turn.end,
                speaker=speaker
            )
            segments.append(segment)
            
            # Track unique speakers
            if speaker not in speakers_dict:
                speakers_dict[speaker] = speaker
        
        # Create Speaker objects
        speakers = []
        for i, (speaker_id, _) in enumerate(sorted(speakers_dict.items())):
            speaker = Speaker(
                speaker_id=i,
                name=speaker_id,
                segments=[s for s in segments if s.speaker == speaker_id]
            )
            speakers.append(speaker)
        
        result = DiarizationResult(
            segments=segments,
            speakers=speakers
        )
        
        logger.info(
            f"Diarization complete: {len(speakers)} speakers, "
            f"{len(segments)} segments"
        )
        
        return result
    
    def get_speaker_embeddings(
        self,
        audio_path: str | Path,
        segments: List[OurSegment]
    ) -> List[Tuple[str, np.ndarray]]:
        """
        Get speaker embeddings for each segment.
        
        Args:
            audio_path: Path to audio file
            segments: List of segments
            
        Returns:
            List of (speaker_id, embedding) tuples
        """
        if not self.pyannote_available:
            logger.warning("Speaker embeddings extraction skipped")
            return []
        
        from pyannote.audio import Inference
        import torch
        
        logger.info("Extracting speaker embeddings")
        
        # Load embedding model
        embedding_model = Inference(
            self.config.embedding_model,
            device=self.config.device
        )
        
        embeddings = []
        for segment in segments:
            # Extract audio for this segment
            audio = AudioSegment(
                str(audio_path),
                segment.start,
                segment.end
            )
            
            # Get embedding
            embedding = embedding_model(audio)
            embeddings.append((segment.speaker, embedding))
        
        return embeddings


class AudioSegment:
    """Helper class for audio segment extraction"""
    
    def __init__(self, audio_path: str, start: float, end: float):
        import torch
        import torchaudio
        
        self.audio_path = audio_path
        self.start = start
        self.end = end
        
        # Load and crop audio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert time to samples
        start_sample = int(start * sample_rate)
        end_sample = int(end * sample_rate)
        
        # Crop
        self.waveform = waveform[:, start_sample:end_sample]
        self.sample_rate = sample_rate
    
    def __len__(self):
        return self.waveform.shape[1]
    
    def __getitem__(self, idx):
        return self.waveform[:, idx]
