"""ASR (Automatic Speech Recognition) module using Whisper"""

import whisper
import numpy as np
import torch
from pathlib import Path
from typing import Optional, List

from loguru import logger

from ..config import ASRConfig
from ..types import TranscriptionResult, Segment


class WhisperASR:
    """Whisper-based ASR for speech-to-text transcription"""
    
    def __init__(self, config: ASRConfig):
        self.config = config
        self._model = None
    
    def _get_device(self) -> str:
        """Get appropriate device (auto-detect CUDA availability)"""
        if self.config.device == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            else:
                logger.warning("CUDA requested but not available, falling back to CPU")
                return "cpu"
        return self.config.device
    
    @property
    def model(self):
        """Lazy load Whisper model"""
        if self._model is None:
            device = self._get_device()
            
            if self.config.model_path:
                # Load from custom path
                logger.info(f"Loading Whisper model from: {self.config.model_path} on {device}")
                self._model = whisper.load_model(
                    self.config.model_path,
                    device=device
                )
            else:
                # Load from HuggingFace hub (default)
                logger.info(f"Loading Whisper model: {self.config.model} on {device}")
                self._model = whisper.load_model(
                    self.config.model,
                    device=device
                )
            logger.info("Whisper model loaded successfully")
        return self._model
    
    def _normalize_language(self, language: str) -> str:
        """Normalize language code for Whisper"""
        # Whisper uses simple codes: zh, en, ja, etc.
        # Map common variants (all lowercase keys)
        language_map = {
            "zh-cn": "zh",
            "zh-tw": "zh",
            "zh-hk": "zh",
            "zh-sg": "zh",
            "zh": "zh",
            "en-us": "en",
            "en-gb": "en",
            "en": "en",
            "ja-jp": "ja",
            "ja": "ja",
            "ko-kr": "ko",
            "ko": "ko",
        }
        return language_map.get(language.lower(), language)
    
    def transcribe(
        self,
        audio_path: str | Path,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        word_timestamps: bool = True
    ) -> TranscriptionResult:
        """
        Transcribe audio file to text with timestamps.
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., "zh-CN", "zh", "en")
            initial_prompt: Initial prompt for better transcription
            word_timestamps: Whether to generate word-level timestamps
            
        Returns:
            TranscriptionResult with segments
        """
        audio_path = Path(audio_path)
        language = language or self.config.language
        language = self._normalize_language(language)  # Normalize for Whisper
        initial_prompt = initial_prompt or self.config.initial_prompt
        
        logger.info(f"Transcribing {audio_path} in {language}")
        
        # Prepare transcription options
        options = {
            "language": language,
            "word_timestamps": word_timestamps,
            "initial_prompt": initial_prompt if initial_prompt else None,
        }
        
        # Run transcription
        result = self.model.transcribe(str(audio_path), **options)
        
        # Convert to our Segment format
        segments = []
        for seg in result.get("segments", []):
            segment = Segment(
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                text=seg.get("text", "").strip()
            )
            
            # Add word-level timestamps if available
            if word_timestamps and "words" in seg:
                segment.words = seg["words"]
            
            segments.append(segment)
        
        transcription_result = TranscriptionResult(
            text=result.get("text", ""),
            segments=segments,
            language=result.get("language", language),
            model=self.config.model
        )
        
        logger.info(
            f"Transcription complete: {len(segments)} segments, "
            f"{len(transcription_result.text)} characters"
        )
        
        return transcription_result
    
    def transcribe_batch(
        self,
        audio_paths: List[str | Path],
        language: Optional[str] = None
    ) -> List[TranscriptionResult]:
        """
        Transcribe multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            language: Language code
            
        Returns:
            List of TranscriptionResults
        """
        results = []
        for audio_path in audio_paths:
            result = self.transcribe(audio_path, language)
            results.append(result)
        
        return results
    
    @staticmethod
    def load_audio(audio_path: str | Path) -> np.ndarray:
        """
        Load audio file as numpy array.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Audio as numpy array (float32)
        """
        audio_path = Path(audio_path)
        
        # Use whisper's built-in audio loading
        return whisper.load_audio(str(audio_path))
