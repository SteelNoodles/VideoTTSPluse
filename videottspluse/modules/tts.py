"""TTS (Text-to-Speech) generation module"""

import io
import os
from pathlib import Path
from typing import List, Optional, Dict

import asyncio
import edge_tts
import torch
import torchaudio
from TTS.api import TTS
from loguru import logger

from ..config import TTSConfig, EdgeTTSConfig, CoquiTTSConfig, ElevenLabsTTSConfig
from ..types import Segment, Speaker


class TTSGenerator:
    """Generate TTS audio for each speaker role"""
    
    def __init__(self, config: TTSConfig):
        self.config = config
        self._coqui_tts = None
    
    async def generate_async(
        self,
        segments: List[Segment],
        speakers: List[Speaker],
        output_dir: Optional[str | Path] = None
    ) -> List[Segment]:
        """
        Generate TTS audio for segments (async version).
        
        Args:
            segments: List of segments with text
            speakers: List of speakers
            output_dir: Directory to save TTS audio
            
        Returns:
            Updated segments with TTS audio
        """
        output_dir = Path(output_dir) if output_dir else Path("output/tts")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Generating TTS for {len(segments)} segments")
        
        if self.config.provider == "edge":
            segments = await self._generate_edge(segments, speakers, output_dir)
        elif self.config.provider == "coqui":
            segments = self._generate_coqui(segments, speakers, output_dir)
        elif self.config.provider == "elevenlabs":
            segments = await self._generate_elevenlabs(segments, speakers, output_dir)
        else:
            raise ValueError(f"Unknown TTS provider: {self.config.provider}")
        
        logger.info("TTS generation complete")
        return segments
    
    def generate(
        self,
        segments: List[Segment],
        speakers: List[Speaker],
        output_dir: Optional[str | Path] = None
    ) -> List[Segment]:
        """
        Generate TTS audio for segments (sync version).
        
        Args:
            segments: List of segments with text
            speakers: List of speakers
            output_dir: Directory to save TTS audio
            
        Returns:
            Updated segments with TTS audio
        """
        return asyncio.run(self.generate_async(segments, speakers, output_dir))
    
    async def _generate_edge(
        self,
        segments: List[Segment],
        speakers: List[Speaker],
        output_dir: Path
    ) -> List[Segment]:
        """Generate TTS using Edge TTS"""
        edge_config = self.config.edge
        
        # Get available voices
        voices = await edge_tts.list_voices()
        
        # Map speakers to voices
        speaker_voices = self._assign_voices(
            speakers,
            voices,
            edge_config.voices
        )
        
        for segment in segments:
            if not segment.text:
                continue
            
            speaker_id = segment.speaker_id
            voice_name = speaker_voices.get(speaker_id)
            
            # Default English voice if no voice assigned
            if not voice_name:
                voice_name = "en-US-AriaNeural"
            
            logger.debug(f"Generating TTS for segment {segment.start:.2f}-{segment.end:.2f} with voice {voice_name}")
            
            try:
                # Generate TTS
                communicate = edge_tts.Communicate(
                    segment.text,
                    voice_name,
                    pitch="+0Hz",
                    rate="+0%"
                )
                
                # Save to buffer
                audio_buffer = io.BytesIO()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_buffer.write(chunk["data"])
                
                audio_buffer.seek(0)
                segment.tts_audio = audio_buffer.getvalue()
                
                # Skip if no audio received
                if len(segment.tts_audio) < 1000:
                    logger.warning(f"No audio generated for segment at {segment.start:.2f}s, skipping")
                    continue
                
            except Exception as e:
                logger.warning(f"TTS generation failed for segment at {segment.start:.2f}s: {e}")
                continue
            
            # Save to file
            output_path = output_dir / f"tts_{segment.start:.3f}.mp3"
            with open(output_path, "wb") as f:
                f.write(segment.tts_audio)
            segment.tts_audio_path = str(output_path)
        
        return segments
    
    def _generate_coqui(
        self,
        segments: List[Segment],
        speakers: List[Speaker],
        output_dir: Path
    ) -> List[Segment]:
        """Generate TTS using Coqui TTS"""
        if self._coqui_tts is None:
            logger.info(f"Loading Coqui TTS model: {self.config.coqui.model}")
            self._coqui_tts = TTS(
                model_path=None,
                config_path=None,
                model_name=self.config.coqui.model,
                device=self.config.coqui.device
            )
        
        for segment in segments:
            if not segment.text:
                continue
            
            logger.debug(f"Generating TTS for segment {segment.start:.2f}-{segment.end:.2f}")
            
            # Generate speech
            wav = self._coqui_tts.tts(segment.text)
            
            # Convert to bytes
            audio_buffer = io.BytesIO()
            torchaudio.save(
                audio_buffer,
                torch.tensor(wav).unsqueeze(0),
                24000,
                format="wav"
            )
            audio_buffer.seek(0)
            segment.tts_audio = audio_buffer.getvalue()
            
            # Save to file
            output_path = output_dir / f"tts_{segment.start:.3f}.wav"
            with open(output_path, "wb") as f:
                f.write(segment.tts_audio)
            segment.tts_audio_path = str(output_path)
        
        return segments
    
    async def _generate_elevenlabs(
        self,
        segments: List[Segment],
        speakers: List[Speaker],
        output_dir: Path
    ) -> List[Segment]:
        """Generate TTS using ElevenLabs"""
        try:
            from elevenlabs.client import ElevenLabs
        except ImportError:
            raise ImportError("elevenlabs package not installed")
        
        api_key = self.config.elevenlabs.api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not api_key:
            raise ValueError("ElevenLabs API key not provided")
        
        client = ElevenLabs(api_key=api_key)
        
        # Map speakers to voices
        speaker_voices = self._assign_voices_elevenlabs(
            speakers,
            self.config.elevenlabs.voices
        )
        
        for segment in segments:
            if not segment.text:
                continue
            
            speaker_id = segment.speaker_id
            voice_id = speaker_voices.get(speaker_id, "pNInz6obpgDQGcFmaJgB")  # Default voice
            
            logger.debug(f"Generating TTS for segment {segment.start:.2f}-{segment.end:.2f}")
            
            # Generate audio
            audio = client.generate(
                text=segment.text,
                voice_id=voice_id,
                model="eleven_multilingual_v2"
            )
            
            # Convert to bytes
            audio_buffer = io.BytesIO(b"".join(audio))
            segment.tts_audio = audio_buffer.getvalue()
            
            # Save to file
            output_path = output_dir / f"tts_{segment.start:.3f}.mp3"
            with open(output_path, "wb") as f:
                f.write(segment.tts_audio)
            segment.tts_audio_path = str(output_path)
        
        return segments
    
    def _assign_voices(
        self,
        speakers: List[Speaker],
        available_voices: List[dict],
        voice_mapping: Dict[str, str]
    ) -> Dict[int, str]:
        """Assign voices to speakers for Edge TTS"""
        # Default Chinese voices
        default_voices = [
            "zh-CN-XiaoxiaoNeural",
            "zh-CN-YunxiNeural",
            "zh-CN-YunyangNeural",
            "zh-CN-XiaoyiNeural"
        ]
        
        # Build mapping
        speaker_voices = {}
        
        for i, speaker in enumerate(speakers):
            if speaker.name in voice_mapping:
                speaker_voices[i] = voice_mapping[speaker.name]
            elif i < len(default_voices):
                speaker_voices[i] = default_voices[i]
            else:
                speaker_voices[i] = default_voices[0]
        
        return speaker_voices
    
    def _assign_voices_elevenlabs(
        self,
        speakers: List[Speaker],
        voice_mapping: Dict[str, str]
    ) -> Dict[int, str]:
        """Assign voices to speakers for ElevenLabs"""
        # Default voice IDs
        default_voices = [
            "pNInz6obpgDQGcFmaJgB",  # Adam
            "EXAVITQu4vr4xnSDxMaL",  # Rachel
            "ErXwobaYiN019PkySvjV",  # Antoni
        ]
        
        # Build mapping
        speaker_voices = {}
        
        for i, speaker in enumerate(speakers):
            if speaker.name in voice_mapping:
                speaker_voices[i] = voice_mapping[speaker.name]
            elif i < len(default_voices):
                speaker_voices[i] = default_voices[i]
            else:
                speaker_voices[i] = default_voices[0]
        
        return speaker_voices
