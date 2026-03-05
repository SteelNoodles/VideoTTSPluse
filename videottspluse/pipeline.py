"""Main pipeline orchestrator"""

import asyncio
from pathlib import Path
from typing import Optional, List
from datetime import timedelta

from loguru import logger

from .config import PipelineConfig
from .types import PipelineResult, Segment, Speaker, DiarizationResult, TranscriptionResult
from .modules import (
    AudioSeparator,
    WhisperASR,
    SpeakerDiarizer,
    RoleClusterer,
    VoiceExtractor,
    SubtitleGenerator,
    TTSGenerator,
    TimelineCorrector,
    AudioMixer,
)


class VideoDubbingPipeline:
    """
    Main pipeline for video dubbing.
    
    Pipeline stages:
    1. Audio/Video separation
    2. ASR transcription
    3. Speaker diarization
    4. Role clustering
    5. Voice reference extraction
    6. Subtitle generation
    7. TTS generation
    8. Timeline correction
    9. Final audio mixing
    """
    
    def __init__(self, config: PipelineConfig | str | Path):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: Configuration object or path to config file
        """
        if isinstance(config, (str, Path)):
            self.config = PipelineConfig.from_yaml(config)
        else:
            self.config = config
        
        # Setup logging
        logger.add(
            "output/pipeline.log",
            rotation="10 MB",
            retention="7 days",
            level="INFO"
        )
        
        # Initialize modules
        self._init_modules()
        
        logger.info("Pipeline initialized")
    
    def _init_modules(self):
        """Initialize all processing modules"""
        # Audio separation
        self.audio_separator = AudioSeparator(self.config.audio_separation)
        
        # ASR
        self.asr = WhisperASR(self.config.asr)
        
        # Speaker diarization
        self.diarizer = SpeakerDiarizer(self.config.diarization)
        
        # Role clustering
        self.clusterer = RoleClusterer(self.config.role_clustering)
        
        # Voice extraction
        self.voice_extractor = VoiceExtractor(self.config.voice_extraction)
        
        # Subtitle generation
        self.subtitle_generator = SubtitleGenerator(self.config.subtitle)
        
        # TTS
        self.tts_generator = TTSGenerator(self.config.tts)
        
        # Timeline correction
        self.timeline_corrector = TimelineCorrector(self.config.timeline_correction)
        
        # Final mixing
        self.audio_mixer = AudioMixer(self.config.final_mix)
    
    def run(
        self,
        input_video: str | Path,
        output_dir: str | Path = "output",
        target_language: Optional[str] = None,
        tts_provider: Optional[str] = None,
        keep_intermediate: bool = False
    ) -> PipelineResult:
        """
        Run the full dubbing pipeline.
        
        Args:
            input_video: Path to input video file
            output_dir: Output directory
            target_language: Target language for TTS
            tts_provider: TTS provider (edge, coqui, elevenlabs)
            keep_intermediate: Keep intermediate files
            
        Returns:
            PipelineResult with all outputs
        """
        input_video = Path(input_video)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        target_language = target_language or self.config.pipeline.language
        
        if tts_provider:
            self.config.tts.provider = tts_provider
        
        logger.info(f"Starting pipeline for {input_video}")
        
        # Initialize result
        result = PipelineResult(
            input_video=str(input_video),
            output_dir=str(output_dir),
            config=self.config.model_dump()
        )
        
        stages = self.config.pipeline.stages
        
        # Stage 1: Audio/Video separation
        if stages.get("audio_separation", True):
            logger.info("Stage 1: Audio/Video separation")
            audio_path, sample_rate, channels = self.audio_separator.extract_audio(
                input_video,
                output_dir / "audio.wav"
            )
            result.audio_path = audio_path
            logger.info(f"Audio extracted: {audio_path}")
        
        # Stage 2: ASR Transcription
        if stages.get("asr", True):
            logger.info("Stage 2: ASR transcription")
            transcription = self.asr.transcribe(
                result.audio_path,
                language=target_language
            )
            result.transcription = transcription
            result.segments = transcription.segments
            logger.info(f"Transcription complete: {len(transcription.segments)} segments")
        
        # Stage 3: Speaker Diarization
        if stages.get("diarization", True):
            logger.info("Stage 3: Speaker diarization")
            try:
                diarization = self.diarizer.diarize(result.audio_path)
                result.diarization = diarization
                
                # Merge transcription with diarization
                self._merge_transcription_diarization(result)
                
                logger.info(f"Diarization complete: {len(diarization.speakers)} speakers")
            except Exception as e:
                logger.warning(f"Speaker diarization skipped: {e}")
                # Create default speaker for all segments
                for seg in result.segments:
                    seg.speaker = "SPEAKER_1"
                    seg.speaker_id = 0
                from .types import Speaker
                result.speakers = [Speaker(speaker_id=0, name="SPEAKER_1", segments=result.segments)]
        
        # Stage 4: Role Clustering
        if stages.get("role_clustering", True) and result.diarization:
            logger.info("Stage 4: Role clustering")
            try:
                diarization = self.clusterer.cluster(result.diarization)
                result.diarization = diarization
                result.speakers = diarization.speakers
                logger.info(f"Clustering complete: {len(diarization.speakers)} roles")
            except Exception as e:
                logger.warning(f"Role clustering skipped: {e}")
        
        # Ensure speakers exist even if diarization failed
        if not result.speakers and result.segments:
            from .types import Speaker
            result.speakers = [Speaker(speaker_id=0, name="SPEAKER_1", segments=result.segments)]
        
        # Stage 5: Voice Reference Extraction
        if stages.get("voice_extraction", True) and result.speakers:
            logger.info("Stage 5: Voice reference extraction")
            try:
                speakers = self.voice_extractor.extract_references(
                    result.audio_path,
                    result.speakers,
                    output_dir / "references"
                )
                result.speakers = speakers
                logger.info("Voice references extracted")
            except Exception as e:
                logger.warning(f"Voice reference extraction skipped: {e}")
        
        # Stage 6: Subtitle Generation
        if stages.get("subtitle_generation", True) and result.segments:
            logger.info("Stage 6: Subtitle generation")
            subtitle_content = self.subtitle_generator.generate(
                result.segments,
                result.speakers,
                output_dir / f"subtitles.{self.config.subtitle.format}"
            )
            result.subtitle_path = str(output_dir / f"subtitles.{self.config.subtitle.format}")
            logger.info(f"Subtitles generated: {result.subtitle_path}")
        
        # Stage 7: TTS Generation
        if stages.get("tts_generation", True) and result.segments and result.speakers:
            logger.info("Stage 7: TTS generation")
            segments = asyncio.run(
                self.tts_generator.generate_async(
                    result.segments,
                    result.speakers,
                    output_dir / "tts"
                )
            )
            result.segments = segments
            logger.info("TTS generation complete")
        
        # Stage 8: Timeline Correction
        if stages.get("timeline_correction", True) and result.segments:
            logger.info("Stage 8: Timeline correction")
            segments = self.timeline_corrector.correct(
                result.segments,
                result.audio_path,
                self.config.audio_separation.sample_rate
            )
            result.segments = segments
            logger.info("Timeline correction complete")
        
        # Stage 9: Final Audio Mix
        if stages.get("final_mix", True) and result.segments:
            logger.info("Stage 9: Final audio mixing")
            final_audio_path = self.audio_mixer.mix(
                result.segments,
                result.audio_path,
                output_dir / "final_audio.wav"
            )
            result.final_audio_path = final_audio_path
            
            # Create final video
            final_video_path = self.audio_mixer.create_video_with_audio(
                input_video,
                final_audio_path,
                output_dir / f"{input_video.stem}_dubbed.mp4"
            )
            result.final_video_path = final_video_path
            
            logger.info(f"Final video created: {final_video_path}")
        
        # Cleanup intermediate files
        if not keep_intermediate:
            self._cleanup_intermediate(result, output_dir)
        
        logger.info("Pipeline complete!")
        
        return result
    
    def _merge_transcription_diarization(self, result: PipelineResult):
        """
        Merge transcription segments with diarization labels.
        
        This matches ASR segments with speaker labels from diarization
        based on time overlap.
        """
        transcription = result.transcription
        diarization = result.diarization
        
        if not transcription or not diarization:
            return
        
        # For each transcription segment, find overlapping diarization segment
        for trans_seg in transcription.segments:
            for diar_seg in diarization.segments:
                # Check time overlap
                if (trans_seg.start < diar_seg.end and 
                    trans_seg.end > diar_seg.start):
                    
                    # Copy speaker info
                    trans_seg.speaker = diar_seg.speaker
                    trans_seg.speaker_id = diar_seg.speaker_id
                    break
        
        # Update segments
        result.segments = transcription.segments
    
    def _cleanup_intermediate(self, result: PipelineResult, output_dir: Path):
        """Remove intermediate files"""
        if not self.config.output.keep_intermediate:
            logger.info("Cleaning up intermediate files")
            
            # Remove audio extraction if not needed
            if result.audio_path and result.final_audio_path:
                try:
                    Path(result.audio_path).unlink()
                except Exception:
                    pass
    
    def get_progress(self) -> dict:
        """Get current pipeline progress"""
        return {
            "config": self.config.pipeline.stages,
        }
