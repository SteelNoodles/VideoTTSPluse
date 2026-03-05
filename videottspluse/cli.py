"""CLI entry point for VideoTTSPluse"""

import argparse
import sys
from pathlib import Path

from loguru import logger

from videottspluse import VideoDubbingPipeline, PipelineConfig


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="VideoTTSPluse - Video Dubbing Pipeline"
    )
    
    parser.add_argument(
        "input_video",
        type=str,
        help="Input video file path"
    )
    
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="config.yaml",
        help="Configuration file path"
    )
    
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="output",
        help="Output directory"
    )
    
    parser.add_argument(
        "-l", "--language",
        type=str,
        default=None,
        help="Target language (e.g., zh-CN, en)"
    )
    
    parser.add_argument(
        "-t", "--tts",
        type=str,
        choices=["edge", "coqui", "elevenlabs"],
        default=None,
        help="TTS provider"
    )
    
    parser.add_argument(
        "-d", "--device",
        type=str,
        choices=["cpu", "cuda", "auto"],
        default="auto",
        help="Device to use (auto: detect CUDA if available, cpu: force CPU, cuda: force CUDA)"
    )
    
    parser.add_argument(
        "-m", "--model",
        type=str,
        default="base",
        help="Whisper model size: tiny, base, small, medium, large, large-v2, large-v3"
    )
    
    parser.add_argument(
        "-k", "--keep-intermediate",
        action="store_true",
        help="Keep intermediate files"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger.remove()
    log_level = "DEBUG" if args.verbose else "INFO"
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=log_level
    )
    
    # Load configuration
    config_path = Path(args.config)
    if config_path.exists():
        config = PipelineConfig.from_yaml(config_path)
    else:
        logger.warning(f"Config file not found: {config_path}, using defaults")
        config = PipelineConfig()
    
    # Override config with CLI args
    if args.language:
        config.pipeline.language = args.language
    if args.tts:
        config.tts.provider = args.tts
    if args.keep_intermediate:
        config.output.keep_intermediate = True
    
    # Handle device selection
    if args.device != "auto":
        config.asr.device = args.device
        config.diarization.device = args.device if args.device != "cpu" else "cpu"
        config.tts.coqui.device = args.device if args.device != "cpu" else "cpu"
        logger.info(f"Using device: {args.device}")
    
    # Handle model selection
    if args.model:
        config.asr.model = args.model
        logger.info(f"Using Whisper model: {args.model}")
    
    # Check input file
    input_video = Path(args.input_video)
    if not input_video.exists():
        logger.error(f"Input video not found: {input_video}")
        sys.exit(1)
    
    # Run pipeline
    try:
        pipeline = VideoDubbingPipeline(config)
        
        result = pipeline.run(
            input_video=input_video,
            output_dir=args.output,
            keep_intermediate=args.keep_intermediate
        )
        
        logger.info("=" * 50)
        logger.info("Pipeline completed successfully!")
        logger.info("=" * 50)
        logger.info(f"Final video: {result.final_video_path}")
        logger.info(f"Final audio: {result.final_audio_path}")
        logger.info(f"Subtitles: {result.subtitle_path}")
        
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
