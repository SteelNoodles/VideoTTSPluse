# VideoTTSPluse

A video dubbing pipeline that extracts voices from video, generates TTS for each speaker role, and creates dubbed videos with timeline alignment.

## Pipeline Stages

```
视频输入
    ↓
音视频分离 (FFmpeg)
    ↓
ASR转录 + 时间对齐 (Whisper)
    ↓
说话人分离 (pyannote.audio)
    ↓
角色聚类 & 分段标记
    ↓
从原视频提取每个角色参考音色
    ↓
字幕整理（生成带speaker的SRT）
    ↓
按角色TTS生成音频 (Coqui TTS / Edge-TTS)
    ↓
时间轴修正
    ↓
合成最终音轨
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from videottspluse import VideoDubbingPipeline

pipeline = VideoDubbingPipeline(config_path="config.yaml")
pipeline.run(
    input_video="input/video.mp4",
    output_dir="output/",
    target_language="zh-CN",
    tts_provider="edge"  # or "coqui", "elevenlabs"
)
```

## Configuration

See `config.example.yaml` for configuration options.
