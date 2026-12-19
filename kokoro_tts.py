"""Local KPipeline, launched with the Kokoro environment Python."""
import json
import os
import shutil
import sys
import textwrap
from pathlib import Path

# Set before importing Hugging Face/Kokoro: cached assets only.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'


def synthesize(payload: dict) -> Path:
    from kokoro import KPipeline
    import soundfile as sf
    pipeline = KPipeline(lang_code='i', repo_id='hexgrad/Kokoro-82M', device='cpu')
    # This installed version warns that long Italian paragraphs can be truncated.
    paragraphs = [part for line in payload['text'].splitlines()
                  for part in textwrap.wrap(line, width=180, break_long_words=True)]
    audio_path = Path(payload['audio_path'])
    with sf.SoundFile(str(audio_path), mode='w', samplerate=24000, channels=1, subtype='PCM_16') as output:
        for _, _, audio in pipeline('\n'.join(paragraphs), voice=payload['voice'], speed=payload['speed']):
            if audio is not None:
                output.write(audio)
    return audio_path


def speak(payload: dict) -> None:
    player = shutil.which('pw-play')
    if not player:
        raise RuntimeError('pw-play player not found (PipeWire).')
    audio_path = synthesize(payload)
    # Replace this process: Stop voce kills synthesis or playback with the same PID.
    os.execv(player, [player, str(audio_path)])


if __name__ == '__main__':
    try:
        speak(json.load(sys.stdin))
    except Exception as exc:
        print(f'Kokoro error (the model and voice must be in the local cache): {exc}', file=sys.stderr)
        sys.exit(1)
