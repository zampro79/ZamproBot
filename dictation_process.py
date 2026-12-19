"""Isolated local dictation: receives 'stop' on stdin and emits JSON events."""
import json
import os
import queue
import sys
import tempfile
import threading
import wave
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'


def emit(event, **data):
    print(json.dumps({'event': event, **data}, ensure_ascii=False), flush=True)


def run(model_path: str, audio_path: str) -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError('Dictation unavailable: install sounddevice from requirements-voice.txt in the GUI Python environment; see README.') from exc
    except OSError as exc:
        raise RuntimeError(f'Dictation unavailable: sounddevice could not load PortAudio: {exc}. Install PortAudio for your system; see README.') from exc
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError('Dictation unavailable: install requirements.txt in the GUI Python environment for faster-whisper; see README.') from exc
    if model_path != 'small' and not Path(model_path).expanduser().is_dir():
        raise ValueError(f'Whisper model folder not found: {model_path}')
    stopped = threading.Event()
    def commands():
        for line in sys.stdin:
            if line.strip() == 'stop':
                stopped.set()
                return
        stopped.set()
    threading.Thread(target=commands, daemon=True).start()
    blocks = queue.Queue(maxsize=100)
    overflow = threading.Event()
    def callback(indata, _frames, _timing, status):
        if status:
            overflow.set()
        try:
            blocks.put_nowait(bytes(indata))
        except queue.Full:
            overflow.set()
    try:
        sample_rate = int(sd.query_devices(kind='input')['default_samplerate'])
    except Exception as exc:
        raise RuntimeError('Default microphone unavailable: check the device and PortAudio.') from exc
    frames_written = 0
    with tempfile.TemporaryFile() as samples:
        with sd.RawInputStream(samplerate=sample_rate, channels=1, dtype='int16',
                               blocksize=max(1, sample_rate // 10), callback=callback):
            emit('recording')
            while not stopped.is_set():
                if overflow.is_set():
                    raise RuntimeError('Microphone samples were lost. Try again.')
                try:
                    block = blocks.get(timeout=0.1)
                except queue.Empty:
                    continue
                samples.write(block)
                frames_written += len(block) // 2
                if frames_written >= sample_rate * 1800:
                    break
        # The stream is stopped: no callback can enqueue more samples now.
        while True:
            try:
                block = blocks.get_nowait()
            except queue.Empty:
                break
            samples.write(block)
            frames_written += len(block) // 2
        if overflow.is_set():
            raise RuntimeError('Microphone samples were lost. Try again.')
        if frames_written:
            samples.seek(0)
            with wave.open(audio_path, 'wb') as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(sample_rate)
                while block := samples.read(1024 * 1024):
                    audio.writeframesraw(block)
    if not frames_written:
        emit('result', text='')
        return
    emit('transcribing')
    model = WhisperModel(str(Path(model_path).expanduser()) if model_path != 'small' else 'small',
                         device='cpu', compute_type='int8', local_files_only=True)
    segments, _ = model.transcribe(audio_path, language='it', vad_filter=True, beam_size=5)
    parts, length = [], 0
    for segment in segments:
        text = segment.text.strip()
        length += len(text)
        if length > 200_000:
            raise ValueError('The transcription exceeds 200,000 characters.')
        if text:
            parts.append(text)
    emit('result', text=' '.join(parts))


if __name__ == '__main__':
    try:
        run(sys.argv[1], sys.argv[2])
    except Exception as exc:
        print(f'Dictation error: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
