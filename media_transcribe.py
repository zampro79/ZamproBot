"""Transcribe speech from an audio or video attachment locally."""
import sys


def main() -> int:
    from faster_whisper import WhisperModel
    model = WhisperModel('small', device='cpu', compute_type='int8', local_files_only=True)
    segments, _ = model.transcribe(sys.argv[1], beam_size=3, vad_filter=True)
    length = 0
    parts = []
    for segment in segments:
        part = segment.text.strip()
        length += len(part)
        if length > 200_000:
            raise ValueError('The transcription exceeds the 200,000 character limit.')
        if part:
            parts.append(part)
    print('\n'.join(parts))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'Transcription unavailable: {exc}', file=sys.stderr)
        raise SystemExit(1)
