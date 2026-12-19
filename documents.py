"""Extract text locally from attached documents."""
from pathlib import Path
import base64
import json
import math
import tempfile
import subprocess
import sys
import time


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
MEDIA_EXTENSIONS = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.opus', '.mp4', '.mkv', '.webm', '.mov', '.avi'}
VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.webm', '.mov', '.avi'}
IMAGE_MIME_TYPES = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                    '.webp': 'image/webp', '.bmp': 'image/bmp'}
TEXT_EXTENSIONS = {'.txt', '.md', '.markdown', '.csv', '.json', '.xml', '.yaml', '.yml',
                   '.py', '.js', '.ts', '.tsx', '.jsx', '.html', '.css', '.c', '.h',
                   '.cpp', '.hpp', '.java', '.rs', '.go', '.sh', '.sql', '.log'}


def run_media_command(command: list[str], stopped=lambda: False, timeout: float = 30) -> tuple[bytes, bytes]:
    """Run a media program with cancellation and process cleanup."""
    if stopped():
        raise InterruptedError('Media processing cancelled.')
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + timeout
    try:
        while True:
            if stopped():
                raise InterruptedError('Media processing cancelled.')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                output, error = process.communicate(timeout=min(0.2, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        if stopped():
            raise InterruptedError('Media processing cancelled.')
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, output=output, stderr=error)
        return output, error
    finally:
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.communicate(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                process.communicate()


def media_info(path: Path, stopped=lambda: False) -> tuple[float, bool]:
    if stopped():
        raise InterruptedError('Media analysis cancelled.')
    if path.stat().st_size > 512 * 1024 * 1024:
        raise ValueError('The media file exceeds the 512 MiB limit.')
    try:
        output, _error = run_media_command(['ffprobe', '-v', 'error', '-show_entries',
                                             'format=duration:stream=codec_type', '-of', 'json', str(path)],
                                            stopped, timeout=15)
        metadata = json.loads(output.decode('utf-8'))
        duration = float(metadata.get('format', {}).get('duration', 0))
        if not math.isfinite(duration) or duration <= 0 or duration > 1800:
            raise ValueError('Duration must be available and must not exceed 30 minutes.')
        return duration, any(item.get('codec_type') == 'audio' for item in metadata.get('streams', []))
    except InterruptedError:
        raise
    except (OSError, subprocess.SubprocessError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f'Unable to read media file with ffprobe: {exc}') from exc


def transcribe_media(path: Path, stopped=lambda: False, allow_empty: bool = False,
                     metadata: tuple[float, bool] | None = None) -> str:
    if stopped():
        raise InterruptedError('Transcription cancelled.')
    _duration, has_audio = metadata if metadata is not None else media_info(path, stopped)
    if stopped():
        raise InterruptedError('Transcription cancelled.')
    if not has_audio:
        raise ValueError('The file has no audio track to transcribe.')
    process = subprocess.Popen([sys.executable, str(Path(__file__).with_name('media_transcribe.py')), str(path)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        while True:
            if stopped():
                raise InterruptedError('Transcription cancelled.')
            try:
                output, error = process.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                continue
        if stopped():
            raise InterruptedError('Transcription cancelled.')
        if process.returncode:
            raise ValueError(error.strip()[-3000:] or 'Transcription failed.')
        if not output.strip():
            if allow_empty:
                return 'No speech detected in the audio track.'
            raise ValueError('No speech detected in the file.')
        return output.strip()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def read_document(path_text: str, stopped=lambda: False) -> str:
    path = Path(path_text).expanduser()
    if not path.is_file():
        raise ValueError(f'Document not found: {path}')
    suffix = path.suffix.lower()
    if suffix in MEDIA_EXTENSIONS and suffix not in VIDEO_EXTENSIONS:
        return transcribe_media(path, stopped)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('The document exceeds the 10 MiB limit.')
    if suffix == '.pdf':
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError('Install the PDF dependency (pypdf) to read PDFs.') from exc
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError('Password-protected PDFs are not supported.')
        if len(reader.pages) > 200:
            raise ValueError('The PDF exceeds the 200 page limit.')
        pages = []
        length = 0
        for page in reader.pages:
            if stopped():
                raise InterruptedError('PDF reading cancelled.')
            # Alcuni PDF, soprattutto con formule, producono caratteri NUL
            # nell'estrazione: segnaliamo il glifo non decodificato senza
            # scambiare l'intero documento per un file binario.
            text = (page.extract_text() or '').replace('\x00', '\ufffd')
            length += len(text)
            if length > MAX_TEXT_CHARS:
                raise ValueError('Extracted text exceeds the 200,000 character limit.')
            pages.append(text)
        content = '\n\n'.join(pages)
    elif suffix in TEXT_EXTENSIONS:
        try:
            content = path.read_text(encoding='utf-8-sig')
        except UnicodeDecodeError as exc:
            raise ValueError('The text document must use UTF-8 encoding.') from exc
    else:
        raise ValueError(f'Unsupported document type: {suffix or "no extension"}')
    if '\x00' in content:
        raise ValueError('The file does not appear to be a valid text document.')
    if len(content) > MAX_TEXT_CHARS:
        raise ValueError('The document exceeds the 200,000 character limit.')
    if not content.strip():
        raise ValueError('No text extracted. Scanned PDFs require OCR.')
    return content


def document_prompt(prompt: str, name: str, content: str) -> str:
    return f'{prompt}\n\nAttachment: {name}\n--- BEGIN CONTENT ---\n{content}\n--- END CONTENT ---'


def image_data_url(path: Path) -> str:
    mime = IMAGE_MIME_TYPES.get(path.suffix.lower())
    if not mime or not path.is_file():
        raise ValueError('Image not found or unsupported format.')
    if path.stat().st_size > 10 * 1024 * 1024:
        raise ValueError("The image exceeds the 10 MiB limit.")
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime};base64,{encoded}'


def extract_video_frame(command: list[str], stopped=lambda: False, timeout: float = 30) -> None:
    """Stop ffmpeg even while it is decoding a frame."""
    run_media_command(command, stopped, timeout)


def video_content(path: Path, stopped=lambda: False) -> tuple[str, list[str]]:
    duration, has_audio = media_info(path, stopped)
    if stopped():
        raise InterruptedError('Video processing cancelled.')
    transcript = transcribe_media(path, stopped, allow_empty=True, metadata=(duration, has_audio)) if has_audio else 'Video without an audio track.'
    if stopped():
        raise InterruptedError('Video processing cancelled.')
    images = []
    with tempfile.TemporaryDirectory(prefix='llama-video-') as directory:
        for index in range(4):
            if stopped():
                raise InterruptedError('Video processing cancelled.')
            target = duration * (index + 0.5) / 4
            frame = Path(directory) / f'frame-{index}.jpg'
            # Un contenitore può terminare dopo l'ultimo timestamp video.
            # Se il seek cade in quel tratto, ffmpeg può uscire senza creare
            # un'immagine: arretriamo progressivamente fino a un frame reale.
            time_seconds = target
            step = max(duration / 16, 0.001)
            while True:
                if stopped():
                    raise InterruptedError('Video processing cancelled.')
                try:
                    extract_video_frame(['ffmpeg', '-v', 'error', '-ss', str(time_seconds), '-i', str(path),
                                         '-frames:v', '1', '-vf', 'scale=768:-2', '-pix_fmt', 'yuvj420p',
                                         '-y', str(frame)], stopped)
                except InterruptedError:
                    raise
                except (OSError, subprocess.SubprocessError) as exc:
                    raise ValueError(f'Unable to extract a video frame: {exc}') from exc
                if stopped():
                    raise InterruptedError('Video processing cancelled.')
                if frame.is_file() and frame.stat().st_size:
                    break
                if time_seconds <= 0:
                    raise ValueError('No video frames could be extracted.')
                time_seconds = max(0.0, target - step)
                step *= 2
            images.append(image_data_url(frame))
    return transcript, images
