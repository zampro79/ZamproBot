"""Local GUI for GGUF models running directly through llama.cpp."""

import html
import errno
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


from native_runtime import NativeRuntime, gguf_context_length
from documents import IMAGE_MIME_TYPES, VIDEO_EXTENSIONS, document_prompt, image_data_url, read_document, video_content
from system_resources import parse_nvidia_memory, system_memory
from persistence import SnapshotFile, SaveConflict
from workspace import Workspace, WorkspaceError, export_diff
from code_assistant import CodeAssistant
from version import __version__


from PySide6.QtCore import QEvent, QObject, QProcess, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QFont, QKeySequence, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
    QFileDialog,
    QFrame,
    QFontComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


APP_DIR = Path(__file__).resolve().parent


DATA_DIR = APP_DIR / "data"
CONFIG_PATH = DATA_DIR / "config.json"
CHAT_STORE_PATH = DATA_DIR / "chats.json"
DEFAULT_SYSTEM_PROMPT_PATH = DATA_DIR / "system_prompt.json"
DEFAULT_MODELS_DIR = str(Path.home() / "models" / "gguf")
GPU_MODES = {"auto", "manual", "cpu"}
KV_CACHE_TYPES = {"f16", "q8_0", "q4_0"}


@dataclass
class AppConfig:
    models_dir: str = DEFAULT_MODELS_DIR
    model: str = ""
    mmproj_path: str = ""
    system_prompt_file: str = "system_prompt.json"
    system_prompt_name: str = "Clear English"
    system_prompt: str = "Respond in English clearly and helpfully."
    temperature: float = 0.7
    top_p: float = 0.9
    num_predict: int = 512
    num_ctx: int = 4096
    n_threads: int = max(1, min(8, os.cpu_count() or 1))
    n_gpu_layers: int = 0
    gpu_mode: str = "auto"
    flash_attention: bool = True
    kv_cache_type: str = "q8_0"
    thinking: bool = False
    stream: bool = True
    unload_after_generate: bool = False
    chat_font_family: str = "DejaVu Sans Mono"
    chat_font_size: int = 11
    whisper_model_path: str = "small"
    tts_engine: str = "sistema"
    kokoro_python: str = "~/kokoro/.venv/bin/python"
    kokoro_voice: str = "if_sara"
    kokoro_speed: float = 1.0


def _string_value(data: dict, key: str, default: str) -> str:
    value = data.get(key, default)
    return value if isinstance(value, str) else default


def _bool_value(data: dict, key: str, default: bool) -> bool:
    value = data.get(key, default)
    return value if isinstance(value, bool) else default


def _number_value(
    data: dict,
    key: str,
    default: int | float,
    minimum: int | float,
    maximum: int | float,
    value_type: type[int] | type[float],
) -> int | float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        converted = value_type(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if isinstance(converted, float) and not math.isfinite(converted):
        return default
    return min(max(converted, minimum), maximum)


_UNSET = object()


def load_config(raw=_UNSET, *, strict=False) -> AppConfig:
    try:
        if raw is _UNSET:
            raw = CONFIG_PATH.read_bytes()
        if raw is None:
            return AppConfig()
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a JSON object")
    except FileNotFoundError:
        return AppConfig()
    except (OSError, UnicodeError, ValueError):
        if strict:
            raise
        return AppConfig()

    defaults = AppConfig()
    return AppConfig(
        models_dir=_string_value(data, "models_dir", defaults.models_dir).strip()
        or defaults.models_dir,
        model=_string_value(data, "model", defaults.model).strip(),
        mmproj_path=_string_value(data, "mmproj_path", defaults.mmproj_path).strip(),
        system_prompt_file=_string_value(
            data, "system_prompt_file", defaults.system_prompt_file
        ).strip() or defaults.system_prompt_file,
        system_prompt_name=_string_value(
            data, "system_prompt_name", defaults.system_prompt_name
        ).strip() or defaults.system_prompt_name,
        system_prompt=_string_value(data, "system_prompt", defaults.system_prompt),
        temperature=float(
            _number_value(data, "temperature", defaults.temperature, 0.0, 2.0, float)
        ),
        top_p=float(_number_value(data, "top_p", defaults.top_p, 0.0, 1.0, float)),
        num_predict=int(
            _number_value(data, "num_predict", defaults.num_predict, 16, 8192, int)
        ),
        num_ctx=int(
            _number_value(data, "num_ctx", defaults.num_ctx, 512, 262144, int)
        ),
        n_threads=int(
            _number_value(data, "n_threads", defaults.n_threads, 1, 256, int)
        ),
        n_gpu_layers=int(
            _number_value(data, "n_gpu_layers", defaults.n_gpu_layers, -1, 999, int)
        ),
        gpu_mode=(
            value if (value := _string_value(data, "gpu_mode", defaults.gpu_mode)) in GPU_MODES
            else defaults.gpu_mode
        ),
        flash_attention=_bool_value(data, "flash_attention", defaults.flash_attention),
        kv_cache_type=(
            value if (value := _string_value(data, "kv_cache_type", defaults.kv_cache_type)) in KV_CACHE_TYPES
            else defaults.kv_cache_type
        ),
        thinking=_bool_value(data, "thinking", defaults.thinking),
        stream=_bool_value(data, "stream", defaults.stream),
        unload_after_generate=_bool_value(
            data, "unload_after_generate", defaults.unload_after_generate
        ),
        chat_font_family=_string_value(
            data, "chat_font_family", defaults.chat_font_family
        ).strip() or defaults.chat_font_family,
        chat_font_size=int(
            _number_value(data, "chat_font_size", defaults.chat_font_size, 8, 28, int)
        ),
        whisper_model_path=_string_value(data, "whisper_model_path", defaults.whisper_model_path).strip() or defaults.whisper_model_path,
        tts_engine=(v if (v := _string_value(data, "tts_engine", defaults.tts_engine)) in {"sistema", "kokoro"} else defaults.tts_engine),
        kokoro_python=_string_value(data, "kokoro_python", defaults.kokoro_python).strip() or defaults.kokoro_python,
        kokoro_voice=(v if (v := _string_value(data, "kokoro_voice", defaults.kokoro_voice)) in {"if_sara", "im_nicola"} else defaults.kokoro_voice),
        kokoro_speed=float(_number_value(data, "kokoro_speed", defaults.kokoro_speed, 0.5, 2.0, float)),
    )


def sync_directory(path: Path) -> None:
    """Sync a directory entry when supported by the filesystem."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EROFS):
            raise


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
        sync_directory(path.parent)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def config_payload(config: AppConfig) -> dict:
    return {
        "models_dir": config.models_dir,
        "model": config.model,
        "mmproj_path": config.mmproj_path,
        "system_prompt_file": config.system_prompt_file,
        "system_prompt_name": config.system_prompt_name,
        "system_prompt": config.system_prompt,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "num_predict": config.num_predict,
        "num_ctx": config.num_ctx,
        "n_threads": config.n_threads,
        "n_gpu_layers": config.n_gpu_layers,
        "gpu_mode": config.gpu_mode,
        "flash_attention": config.flash_attention,
        "kv_cache_type": config.kv_cache_type,
        "thinking": config.thinking,
        "stream": config.stream,
        "unload_after_generate": config.unload_after_generate,
        "chat_font_family": config.chat_font_family,
        "chat_font_size": config.chat_font_size,
        "whisper_model_path": config.whisper_model_path,
        "tts_engine": config.tts_engine,
        "kokoro_python": config.kokoro_python,
        "kokoro_voice": config.kokoro_voice,
        "kokoro_speed": config.kokoro_speed,
    }



def config_parts(raw: bytes | None, config: AppConfig) -> tuple[dict, bool]:
    """Separate unknown fields and detect known values altered during loading."""
    if raw is None:
        return {}, False
    data = json.loads(raw.decode("utf-8"))
    normalized = config_payload(config)
    extra = {key: value for key, value in data.items() if key not in normalized}
    changed = any(key in data and not retains_original(data[key], value)
                  for key, value in normalized.items())
    return extra, changed

def save_config(config: AppConfig) -> None:
    atomic_write_json(CONFIG_PATH, config_payload(config))


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def message_text_to_html(text: str) -> str:
    """Render a safe subset of Markdown in chat bubbles."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*([^\n*](?:[^\n]*?[^\n*])?)\*\*", r"<strong>\1</strong>", escaped)
    return escaped.replace("\n", "<br>")


def assistant_text_sections(text: str) -> list[tuple[bool, str]]:
    """Distinguish reasoning from the response, including during streaming."""
    tags = ("<think>", "</think>")
    # Un tag può essere suddiviso su più chunk; non mostrarne un frammento.
    for length in range(min(len(text), max(map(len, tags)) - 1), 0, -1):
        if any(tag.startswith(text[-length:]) for tag in tags):
            text = text[:-length]
            break
    sections: list[tuple[bool, str]] = []
    thinking = False
    for part in re.split(r"(<think>|</think>)", text):
        if part == "<think>":
            thinking = True
        elif part == "</think>":
            thinking = False
        elif part.strip():
            sections.append((thinking, part.strip()))
    return sections


def assistant_text_to_html(text: str) -> str:
    rendered = []
    for is_thinking, part in assistant_text_sections(text):
        content = message_text_to_html(part)
        if is_thinking:
            content = '<span style="color:#71877e; font-weight:600;">Reasoning</span><br>' + content
        rendered.append(content)
    return '<br><br>'.join(rendered)


def estimated_context_tokens(system_prompt: str, history: list[dict], draft: str) -> int:
    """Approximate text token count, excluding chat template tokens."""
    texts = [system_prompt, draft]
    texts.extend(str(message.get("content") or "") for message in history)
    return sum(max(1, round(len(text.strip()) / 4)) for text in texts if text.strip())


def effective_gpu_layers(config: AppConfig) -> int | str:
    if config.gpu_mode == "cpu":
        return 0
    if config.gpu_mode == "auto":
        return "auto"
    return config.n_gpu_layers


def new_chat_record(title: str = "Nuova chat") -> dict:
    timestamp = now_iso()
    return {
        "id": uuid.uuid4().hex,
        "title": title,
        "title_source": "new",
        "created_at": timestamp,
        "updated_at": timestamp,
        "messages": [],
        "history": [],
        "last_stats": None,
    }


def _empty_chat_store(warning: str = "", read_only: bool = False) -> dict:
    chat = new_chat_record()
    return {"current_id": chat["id"], "conversations": [chat],
            "warning": warning, "read_only": read_only}


def write_new_json(path: Path, payload: object) -> None:
    """Export without replacing an existing file, including on failure."""
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        sync_directory(path.parent)
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def preserve_bytes(path: Path, raw: bytes) -> Path:
    backup = path.with_name(f"{path.name}.invalid-{uuid.uuid4().hex}.bak")
    created = False
    try:
        fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created = True
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        sync_directory(path.parent)
    except OSError:
        if created:
            try:
                backup.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return backup


def _preserve_invalid_chat_store(raw: bytes, reason: str) -> dict:
    try:
        backup = preserve_bytes(CHAT_STORE_PATH, raw)
    except OSError as exc:
        return _empty_chat_store(
            f"Invalid chat history ({reason}). Unable to create a backup: {exc}.\n"
            "Chat saving is disabled to protect the original file.",
            read_only=True,
        )
    return _empty_chat_store(
        f"Invalid chat history ({reason}). A backup was saved at:\n{backup}\n"
        "A new chat history will be started."
    )


def retains_original(original, normalized) -> bool:
    """Return whether every original value survives normalization unchanged."""
    if isinstance(original, dict) and isinstance(normalized, dict):
        return all(key in normalized and retains_original(value, normalized[key])
                   for key, value in original.items())
    if isinstance(original, list) and isinstance(normalized, list):
        return len(original) == len(normalized) and all(
            retains_original(a, b) for a, b in zip(original, normalized))
    return type(original) is type(normalized) and original == normalized


def load_chat_store(raw=_UNSET) -> dict:
    try:
        if raw is _UNSET:
            raw = CHAT_STORE_PATH.read_bytes()
        if raw is None:
            return _empty_chat_store()
    except FileNotFoundError:
        return _empty_chat_store()
    except OSError as exc:
        return _empty_chat_store(
            f"Unable to read chat history: {exc}.\n"
            "Chat saving is disabled to protect the original file.",
            read_only=True,
        )
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _preserve_invalid_chat_store(raw, str(exc))

    if not isinstance(data, dict) or not isinstance(data.get("conversations"), list):
        return _preserve_invalid_chat_store(raw, "unrecognized structure")

    conversations = data.get("conversations", [])
    if any(not isinstance(item, dict) or
           any(key in item and not isinstance(item[key], list) for key in ("messages", "history"))
           for item in conversations):
        return _preserve_invalid_chat_store(raw, "invalid conversations")

    normalized = []
    for item in conversations:
        chat = dict(item)  # I campi non riconosciuti devono sopravvivere.
        defaults = new_chat_record(str(item.get("title") or "Chat"))
        for key in ("id", "title", "title_source", "created_at", "updated_at"):
            chat[key] = str(item.get(key) or defaults[key])
        chat["messages"] = [dict(message) for message in item.get("messages", [])
                            if isinstance(message, dict) and "sender" in message and "text" in message]
        chat["history"] = []
        for message in item.get("history", []):
            if isinstance(message, dict) and message.get("role") in ("user", "assistant"):
                entry = dict(message)
                entry["content"] = str(message.get("content") or "")
                chat["history"].append(entry)
        stats = item.get("last_stats")
        if stats is not None:
            try:
                if not isinstance(stats, dict):
                    raise ValueError("invalid statistics")
                GenerationStats.from_dict(stats)
            except (TypeError, ValueError, OverflowError):
                stats = None
        chat["last_stats"] = stats
        normalized.append(chat)

    if not normalized:
        normalized = [new_chat_record()]
    current_id = str(data.get("current_id") or normalized[0]["id"])
    if not any(chat["id"] == current_id for chat in normalized):
        current_id = normalized[0]["id"]
    result = dict(data)
    result.update(current_id=current_id, conversations=normalized)
    warning = ""
    read_only = False
    if not retains_original(data, result):
        preserved = _preserve_invalid_chat_store(raw, "invalid or normalized entries")
        read_only = bool(preserved.get("read_only"))
        warning = preserved["warning"].replace("A new chat history will be started.",
                                               "Recoverable data remains available.")
    result["_store_extra"] = {key: value for key, value in data.items()
                              if key not in ("current_id", "conversations")}
    result.update(warning=warning, read_only=read_only)
    return result


def save_chat_store(current_id: str, conversations: list[dict]) -> None:
    payload = {
        "current_id": current_id,
        "conversations": conversations,
    }
    atomic_write_json(CHAT_STORE_PATH, payload)


SPLIT_GGUF_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def validate_gguf_model(path: Path) -> None:
    """Validate the first shard and the presence of the other GGUF shards."""
    if not path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {path}")
    match = SPLIT_GGUF_RE.fullmatch(path.name)
    if not match:
        return
    prefix, part_text, total_text = match.groups()
    part, total = int(part_text), int(total_text)
    if part != 1 or total < 1:
        raise ValueError(f"Select the first part of the split GGUF model: {path.name}")
    missing = [
        f"{prefix}-{index:05d}-of-{total_text}.gguf"
        for index in range(1, total + 1)
        if not (path.parent / f"{prefix}-{index:05d}-of-{total_text}.gguf").is_file()
    ]
    if missing:
        examples = ", ".join(missing[:3])
        suffix = f" (e altre {len(missing) - 3})" if len(missing) > 3 else ""
        raise ValueError(f"Incomplete GGUF model: missing parts: {examples}{suffix}")


def discover_gguf_models(models_dir: str) -> tuple[list[str], list[str]]:
    directory = Path(models_dir).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"Model folder not found: {directory}")
    models, warnings = [], []
    for path in sorted(directory.rglob("*.gguf")):
        if path.name.lower().startswith("mmproj") or not path.is_file():
            continue
        match = SPLIT_GGUF_RE.fullmatch(path.name)
        if match and int(match.group(2)) != 1:
            first = path.with_name(f"{match.group(1)}-00001-of-{match.group(3)}.gguf")
            if not first.is_file():
                warning = f"Incomplete GGUF model: missing {first}"
                if warning not in warnings:
                    warnings.append(warning)
            continue
        try:
            validate_gguf_model(path)
        except (OSError, ValueError) as exc:
            warnings.append(f"{path}: {exc}")
        else:
            models.append(str(path))
    return models, warnings


def find_gguf_models(models_dir: str) -> list[str]:
    return discover_gguf_models(models_dir)[0]


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    response_tokens: int = 0
    eval_duration_ns: int = 0
    total_duration_ns: int = 0
    load_duration_ns: int = 0
    generation_tps: float | None = None

    @classmethod
    def from_chunk(cls, chunk: dict) -> "GenerationStats":
        return cls(
            prompt_tokens=int(chunk.get("prompt_eval_count") or 0),
            response_tokens=int(chunk.get("eval_count") or 0),
            eval_duration_ns=int(chunk.get("eval_duration") or 0),
            total_duration_ns=int(chunk.get("total_duration") or 0),
        )

    @classmethod
    def from_dict(cls, data: dict | None) -> "GenerationStats | None":
        if not isinstance(data, dict):
            return None
        return cls(
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            response_tokens=int(data.get("response_tokens") or 0),
            eval_duration_ns=int(data.get("eval_duration_ns") or 0),
            total_duration_ns=int(data.get("total_duration_ns") or 0),
            load_duration_ns=int(data.get("load_duration_ns") or 0),
            generation_tps=float(data["generation_tps"]) if data.get("generation_tps") is not None else None,
        )

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "response_tokens": self.response_tokens,
            "eval_duration_ns": self.eval_duration_ns,
            "total_duration_ns": self.total_duration_ns,
            "load_duration_ns": self.load_duration_ns,
            "generation_tps": self.generation_tps,
        }

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.response_tokens

    @property
    def tokens_per_second(self) -> float:
        return self.generation_tps or 0.0


def clean_chat_title(text: str) -> str:
    title = " ".join(text.strip().splitlines()).strip()
    title = re.sub(r"^(titolo|title)\s*:\s*", "", title, flags=re.IGNORECASE).strip()
    title = title.strip("\"'` .")
    title = re.sub(r"\s+", " ", title)
    words = title.split()
    if len(words) > 6:
        title = " ".join(words[:6])
    if len(title) > 60:
        prefix = title[:60]
        title = prefix.rsplit(" ", 1)[0] if " " in prefix else title.split()[0]
    return title.strip()


def resolve_system_prompt_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = DATA_DIR / path
    return path


def resolve_kokoro_python(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    return path if path.is_absolute() else DATA_DIR / path


def parse_system_prompts(path: Path, *, raw: bytes | None = None) -> dict[str, str]:
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}. Correct the file and reload it before saving.")
            result[key] = value
        return result

    data = json.loads(
        path.read_text(encoding="utf-8") if raw is None else raw.decode("utf-8"),
        object_pairs_hook=reject_duplicate_keys,
    )
    prompts: dict[str, str] = {}

    if isinstance(data, dict) and isinstance(data.get("prompts"), list):
        data = data["prompts"]

    if isinstance(data, list):
        for index, item in enumerate(data, start=1):
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("title") or f"Prompt {index}").strip()
                prompt = str(item.get("prompt") or item.get("system_prompt") or "").strip()
                if name and prompt:
                    prompts[name] = prompt
    elif isinstance(data, dict):
        for name, prompt in data.items():
            if isinstance(prompt, str) and prompt.strip():
                prompts[str(name)] = prompt.strip()
            elif isinstance(prompt, dict):
                value = str(prompt.get("prompt") or prompt.get("system_prompt") or "").strip()
                if value:
                    prompts[str(name)] = value
    else:
        raise ValueError("Unrecognized system prompt file format.")

    if data and not prompts:
        raise ValueError("No valid system prompts found in the file.")
    return prompts


def system_prompt_payload(prompts: dict[str, str]) -> dict:
    return {
        "prompts": [
            {"name": name, "prompt": prompt}
            for name, prompt in prompts.items()
        ]
    }


def save_system_prompts(path: Path, prompts: dict[str, str]) -> None:
    atomic_write_json(path, system_prompt_payload(prompts))


LLAMA_RUNTIME = NativeRuntime()


class ModelWorker(QObject):
    finished = Signal(list, list)
    failed = Signal(str)

    def __init__(self, models_dir: str) -> None:
        super().__init__()
        self.models_dir = models_dir

    def run(self) -> None:
        try:
            models, warnings = discover_gguf_models(self.models_dir)
            self.finished.emit(models, warnings)
        except Exception as exc:
            self.failed.emit(f"Error reading models: {exc}")


class ModelContextWorker(QObject):
    finished = Signal(int, str)
    failed = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config

    def run(self) -> None:
        try:
            validate_gguf_model(Path(self.config.model))
            trained = gguf_context_length(self.config.model)
            self.finished.emit(trained, "GGUF metadata")
        except Exception as exc:
            self.failed.emit(f"Could not read the GGUF context window: {exc}")


class TitleWorker(QObject):
    finished = Signal(str, str)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, chat_id: str, config: AppConfig, user_prompt: str, assistant_text: str) -> None:
        super().__init__()
        self.chat_id = chat_id
        self.config = config
        self.user_prompt = user_prompt
        self.assistant_text = assistant_text
        self.stop_requested = False

    def request_stop(self) -> None:
        self.stop_requested = True
        LLAMA_RUNTIME.cancel()

    def run(self) -> None:
        try:
            with LLAMA_RUNTIME.session(self.config, effective_gpu_layers(self.config),
                                       lambda: self.stop_requested) as runtime:
                response, usage = runtime.chat(
                    [
                        {"role": "system", "content": "Generate only an English title of at most 6 words, without quotes or a final period."},
                        {"role": "user", "content": f"Request: {self.user_prompt}\nResponse: {self.assistant_text[:1200]}"},
                    ], temperature=0.2, top_p=0.8, max_tokens=64, stream=False, thinking=False,
                    stopped=lambda: self.stop_requested,
                )
            if self.stop_requested:
                self.cancelled.emit()
                return
            if usage.get("finish_reason") == "length":
                raise ValueError("title reached the token limit; keeping the existing title")
            title = clean_chat_title(response)
            if not title:
                raise ValueError("empty title")
            self.finished.emit(self.chat_id, title)
        except Exception as exc:
            if self.stop_requested:
                self.cancelled.emit()
            else:
                self.failed.emit(self.chat_id, f"Title not generated: {exc}")



class UnloadWorker(QObject):
    finished = Signal(str)

    def run(self) -> None:
        try:
            LLAMA_RUNTIME.unload()
        except Exception as exc:
            self.finished.emit(str(exc))
        else:
            self.finished.emit("")

def attachment_fingerprint(paths: list[str]) -> tuple:
    result = []
    for path in paths:
        resolved = Path(path).expanduser().resolve()
        stat = resolved.stat()
        if not resolved.is_file():
            raise ValueError(f"Invalid attachment: {resolved}")
        result.append((str(resolved), stat.st_size, stat.st_mtime_ns))
    return tuple(result)


def prepare_attachments(paths: list[str], stopped=lambda: False, on_status=lambda _: None) -> list[dict]:
    result = []
    for name in paths:
        if stopped():
            raise InterruptedError("Attachment preparation cancelled")
        path = Path(name).expanduser()
        suffix = path.suffix.lower()
        if suffix in IMAGE_MIME_TYPES:
            on_status(f"Preparing image: {path.name}…")
            result.append({"path": name, "kind": "image", "content": "", "images": [image_data_url(path)]})
        elif suffix in VIDEO_EXTENSIONS:
            on_status(f"Transcribing and extracting frames: {path.name}…")
            content, frames = video_content(path, stopped)
            result.append({"path": name, "kind": "video", "content": content, "images": frames})
        else:
            on_status(f"Reading or transcribing: {path.name}…")
            result.append({"path": name, "kind": "document", "content": read_document(name, stopped), "images": []})
    return result


def compose_attachment_prompt(prompt: str, prepared: list[dict]) -> tuple[str, list[str]]:
    content = prompt
    images = []
    for item in prepared:
        name = Path(item["path"]).name
        images.extend(item["images"])
        if item["kind"] == "image":
            content += f"\n\n[Attached image: {name}; available only in this turn.]"
        else:
            text = item["content"]
            if item["kind"] == "video":
                text = "Video: four frames sampled over time, available only in this turn.\n\n" + text
            content = document_prompt(content, name, text)
    return content, images


class GenerateWorker(QObject):
    chunk = Signal(str)
    stats = Signal(object)
    phase = Signal(str)
    prepared = Signal(str)
    finished = Signal()
    failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        prompt: str,
        image_path: str = "",
        history: list[dict[str, str]] | None = None,
        document_path: str = "",
        attachments: list[str] | None = None,
        prepared_attachments: list[dict] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.prompt = prompt
        self.image_path = image_path
        self.history = history or []
        self.document_path = document_path
        self.attachments = list(attachments) if attachments is not None else [p for p in (image_path, document_path) if p]
        self.prepared_attachments = prepared_attachments
        self.stop_requested = False

    def request_stop(self) -> None:
        self.stop_requested = True
        LLAMA_RUNTIME.cancel()

    def run(self) -> None:
        try:
            if any(Path(path).suffix.lower() in IMAGE_MIME_TYPES or Path(path).suffix.lower() in VIDEO_EXTENSIONS for path in self.attachments):
                if not self.config.mmproj_path or not Path(self.config.mmproj_path).expanduser().is_file():
                    raise ValueError("Select a compatible mmproj file in Settings for images and video.")
            messages: list[dict[str, str]] = []
            if self.config.system_prompt.strip():
                messages.append({"role": "system", "content": self.config.system_prompt.strip()})
            messages.extend({"role": message["role"], "content": message["content"]}
                            for message in self.history)
            prepared = self.prepared_attachments
            if prepared is None:
                before = attachment_fingerprint(self.attachments)
                prepared = prepare_attachments(self.attachments, lambda: self.stop_requested, self.phase.emit)
                if attachment_fingerprint(self.attachments) != before:
                    raise ValueError("An attachment changed while reading; try again.")
            user_content, images = compose_attachment_prompt(self.prompt, prepared)
            self.prepared.emit(user_content)
            content_payload = ([{"type": "text", "text": user_content}] +
                               [{"type": "image_url", "image_url": {"url": image}} for image in images]) if images else user_content
            messages.append({"role": "user", "content": content_payload})
            validate_gguf_model(Path(self.config.model))
            started = time.monotonic()
            loading = False
            generating = False

            def on_status(text: str) -> None:
                nonlocal loading
                loading = True
                self.phase.emit(text)

            def on_chunk(text: str) -> None:
                nonlocal generating
                if not generating and self.config.stream:
                    generating = True
                    self.phase.emit("Generating response…")
                self.chunk.emit(text)

            with LLAMA_RUNTIME.session(self.config, effective_gpu_layers(self.config), lambda: self.stop_requested, on_status) as runtime:
                load_duration_ns = max(0, int((time.monotonic() - started) * 1_000_000_000)) if loading else 0
                self.phase.emit("Processing prompt…" if self.config.stream else "Processing prompt and generating…")
                _response, usage = runtime.chat(
                    messages, temperature=self.config.temperature, top_p=self.config.top_p,
                    max_tokens=self.config.num_predict, stream=self.config.stream,
                    on_chunk=on_chunk, stopped=lambda: self.stop_requested,
                )
            elapsed_ns = max(1, int((time.monotonic() - started) * 1_000_000_000))
            timings = usage.get("timings") or {}
            generation_tps = timings.get("predicted_per_second")
            if not isinstance(generation_tps, (int, float)) or not math.isfinite(generation_tps) or generation_tps <= 0:
                generation_tps = None
            self.stats.emit(GenerationStats(
                int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)),
                0, elapsed_ns, load_duration_ns, generation_tps,
            ))
            self.finished.emit()
        except Exception as exc:
            if self.stop_requested:
                self.finished.emit()
            else:
                self.failed.emit(f"Generation error: {exc}")


class TokenCountWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    phase = Signal(str)

    def __init__(self, config: AppConfig, prompt: str, history: list[dict], attachments: list[str], key: tuple) -> None:
        super().__init__()
        self.config, self.prompt, self.history = config, prompt, history
        self.attachments, self.key = attachments, key
        self.stop_requested = False

    def request_stop(self) -> None:
        self.stop_requested = True
        LLAMA_RUNTIME.cancel()

    def run(self) -> None:
        try:
            validate_gguf_model(Path(self.config.model))
            before = attachment_fingerprint(self.attachments)
            prepared = prepare_attachments(self.attachments, lambda: self.stop_requested, self.phase.emit)
            if attachment_fingerprint(self.attachments) != before:
                raise ValueError("An attachment changed while reading; try again.")
            content, images = compose_attachment_prompt(self.prompt, prepared)
            messages = []
            if self.config.system_prompt.strip():
                messages.append({"role": "system", "content": self.config.system_prompt.strip()})
            messages.extend({"role": message["role"], "content": message["content"]}
                            for message in self.history)
            messages.append({"role": "user", "content": content})
            with LLAMA_RUNTIME.session(self.config, effective_gpu_layers(self.config),
                                       lambda: self.stop_requested, self.phase.emit) as runtime:
                self.phase.emit("Counting tokens…")
                count = runtime.count_chat_tokens(messages)
                context_fn = getattr(runtime, "effective_context", None)
                server_context = context_fn(self.config, effective_gpu_layers(self.config)) if callable(context_fn) else None
            if self.stop_requested:
                self.finished.emit({"cancelled": True})
            else:
                self.finished.emit({"count": count, "visual": len(images), "prepared": prepared,
                                    "fingerprint": before, "key": self.key,
                                    "server_context": server_context})
        except Exception as exc:
            if self.stop_requested:
                self.finished.emit({"cancelled": True})
            else:
                self.failed.emit(f"Token counting failed: {exc}")


class CodeAssistantWorker(QObject):
    event = Signal(str)
    finished = Signal(str, object)
    failed = Signal(str, object)

    def __init__(self, path, identity, config, prompt):
        super().__init__()
        self.path, self.identity, self.config, self.prompt = path, identity, config, prompt
        self.stop_requested = False
        self.agent = None

    def request_stop(self):
        self.stop_requested = True
        LLAMA_RUNTIME.cancel()

    def run(self):
        try:
            with Workspace(self.path) as workspace:
                info = os.fstat(workspace.fd)
                if (info.st_dev, info.st_ino) != self.identity:
                    raise WorkspaceError('The workspace changed; select it again.')
                self.agent = CodeAssistant(workspace, LLAMA_RUNTIME, self.config,
                                           effective_gpu_layers(self.config),
                                           lambda: self.stop_requested, self.event.emit)
                result, proposals = self.agent.run(self.prompt)
                self.finished.emit(result, proposals)
        except Exception as exc:
            proposals = dict(self.agent.proposals) if self.agent else {}
            self.failed.emit('Code Assistant stopped.' if self.stop_requested else str(exc), proposals)


class LlamaCppGui(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self._config_file = SnapshotFile(CONFIG_PATH)
        self._chat_file = SnapshotFile(CHAT_STORE_PATH)
        self._recovery_cache = {}
        self._storage_states = {}
        self._needs_reconciliation = set()
        self._chat_extra = {}
        self._config_extra = {}
        self._config_baseline_known = False
        self._config_warning = ""
        try:
            raw_config = self._config_file.read()
            self._config_baseline_known = True
            try:
                self.config_data = load_config(raw_config, strict=True)
                self._config_extra, needs_backup = config_parts(raw_config, self.config_data)
                reason = "invalid or normalized values" if needs_backup else ""
            except (UnicodeError, ValueError) as exc:
                self.config_data = AppConfig()
                reason = str(exc)
            if reason:
                try:
                    backup = preserve_bytes(CONFIG_PATH, raw_config)
                    self._config_warning = f"Invalid configuration ({reason}). Original preserved at:\n{backup}"
                except OSError as backup_exc:
                    self._config_file.loaded = False
                    self._config_warning = f"Invalid configuration ({reason}); backup failed: {backup_exc}. The original file will not be overwritten."
        except OSError as exc:
            self.config_data = AppConfig()
            self._config_warning = f"Unable to read configuration: {exc}. The original file will not be overwritten."
        self.models_dir = self.config_data.models_dir
        self.model_thread: QThread | None = None
        self.model_worker: ModelWorker | None = None
        self.context_thread: QThread | None = None
        self.context_worker: ModelContextWorker | None = None
        self.title_thread: QThread | None = None
        self.title_worker: TitleWorker | None = None
        self.generate_thread: QThread | None = None
        self.generate_worker: GenerateWorker | None = None
        self.count_thread: QThread | None = None
        self.count_worker: TokenCountWorker | None = None
        self.is_counting_tokens = False
        self.attachment_paths: list[str] = []
        self._attachment_cache = None
        self.is_generating = False
        self.is_loading_models = False
        self.is_loading_context = False
        self.is_generating_title = False
        self.pending_title_unload_config: AppConfig | None = None
        self.unload_thread: QThread | None = None
        self.unload_worker: UnloadWorker | None = None
        self.is_unloading = False
        self._close_pending = False
        self._close_unload_started = False
        self._declared_context = None
        self._declared_model = ""
        self._context_refresh_needed = False
        self.stop_requested_by_user = False
        self.system_prompts: dict[str, str] = {}
        self._system_prompt_file: SnapshotFile | None = None
        self._system_prompt_backup: bytes | None = None
        self.conversations: list[dict] = []
        self.chat_store_read_only = False
        self.current_conversation_id = ""
        self.chat_messages: list[dict[str, str]] = []
        self.conversation_history: list[dict[str, str]] = []
        self.pending_user_prompt = ""
        self.pending_history_prompt = ""
        self.pending_user_message_index: int | None = None
        self.pending_assistant_message_index: int | None = None
        self.last_generation_stats: GenerationStats | None = None
        self._stats_dirty = False
        self.tts_process: QProcess | None = None
        self.dictation_process: QProcess | None = None
        self._dictation_stop_pending = False
        self.code_thread: QThread | None = None
        self.code_worker: CodeAssistantWorker | None = None
        self.code_workspace = None
        self.code_proposals = {}

        self.setWindowTitle(f"ZamproBot {__version__}")
        self.resize(1040, 720)
        self.setMinimumSize(820, 560)

        self._build_widgets()
        self._context_timer = QTimer(self)
        self._context_timer.setSingleShot(True)
        self._context_timer.setInterval(400)
        self._context_timer.timeout.connect(self.refresh_context_window)
        self._stream_timer = QTimer(self)
        self._stream_timer.setSingleShot(True)
        self._stream_timer.setInterval(60)
        self._stream_timer.timeout.connect(self.render_chat)
        self._close_timer = QTimer(self)
        self._close_timer.setInterval(100)
        self._close_timer.timeout.connect(self._continue_close)
        self._build_layout()
        self._build_actions()
        self._apply_style()
        self._start_resource_monitor()
        if self._config_warning:
            self._set_storage_state("Settings", "review required")
            QMessageBox.warning(self, "Settings", self._config_warning)
        self.load_conversations()
        self.load_system_prompts()
        self.refresh_models()

    def _build_widgets(self) -> None:
        self.tabs = QTabWidget()
        self.chat_tab = QWidget()
        self.cfg_tab = QWidget()
        self.tabs.addTab(self.chat_tab, "Chat")
        self.tabs.addTab(self.cfg_tab, "Settings")
        self.setCentralWidget(self.tabs)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setCurrentText(self.config_data.model)
        self.refresh_button = QPushButton("Folder…")
        self.refresh_button.setToolTip("Choose a folder and refresh the GGUF model list")
        self.refresh_button.clicked.connect(self.choose_models_dir)
        self.model_combo.currentTextChanged.connect(self.update_performance_profile)
        self.workspace_button = QPushButton("Workspace…")
        self.workspace_button.clicked.connect(self.choose_code_workspace)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Chat", "chat")
        self.mode_combo.addItem("Code Assistant", "code")
        self.mode_combo.currentIndexChanged.connect(self._update_mode_controls)
        self.code_review_button = QPushButton("Review diff…")
        self.code_review_button.clicked.connect(self.review_code_diff)
        self.workspace_label = QLabel("Select a workspace to use Code Assistant")
        self.workspace_label.setWordWrap(True)

        self.chat_view = QTextBrowser()
        self.chat_view.setReadOnly(True)
        self.chat_view.setOpenLinks(False)
        self.chat_view.anchorClicked.connect(self._copy_chat_message)
        self.chat_view.setObjectName("chatView")
        self.model_state_label = QLabel("Model: not loaded")
        self.model_state_label.setObjectName("modelState")
        self.model_state_label.setToolTip("Status of the selected model and current settings")
        self.ram_usage_label = QLabel("RAM: —")
        self.ram_usage_label.setObjectName("resourceHint")
        self.ram_usage_label.setToolTip("System-wide RAM usage")
        self.vram_usage_label = QLabel("VRAM GPU 0: —")
        self.vram_usage_label.setObjectName("resourceHint")
        self.vram_usage_label.setToolTip("System-wide memory usage on the first NVIDIA GPU")
        self.token_stats_label = QLabel("Tokens: no response")
        self.token_stats_label.setObjectName("tokenStats")
        self.token_stats_label.setWordWrap(True)
        self.context_warning_label = QLabel()
        self.context_warning_label.setObjectName("contextWarning")
        self.context_warning_label.setWordWrap(True)
        self.context_warning_label.hide()
        self.chat_list = QListWidget()
        self.chat_list.setObjectName("conversationList")
        self.chat_list.setMinimumWidth(210)
        self.chat_list.setMaximumWidth(280)
        self.chat_list.currentItemChanged.connect(self.select_conversation)
        self.new_chat_button = QPushButton("New")
        self.new_chat_button.clicked.connect(self.new_conversation)
        self.delete_chat_button = QPushButton("Delete")
        self.delete_chat_button.clicked.connect(self.delete_current_conversation)

        self.prompt_edit = QTextEdit()
        self.prompt_edit.setPlaceholderText("Enter your prompt...")
        self.prompt_edit.setObjectName("promptInput")
        self.prompt_edit.setMinimumHeight(44)
        self.prompt_edit.setMaximumHeight(100)

        self.attachment_combo = QComboBox()
        self.attachment_combo.setPlaceholderText("No attachments")
        self.attachment_combo.setToolTip("Select an attachment to remove")
        self.attachment_button = QPushButton("Attach…")
        self.attachment_button.setToolTip("Select up to eight images, documents, audio or video files")
        self.attachment_button.clicked.connect(self.choose_attachment)
        self.remove_attachment_button = QPushButton("Remove")
        self.remove_attachment_button.clicked.connect(self.clear_attachment)
        self.count_tokens_button = QPushButton("Count tokens")
        self.count_tokens_button.setToolTip("Count prompt tokens with the model tokenizer before sending")
        self.count_tokens_button.clicked.connect(self.start_token_count)
        self.token_preview_label = QLabel("Tokens before sending: not counted")
        self.token_preview_label.setObjectName("hint")
        self.token_preview_label.setWordWrap(True)

        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear_chat)
        self.dictate_button = QPushButton("Dictate")
        self.dictate_button.setToolTip("Start recording; press again to transcribe")
        self.dictate_button.clicked.connect(self.toggle_dictation)
        self.cancel_dictation_button = QPushButton("Cancel dictation")
        self.cancel_dictation_button.clicked.connect(self.cancel_dictation)
        self.cancel_dictation_button.setDisabled(True)
        self.read_response_button = QPushButton("Read response")
        self.read_response_button.clicked.connect(self.read_response_aloud)
        self.read_chat_button = QPushButton("Read chat")
        self.read_chat_button.clicked.connect(self.read_chat_aloud)
        self.stop_voice_button = QPushButton("Stop speech")
        self.stop_voice_button.clicked.connect(self.stop_voice)
        self.stop_voice_button.setDisabled(True)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_generation)
        self.stop_button.setDisabled(True)
        self.generate_button = QPushButton("Send")
        self.generate_button.setObjectName("primaryButton")
        self.generate_button.clicked.connect(self._submit_message)

        self.system_prompt_file_edit = QLineEdit(self.config_data.system_prompt_file)
        self.mmproj_edit = QLineEdit(self.config_data.mmproj_path)
        self.mmproj_edit.setPlaceholderText("Optional: projector compatible with the model")
        self.mmproj_button = QPushButton("Browse")
        self.mmproj_button.clicked.connect(self.choose_mmproj)
        self.system_prompt_browse_button = QPushButton("Browse")
        self.system_prompt_browse_button.clicked.connect(self.choose_system_prompt_file)
        self.system_prompt_reload_button = QPushButton("Reload")
        self.system_prompt_reload_button.clicked.connect(self.load_system_prompts)
        self.system_prompt_combo = QComboBox()
        self.system_prompt_combo.setEditable(True)
        self.system_prompt_combo.currentTextChanged.connect(self.apply_selected_system_prompt)
        self.system_prompt_new_button = QPushButton("New")
        self.system_prompt_new_button.clicked.connect(self.new_system_prompt)
        self.system_prompt_save_button = QPushButton("Save")
        self.system_prompt_save_button.setObjectName("primaryButton")
        self.system_prompt_save_button.clicked.connect(self.save_system_prompt)
        self.system_prompt_edit = QTextEdit()
        self.system_prompt_edit.setPlainText(self.config_data.system_prompt)
        self.system_prompt_edit.setMinimumHeight(170)

        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.1)
        self.temperature_spin.setDecimals(2)
        self.temperature_spin.setValue(self.config_data.temperature)

        self.top_p_spin = QDoubleSpinBox()
        self.top_p_spin.setRange(0.0, 1.0)
        self.top_p_spin.setSingleStep(0.05)
        self.top_p_spin.setDecimals(2)
        self.top_p_spin.setValue(self.config_data.top_p)

        self.num_predict_spin = QSpinBox()
        self.num_predict_spin.setRange(16, 8192)
        self.num_predict_spin.setSingleStep(16)
        self.num_predict_spin.setValue(self.config_data.num_predict)

        self.num_ctx_spin = QSpinBox()
        self.num_ctx_spin.setRange(512, 262144)
        self.num_ctx_spin.setSingleStep(512)
        self.num_ctx_spin.setValue(self.config_data.num_ctx)
        self.num_ctx_spin.setToolTip("Initial value for a new configuration: 4096 tokens. Saved settings are retained; increasing it may require more memory.")
        self.num_ctx_spin.valueChanged.connect(self.update_performance_profile)
        self.num_ctx_button = QPushButton("From GGUF")
        self.num_ctx_button.setToolTip("Read the context window from GGUF metadata")
        self.num_ctx_button.clicked.connect(self.refresh_context_window)
        self.num_ctx_source_label = QLabel("GGUF: unavailable | Server: actual context unavailable")
        self.num_ctx_source_label.setObjectName("hint")

        self.whisper_model_edit = QLineEdit(self.config_data.whisper_model_path)
        self.whisper_model_edit.setToolTip("small from the local cache or a faster-whisper model folder")
        self.tts_engine_combo = QComboBox()
        self.tts_engine_combo.addItem("System", "sistema")
        self.tts_engine_combo.addItem("Kokoro", "kokoro")
        self.tts_engine_combo.setCurrentIndex(max(0, self.tts_engine_combo.findData(self.config_data.tts_engine)))
        self.kokoro_python_edit = QLineEdit(self.config_data.kokoro_python)
        self.kokoro_voice_combo = QComboBox()
        self.kokoro_voice_combo.addItems(["if_sara", "im_nicola"])
        self.kokoro_voice_combo.setCurrentText(self.config_data.kokoro_voice)
        self.kokoro_speed_spin = QDoubleSpinBox()
        self.kokoro_speed_spin.setRange(0.5, 2.0)
        self.kokoro_speed_spin.setSingleStep(0.1)
        self.kokoro_speed_spin.setValue(self.config_data.kokoro_speed)
        self._kokoro_speed_original = self.config_data.kokoro_speed
        self._kokoro_speed_changed = False
        if self.kokoro_speed_spin.value() != self._kokoro_speed_original:
            self.kokoro_speed_spin.setToolTip(
                f"Saved value: {self._kokoro_speed_original!r}. It will be retained until changed."
            )
        self.kokoro_speed_spin.valueChanged.connect(self._mark_kokoro_speed_changed)

        self.n_threads_spin = QSpinBox()
        self.n_threads_spin.setRange(1, 256)
        self.n_threads_spin.setValue(self.config_data.n_threads)

        self.n_gpu_layers_spin = QSpinBox()
        self.n_gpu_layers_spin.setRange(-1, 999)
        self.n_gpu_layers_spin.setSpecialValueText("All")
        self.n_gpu_layers_spin.setValue(self.config_data.n_gpu_layers)

        self.gpu_mode_combo = QComboBox()
        self.gpu_mode_combo.addItem("Auto", "auto")
        self.gpu_mode_combo.addItem("Manual", "manual")
        self.gpu_mode_combo.addItem("CPU only", "cpu")
        self.gpu_mode_combo.setCurrentIndex(max(0, self.gpu_mode_combo.findData(self.config_data.gpu_mode)))
        self.gpu_mode_combo.currentIndexChanged.connect(self.update_performance_profile)

        self.flash_attention_check = QCheckBox("Flash Attention")
        self.flash_attention_check.setChecked(self.config_data.flash_attention)
        self.flash_attention_check.toggled.connect(self.update_performance_profile)

        self.kv_cache_combo = QComboBox()
        self.kv_cache_combo.addItems(["q8_0", "f16", "q4_0"])
        self.kv_cache_combo.setCurrentText(self.config_data.kv_cache_type)
        self.kv_cache_combo.currentTextChanged.connect(self.update_performance_profile)

        self.gpu_profile_label = QLabel()
        self.gpu_profile_label.setObjectName("hint")
        self.update_performance_profile()

        self.thinking_check = QCheckBox("Thinking")
        self.thinking_check.setChecked(self.config_data.thinking)
        self.thinking_check.setToolTip("Enable reasoning if supported by the GGUF chat template")

        self.stream_check = QCheckBox("Streaming")
        self.stream_check.setChecked(self.config_data.stream)

        self.unload_after_generate_check = QCheckBox("Unload model after response")
        self.unload_after_generate_check.setChecked(self.config_data.unload_after_generate)

        self.chat_font_combo = QFontComboBox()
        self.chat_font_combo.setCurrentFont(QFont(self.config_data.chat_font_family))
        self.chat_font_combo.currentFontChanged.connect(self.apply_chat_font)

        self.chat_font_size_spin = QSpinBox()
        self.chat_font_size_spin.setRange(8, 28)
        self.chat_font_size_spin.setSingleStep(1)
        self.chat_font_size_spin.setSuffix(" pt")
        self.chat_font_size_spin.setValue(self.config_data.chat_font_size)
        self.chat_font_size_spin.valueChanged.connect(self.apply_chat_font)

        self.save_button = QPushButton("Save settings")
        self.save_button.setObjectName("primaryButton")
        self.save_button.clicked.connect(self.save_current_config)

        self.cfg_no_wheel_controls = {
            self.system_prompt_combo,
            self.temperature_spin,
            self.top_p_spin,
            self.num_predict_spin,
            self.num_ctx_spin,
            self.n_threads_spin,
            self.n_gpu_layers_spin,
            self.gpu_mode_combo,
            self.kv_cache_combo,
            self.chat_font_combo,
            self.chat_font_size_spin,
        }
        for control in self.cfg_no_wheel_controls:
            control.installEventFilter(self)

        self.prompt_edit.textChanged.connect(self._update_context_warning)
        self.system_prompt_edit.textChanged.connect(self._update_context_warning)
        self.num_ctx_spin.valueChanged.connect(self._update_context_warning)
        self.prompt_edit.textChanged.connect(self._invalidate_token_count)
        self.system_prompt_edit.textChanged.connect(self._invalidate_token_count)
        self.num_ctx_spin.valueChanged.connect(self._invalidate_token_count)
        self.model_combo.currentTextChanged.connect(self._invalidate_token_count)
        self.model_combo.currentTextChanged.connect(self._model_context_changed)
        self.mmproj_edit.textChanged.connect(self._invalidate_token_count)
        self.thinking_check.toggled.connect(self._invalidate_token_count)
        self.temperature_spin.valueChanged.connect(self._invalidate_token_count)
        self.top_p_spin.valueChanged.connect(self._invalidate_token_count)
        self.num_predict_spin.valueChanged.connect(self._invalidate_token_count)
        self.n_threads_spin.valueChanged.connect(self._invalidate_token_count)
        self.n_gpu_layers_spin.valueChanged.connect(self._invalidate_token_count)
        self.gpu_mode_combo.currentIndexChanged.connect(self._invalidate_token_count)
        self.flash_attention_check.toggled.connect(self._invalidate_token_count)
        self.kv_cache_combo.currentTextChanged.connect(self._invalidate_token_count)
        self.stream_check.toggled.connect(self._invalidate_token_count)
        self.unload_after_generate_check.toggled.connect(self._invalidate_token_count)
        self.chat_font_combo.currentFontChanged.connect(self._invalidate_token_count)
        self.chat_font_size_spin.valueChanged.connect(self._invalidate_token_count)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.storage_label = QLabel("Storage: main files")
        self.storage_retry_button = QPushButton("Restore saving…")
        self.storage_retry_button.clicked.connect(self.retry_storage)
        self.status.addPermanentWidget(self.storage_label)
        self.status.addPermanentWidget(self.storage_retry_button)
        self.status.showMessage("Ready")

    def _start_resource_monitor(self) -> None:
        self._gpu_process = QProcess(self)
        self._gpu_process.finished.connect(self._gpu_sample_finished)
        self._gpu_process.errorOccurred.connect(self._gpu_sample_error)
        self._gpu_timeout = QTimer(self)
        self._gpu_timeout.setSingleShot(True)
        self._gpu_timeout.timeout.connect(self._gpu_process.kill)
        self._resource_timer = QTimer(self)
        self._resource_timer.setInterval(3000)
        self._resource_timer.timeout.connect(self._update_resource_indicators)
        self._resource_timer.start()
        self._update_resource_indicators()

    def _update_resource_indicators(self) -> None:
        memory = system_memory()
        if memory:
            used, total = memory
            self.ram_usage_label.setText(f"RAM {used / 1024**3:.1f} / {total / 1024**3:.1f} GiB")
        else:
            self.ram_usage_label.setText("RAM: unavailable")
        self._update_model_state()
        if self._attachment_cache is not None:
            try:
                unchanged = attachment_fingerprint(self.attachment_paths) == self._attachment_cache[0]
            except (OSError, ValueError):
                unchanged = False
            if not unchanged:
                self._attachment_cache = None
                self.token_preview_label.setText("An attachment changed: count tokens again.")
        if self._gpu_process.state() != QProcess.ProcessState.NotRunning:
            return
        binary = shutil.which("nvidia-smi")
        if binary is None:
            self.vram_usage_label.setText("VRAM: unavailable")
            return
        self._gpu_process.start(binary, ["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])
        self._gpu_timeout.start(2500)

    def _gpu_sample_finished(self, exit_code, _exit_status) -> None:
        self._gpu_timeout.stop()
        output = bytes(self._gpu_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        memory = parse_nvidia_memory(output) if exit_code == 0 else None
        if memory:
            used, total = memory
            self.vram_usage_label.setText(f"VRAM GPU 0 {used / 1024:.1f} / {total / 1024:.1f} GiB")
        else:
            self.vram_usage_label.setText("VRAM: unavailable")

    def _gpu_sample_error(self, _error) -> None:
        self._gpu_timeout.stop()
        self.vram_usage_label.setText("VRAM: unavailable")

    def _update_model_state(self) -> None:
        config = self.current_config()
        state = LLAMA_RUNTIME.model_state(config, effective_gpu_layers(config))
        if getattr(self, "is_unloading", False):
            text = "Model: unloading…"
        elif state == "loading":
            text = "Model: loading…"
        elif state == "different":
            text = "Model: settings changed"
        elif state == "ready":
            text = "Model: in use" if self.is_generating or self.is_generating_title or self.is_counting_tokens else "Model: ready"
        elif self.is_generating or self.is_counting_tokens:
            text = "Model: preparing…"
        else:
            text = "Model: not loaded"
        self.model_state_label.setText(text)
        self._update_context_display()

    def _build_layout(self) -> None:
        chat_root = QHBoxLayout(self.chat_tab)
        chat_root.setContentsMargins(18, 18, 18, 18)
        chat_root.setSpacing(16)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(16, 18, 16, 16)
        sidebar_layout.setSpacing(12)
        sidebar_title = QLabel("Conversations")
        sidebar_title.setObjectName("sectionTitle")
        sidebar_caption = QLabel("Your local chats")
        sidebar_caption.setObjectName("hint")
        sidebar_layout.addWidget(sidebar_title)
        sidebar_layout.addWidget(sidebar_caption)
        sidebar_layout.addWidget(self.chat_list, 1)
        sidebar_actions = QHBoxLayout()
        sidebar_actions.addWidget(self.new_chat_button)
        sidebar_actions.addWidget(self.delete_chat_button)
        sidebar_layout.addLayout(sidebar_actions)
        chat_root.addWidget(sidebar)

        chat_layout = QVBoxLayout()
        chat_layout.setSpacing(12)
        chat_root.addLayout(chat_layout, 1)

        header = QFrame()
        header.setObjectName("panel")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 16, 12)
        model_caption = QLabel("MODEL")
        model_caption.setObjectName("eyebrow")
        header_layout.addWidget(model_caption)
        header_layout.addSpacing(6)
        header_layout.addWidget(self.model_combo, 1)
        header_layout.addWidget(self.refresh_button)
        chat_layout.addWidget(header)
        code_controls = QHBoxLayout()
        code_controls.addWidget(QLabel("Mode"))
        code_controls.addWidget(self.mode_combo)
        code_controls.addWidget(self.workspace_button)
        code_controls.addWidget(self.workspace_label, 1)
        code_controls.addWidget(self.code_review_button)
        chat_layout.addLayout(code_controls)
        self._update_mode_controls()

        indicators = QHBoxLayout()
        indicators.setContentsMargins(5, 0, 5, 0)
        indicators.setSpacing(14)
        indicators.addWidget(self.model_state_label)
        indicators.addStretch(1)
        indicators.addWidget(self.ram_usage_label)
        indicators.addWidget(self.vram_usage_label)
        chat_layout.addLayout(indicators)

        chat_layout.addWidget(self.chat_view, 1)
        chat_layout.addWidget(self.token_stats_label)
        chat_layout.addWidget(self.context_warning_label)

        composer = QFrame()
        composer.setObjectName("composer")
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(14, 9, 14, 11)
        composer_layout.setSpacing(6)
        composer_header = QHBoxLayout()
        composer_title = QLabel("Your message")
        composer_title.setObjectName("sectionTitle")
        shortcut_hint = QLabel("Ctrl + Enter to send")
        shortcut_hint.setObjectName("hint")
        composer_header.addWidget(composer_title)
        composer_header.addStretch(1)
        composer_header.addWidget(self.count_tokens_button)
        composer_header.addWidget(shortcut_hint)
        composer_layout.addLayout(composer_header)
        composer_layout.addWidget(self.prompt_edit)

        attachment_layout = QHBoxLayout()
        self.attachment_label = QLabel("Attachments")
        self.attachment_label.setObjectName("hint")
        attachment_layout.addWidget(self.attachment_label)
        attachment_layout.addWidget(self.attachment_combo, 1)
        attachment_layout.addWidget(self.attachment_button)
        attachment_layout.addWidget(self.remove_attachment_button)
        composer_layout.addLayout(attachment_layout)
        composer_layout.addWidget(self.token_preview_label)

        actions = QHBoxLayout()
        actions.addWidget(self.dictate_button)
        actions.addWidget(self.cancel_dictation_button)
        actions.addWidget(self.read_response_button)
        actions.addWidget(self.read_chat_button)
        actions.addWidget(self.stop_voice_button)
        actions.addWidget(self.clear_button)
        actions.addStretch(1)
        actions.addWidget(self.stop_button)
        actions.addWidget(self.generate_button)
        composer_layout.addLayout(actions)
        chat_layout.addWidget(composer)

        cfg_outer = QVBoxLayout(self.cfg_tab)
        cfg_outer.setContentsMargins(0, 0, 0, 0)
        cfg_scroll = QScrollArea()
        cfg_scroll.setObjectName("configScroll")
        cfg_scroll.setWidgetResizable(True)
        cfg_scroll.setFrameShape(QFrame.Shape.NoFrame)
        cfg_content = QWidget()
        cfg_content.setObjectName("configContent")
        cfg_scroll.setWidget(cfg_content)
        cfg_outer.addWidget(cfg_scroll)
        cfg_layout = QVBoxLayout(cfg_content)
        cfg_layout.setContentsMargins(22, 22, 22, 22)
        cfg_layout.setSpacing(14)

        form = QFrame()
        form.setObjectName("panel")
        form_layout = QGridLayout(form)
        form_layout.setContentsMargins(18, 18, 18, 18)
        form_layout.setHorizontalSpacing(14)
        form_layout.setVerticalSpacing(12)
        form_layout.setColumnStretch(1, 1)

        title = QLabel("Settings")
        title.setObjectName("title")
        form_layout.addWidget(title, 0, 0, 1, 2)
        mmproj_layout = QHBoxLayout()
        mmproj_layout.addWidget(self.mmproj_edit, 1)
        mmproj_layout.addWidget(self.mmproj_button)
        form_layout.addWidget(QLabel("Image projector"), 1, 0)
        form_layout.addLayout(mmproj_layout, 1, 1)
        prompt_file_layout = QHBoxLayout()
        prompt_file_layout.addWidget(self.system_prompt_file_edit, 1)
        prompt_file_layout.addWidget(self.system_prompt_browse_button)
        prompt_file_layout.addWidget(self.system_prompt_reload_button)
        form_layout.addWidget(QLabel("System prompt file"), 2, 0)
        form_layout.addLayout(prompt_file_layout, 2, 1)

        prompt_select_layout = QHBoxLayout()
        prompt_select_layout.addWidget(self.system_prompt_combo, 1)
        prompt_select_layout.addWidget(self.system_prompt_new_button)
        prompt_select_layout.addWidget(self.system_prompt_save_button)
        form_layout.addWidget(QLabel("System prompt"), 3, 0)
        form_layout.addLayout(prompt_select_layout, 3, 1)
        form_layout.addWidget(QLabel("Prompt text"), 4, 0, Qt.AlignTop)
        form_layout.addWidget(self.system_prompt_edit, 4, 1)
        form_layout.addWidget(QLabel("Temperature"), 5, 0)
        form_layout.addWidget(self.temperature_spin, 5, 1)
        form_layout.addWidget(QLabel("Top P"), 6, 0)
        form_layout.addWidget(self.top_p_spin, 6, 1)
        form_layout.addWidget(QLabel("Maximum tokens"), 7, 0)
        form_layout.addWidget(self.num_predict_spin, 7, 1)
        form_layout.addWidget(QLabel("Context window"), 8, 0)
        num_ctx_layout = QHBoxLayout()
        num_ctx_layout.addWidget(self.num_ctx_spin)
        num_ctx_layout.addWidget(self.num_ctx_button)
        num_ctx_layout.addWidget(self.num_ctx_source_label, 1)
        form_layout.addLayout(num_ctx_layout, 8, 1)
        performance_layout = QGridLayout()
        performance_layout.setHorizontalSpacing(10)
        performance_layout.setVerticalSpacing(9)
        performance_layout.addWidget(QLabel("Mode"), 0, 0)
        performance_layout.addWidget(self.gpu_mode_combo, 0, 1)
        performance_layout.addWidget(QLabel("GPU layers"), 0, 2)
        performance_layout.addWidget(self.n_gpu_layers_spin, 0, 3)
        performance_layout.addWidget(QLabel("CPU threads"), 0, 4)
        performance_layout.addWidget(self.n_threads_spin, 0, 5)
        performance_layout.addWidget(self.flash_attention_check, 1, 0, 1, 2)
        performance_layout.addWidget(QLabel("KV cache"), 1, 2)
        performance_layout.addWidget(self.kv_cache_combo, 1, 3)
        performance_layout.setColumnStretch(6, 1)
        form_layout.addWidget(QLabel("Performance"), 9, 0, Qt.AlignTop)
        performance_box = QVBoxLayout()
        performance_box.addLayout(performance_layout)
        self.gpu_profile_label.setWordWrap(True)
        performance_box.addWidget(self.gpu_profile_label)
        form_layout.addLayout(performance_box, 9, 1)
        form_layout.addWidget(QLabel("Output"), 10, 0)

        output_options = QHBoxLayout()
        output_options.setSpacing(18)
        output_options.addWidget(self.stream_check)
        output_options.addWidget(self.thinking_check)
        output_options.addWidget(self.unload_after_generate_check)
        output_options.addStretch(1)
        form_layout.addLayout(output_options, 10, 1)
        form_layout.addWidget(QLabel("Chat font"), 11, 0)

        font_options = QHBoxLayout()
        font_options.addWidget(self.chat_font_combo, 1)
        font_options.addWidget(self.chat_font_size_spin)
        form_layout.addLayout(font_options, 11, 1)
        voice_form = QGridLayout()
        for row, (label, widget) in enumerate((("Local Whisper model", self.whisper_model_edit),
                                                ("Speech engine", self.tts_engine_combo),
                                                ("Python Kokoro", self.kokoro_python_edit),
                                                ("Kokoro voice", self.kokoro_voice_combo),
                                                ("Kokoro speed", self.kokoro_speed_spin))):
            voice_form.addWidget(QLabel(label), row, 0)
            voice_form.addWidget(widget, row, 1)
        form_layout.addWidget(QLabel("Optional speech"), 12, 0, Qt.AlignTop)
        form_layout.addLayout(voice_form, 12, 1)
        form_layout.addWidget(self.save_button, 13, 1, alignment=Qt.AlignRight)
        cfg_layout.addWidget(form)
        cfg_layout.addStretch(1)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.Wheel
            and watched in getattr(self, "cfg_no_wheel_controls", set())
        ):
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    def _build_actions(self) -> None:
        self.send_action = QAction(self)
        self.send_action.setShortcuts([QKeySequence("Ctrl+Return"), QKeySequence("Ctrl+Enter")])
        self.send_action.triggered.connect(self._submit_message)
        self.addAction(self.send_action)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QTabWidget::pane, QWidget#configContent, QScrollArea#configScroll {
                background: #f1f5f3;
                color: #233834;
            }
            QWidget {
                color: #233834;
                font-size: 13px;
            }
            QLabel, QCheckBox {
                background: transparent;
            }
            QTabWidget::pane {
                border: 0;
                top: -1px;
            }
            QTabBar::tab {
                background: transparent;
                color: #687d77;
                padding: 11px 22px 10px 22px;
                margin-left: 8px;
                border: 0;
                border-bottom: 3px solid transparent;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                color: #126b5d;
                border-bottom: 3px solid #18816f;
            }
            QTabBar::tab:hover:!selected { color: #2d554a; }
            QFrame#panel, QFrame#sidebar, QFrame#composer {
                background: #ffffff;
                border: 1px solid #dce7e2;
                border-radius: 12px;
            }
            QLabel#title { font-size: 20px; font-weight: 700; color: #193d35; }
            QLabel#sectionTitle { font-size: 14px; font-weight: 700; color: #25473e; }
            QLabel#eyebrow { font-size: 11px; font-weight: 700; color: #718980; }
            QLabel#hint { color: #71877e; font-size: 12px; }
            QLabel#modelState { color: #296858; font-size: 12px; font-weight: 600; }
            QLabel#resourceHint { color: #71877e; font-size: 11px; }
            QLabel#contextWarning { color: #986025; font-size: 12px; padding: 2px 5px; }
            QLabel#tokenStats {
                background: transparent;
                color: #748980;
                padding: 0 5px;
                font-size: 11px;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QListWidget {
                background: #fbfcfb;
                color: #263d36;
                border: 1px solid #d4e1da;
                border-radius: 8px;
                padding: 7px 9px;
                selection-background-color: #b6e0d1;
                selection-color: #173c32;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {
                border: 1px solid #50a68d;
                background: #ffffff;
            }
            QTextEdit#chatView {
                background: #ffffff;
                border: 1px solid #dce7e2;
                border-radius: 12px;
                padding: 6px;
            }
            QTextEdit#promptInput { background: #f8fbf9; }
            QListWidget#conversationList {
                border: 0;
                background: transparent;
                outline: 0;
                padding: 0;
            }
            QListWidget#conversationList::item {
                border-radius: 7px;
                padding: 10px 9px;
                margin-bottom: 3px;
                color: #49635a;
            }
            QListWidget#conversationList::item:selected {
                background: #e4f2eb;
                color: #126352;
                font-weight: 600;
            }
            QListWidget#conversationList::item:hover:!selected { background: #f0f7f3; }
            QPushButton {
                background: #f4f8f5;
                color: #36584c;
                border: 1px solid #d7e5dc;
                border-radius: 8px;
                padding: 8px 13px;
                font-weight: 600;
            }
            QPushButton:hover { background: #e7f2eb; border-color: #bdd9c9; }
            QPushButton:pressed { background: #d7eade; }
            QPushButton:disabled { color: #a4b3ac; background: #f4f6f4; border-color: #e9eeea; }
            QPushButton#primaryButton {
                background: #187b68;
                border: 1px solid #187b68;
                color: #ffffff;
                padding-left: 20px;
                padding-right: 20px;
            }
            QPushButton#primaryButton:hover { background: #126b59; border-color: #126b59; }
            QPushButton#primaryButton:pressed { background: #0e5749; }
            QPushButton#primaryButton:disabled { color: #aac3b9; background: #e4efea; border-color: #e4efea; }
            QCheckBox { spacing: 7px; }
            QScrollBar:vertical { background: transparent; width: 10px; margin: 3px; }
            QScrollBar::handle:vertical { background: #c9d9cf; border-radius: 4px; min-height: 28px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QStatusBar { background: #e8f0eb; color: #60796e; }
            """
        )
        self.apply_chat_font()

    def refresh_models(self) -> None:
        if (
            self.is_generating
            or getattr(self, "code_thread", None) is not None
            or self.is_counting_tokens
            or self.is_loading_models
            or self.is_loading_context
            or self.is_generating_title
            or self.is_unloading
            or self._close_pending
        ):
            return

        models_dir = self.models_dir.strip()
        if not models_dir:
            QMessageBox.information(self, "Folder missing", "Enter the GGUF models folder.")
            return

        self.status.showMessage("Reading models...")
        self.is_loading_models = True
        self._update_buttons()

        worker = ModelWorker(models_dir)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._handle_models)
        worker.failed.connect(self._handle_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(
            lambda: self._finish_model_refresh(thread, worker)
        )
        thread.finished.connect(thread.deleteLater)
        self.model_worker = worker
        self.model_thread = thread
        thread.start()

    def update_performance_profile(self, *_args) -> None:
        if not hasattr(self, "gpu_mode_combo"):
            return
        mode = str(self.gpu_mode_combo.currentData())
        if mode == "cpu":
            description = "CPU only"
        elif mode == "manual":
            layers = int(self.n_gpu_layers_spin.value())
            description = f"Manual: {'all' if layers == -1 else layers} GPU layers"
        else:
            description = "Auto: memory and layers managed by llama.cpp"
        self.gpu_profile_label.setText(
            f"{description} · Flash Attention "
            f"{'enabled' if self.flash_attention_check.isChecked() else 'disabled'} · "
            f"KV {self.kv_cache_combo.currentText()}"
        )
        self.n_gpu_layers_spin.setEnabled(mode == "manual")

    def _model_context_changed(self, *_args) -> None:
        self._declared_model = ""
        self._declared_context = None
        self._context_refresh_needed = True
        self._update_context_display()
        if hasattr(self, "_context_timer"):
            self._context_timer.start()

    def _update_context_display(self, *_args) -> None:
        if not hasattr(self, "num_ctx_source_label"):
            return
        model = self.model_combo.currentText().strip()
        declared = self._declared_context if self._declared_model == model else None
        declared_text = str(declared) if declared else "unavailable"
        config = self.current_config()
        effective = LLAMA_RUNTIME.effective_context(config, effective_gpu_layers(config))
        actual_text = str(effective) if effective else "unavailable (server not loaded or value not exposed)"
        if effective is None:
            previous = LLAMA_RUNTIME.running_context()
            if previous:
                actual_text = f"{previous} (server with different settings)"
        self.num_ctx_source_label.setText(
            f"GGUF declared: {declared_text} | Server requested: {config.num_ctx} | actual: {actual_text}"
        )

    def refresh_context_window(self) -> None:
        if (
            self.is_generating
            or getattr(self, "code_thread", None) is not None
            or self.is_counting_tokens
            or self.is_loading_models
            or self.is_loading_context
            or self.is_generating_title
            or self.is_unloading
            or self._close_pending
        ):
            if self._context_refresh_needed and not self._close_pending:
                self._context_timer.start()
            return

        model = self.model_combo.currentText().strip()
        if not model:
            self._context_refresh_needed = False
            self._update_context_display()
            return

        self._context_refresh_needed = False
        self._context_timer.stop()
        self.status.showMessage("Reading context window from GGUF...")
        self.num_ctx_source_label.setText("Context window: reading...")
        self.is_loading_context = True
        self._update_buttons()

        worker = ModelContextWorker(self.current_config())
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._handle_context_window)
        worker.failed.connect(self._handle_context_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(
            lambda: self._finish_context_refresh(thread, worker)
        )
        thread.finished.connect(thread.deleteLater)
        self.context_worker = worker
        self.context_thread = thread
        thread.start()

    def _update_mode_controls(self, *_args) -> None:
        code_mode = self.mode_combo.currentData() == "code"
        self.workspace_button.setVisible(code_mode)
        self.workspace_label.setVisible(code_mode)
        self.code_review_button.setVisible(code_mode)
        if hasattr(self, "send_action"):
            self._update_buttons()

    def _submit_message(self) -> None:
        if self._close_pending:
            return
        if self.mode_combo.currentData() == "code":
            self.start_code_assistant()
        else:
            self.generate()

    def choose_code_workspace(self) -> None:
        if self._close_pending or self.code_thread is not None:
            return
        if self.code_proposals:
            answer = QMessageBox.question(self, "Discard proposals?", "Changing workspace discards the current diff. Continue?",
                                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                          QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        selected = QFileDialog.getExistingDirectory(self, "Select workspace")
        if not selected:
            return
        answer = QMessageBox.question(
            self, "Workspace access",
            "Allow Code Assistant to read and search eligible files in this workspace for this session?\n\n"
            f"{selected}\n\nFiles can contain private information. Contents are sent to the local model; "
            "model replies, file names and suggested commands may be saved in chat history. "
            "Normal app storage may write chat or settings inside this folder. "
            "Symlinks and sensitive paths are excluded. This is not a sandbox.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            with Workspace(selected) as workspace:
                info = os.fstat(workspace.fd)
                self.code_workspace = (workspace.root, (info.st_dev, info.st_ino))
        except (OSError, WorkspaceError) as exc:
            QMessageBox.warning(self, "Workspace unavailable", str(exc))
            return
        self.code_proposals = {}
        self.workspace_label.setText(self.code_workspace[0])
        self._update_buttons()

    def start_code_assistant(self) -> None:
        if (self._close_pending or self.code_thread is not None or self.is_generating or self.is_counting_tokens
                or self.is_loading_models or self.is_loading_context or self.is_generating_title
                or self.is_unloading or self.dictation_process is not None or self.chat_store_read_only):
            return
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.information(self, "Request missing", "Enter a request for Code Assistant.")
            return
        if not self.model_combo.currentText().strip():
            QMessageBox.information(self, "Model missing", "Select a local GGUF model.")
            return
        if not self.code_workspace:
            QMessageBox.information(self, "Workspace required", "Select a workspace and grant session access first.")
            return
        if self.attachment_paths:
            QMessageBox.information(self, "Attachments not supported", "Remove the selected attachments or switch to Chat mode. Code Assistant reads files through the workspace.")
            return
        if self.code_proposals:
            answer = QMessageBox.question(self, "Discard proposals?", "Starting a new request discards the current diff. Continue?",
                                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                          QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.code_proposals = {}
        self._append_chat("Tu", prompt)
        self.prompt_edit.clear()
        self._append_chat("Code Assistant", "Starting workspace analysis…")
        path, identity = self.code_workspace
        worker = CodeAssistantWorker(path, identity, self.current_config(), prompt)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.event.connect(self._code_event)
        worker.finished.connect(self._code_finished)
        worker.failed.connect(self._code_finished)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._finish_code_thread(thread, worker))
        thread.finished.connect(thread.deleteLater)
        self.code_thread, self.code_worker = thread, worker
        self._update_buttons()
        thread.start()

    def _code_event(self, message):
        self._append_chat("Code Assistant", message)
        self.status.showMessage(message)

    def _code_finished(self, message, proposals):
        self.code_proposals = proposals
        self._code_event(message)
        self.save_current_conversation()
        self._update_buttons()

    def _finish_code_thread(self, thread, worker):
        if self.code_thread is thread and self.code_worker is worker:
            self.code_thread = None
            self.code_worker = None
            self._update_buttons()

    def review_code_diff(self):
        if not self.code_proposals or self._close_pending:
            return
        text = '\n'.join(self.code_proposals.values())
        dialog = QDialog(self)
        dialog.setWindowTitle("Review proposed diff")
        dialog.resize(850, 600)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Proposal only. Proposed code changes have not been applied."))
        preview = QTextEdit()
        preview.setReadOnly(True)
        preview.setPlainText(text)
        layout.addWidget(preview)
        save = QPushButton("Export diff…")
        def export():
            target, _ = QFileDialog.getSaveFileName(dialog, "Export diff outside the workspace", "", "Diff (*.diff *.patch);;All files (*)")
            if not target:
                return
            try:
                export_diff(target, text, self.code_workspace[1])
            except (OSError, WorkspaceError) as exc:
                QMessageBox.warning(dialog, "Export failed", str(exc))
                return
            QMessageBox.information(dialog, "Diff exported", "The diff was exported. The proposed changes were not applied.")
        save.clicked.connect(export)
        layout.addWidget(save)
        dialog.exec()

    def generate(self) -> None:
        if (
            self._close_pending
            or getattr(self, "code_thread", None) is not None
            or self.chat_store_read_only
            or self.is_counting_tokens
            or self.is_generating
            or self.is_loading_models
            or self.is_loading_context
            or self.is_generating_title
            or self.is_unloading
            or self.dictation_process is not None
        ):
            return

        prompt = self.prompt_edit.toPlainText().strip()
        model = self.model_combo.currentText().strip()
        if not prompt:
            QMessageBox.information(self, "Prompt missing", "Enter a prompt before generating.")
            return
        if not model:
            QMessageBox.information(self, "Model missing", "Select a local GGUF model.")
            return

        if not self._validate_attachments():
            return
        attachments = self.attachment_paths.copy()
        prepared = None
        if self._attachment_cache is not None:
            try:
                if attachment_fingerprint(attachments) == self._attachment_cache[0]:
                    prepared = self._attachment_cache[1]
                else:
                    self._attachment_cache = None
                    self.token_preview_label.setText("An attachment changed: count tokens again.")
                    QMessageBox.information(self, "Attachment changed", "An attachment changed after counting. Count again or send without counting.")
                    return
            except (OSError, ValueError):
                self._attachment_cache = None
                QMessageBox.warning(self, "Attachment unavailable", "An attachment is no longer available. Check the selection.")
                return

        self.save_current_config(show_status=False)
        self.last_generation_stats = None
        self.pending_user_message_index = self._append_chat("Tu", prompt)
        for path in attachments:
            is_image = Path(path).suffix.lower() in IMAGE_MIME_TYPES
            self._append_chat("Immagine" if is_image else "Documento", Path(path).name)
        self.pending_assistant_message_index = self._append_chat("llama.cpp", "")
        self.prompt_edit.clear()
        turns = len(self.conversation_history) // 2
        self.status.showMessage(f"Generating... context: {turns} turns")
        self.is_generating = True
        self.stop_requested_by_user = False
        self.pending_user_prompt = prompt
        self.pending_history_prompt = prompt
        self._update_context_warning()
        self._update_buttons()

        worker = GenerateWorker(
            self.current_config(),
            prompt,
            history=self.conversation_history.copy(),
            attachments=attachments,
            prepared_attachments=prepared,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.chunk.connect(self._append_to_last_message)
        worker.prepared.connect(self._handle_prepared_prompt)
        worker.stats.connect(self._handle_generation_stats)
        worker.phase.connect(self._handle_generation_phase)
        worker.finished.connect(self._handle_generation_done)
        worker.failed.connect(self._handle_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(
            lambda: self._finish_generation_thread(thread, worker)
        )
        thread.finished.connect(thread.deleteLater)
        self.generate_worker = worker
        self.generate_thread = thread
        thread.start()

    def stop_generation(self) -> None:
        if getattr(self, "code_worker", None) is not None:
            self.code_worker.request_stop()
            self.status.showMessage("Stopping Code Assistant…")
            self.stop_button.setDisabled(True)
            return
        if self.is_counting_tokens and self.count_worker is not None:
            self.count_worker.request_stop()
            self.status.showMessage("Stopping token count…")
            self.stop_button.setDisabled(True)
            return
        if self.is_generating_title and self.title_worker is not None:
            self.title_worker.request_stop()
            self.status.showMessage("Stopping title generation…")
            self.stop_button.setDisabled(True)
            return
        if not self.is_generating or self.generate_worker is None:
            return
        self._request_generation_stop()
        self.status.showMessage("Stopping response...")
        self.stop_button.setDisabled(True)

    def _request_generation_stop(self) -> None:
        self.stop_requested_by_user = True
        if self.generate_worker is not None:
            self.generate_worker.request_stop()

    def _handle_prepared_prompt(self, content: str) -> None:
        self.pending_history_prompt = content
        self._update_context_warning()

    def _handle_models(self, models: list[str], warnings: list[str]) -> None:
        current = self.model_combo.currentText().strip()
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if current in models:
            self.model_combo.setCurrentText(current)
        elif current:
            basename = Path(current).name
            match = next((model for model in models if Path(model).name == basename), "")
            if match:
                self.model_combo.setCurrentText(match)
            elif models:
                preferred = next((model for model in models if "Q4_K_M" in model), models[0])
                self.model_combo.setCurrentText(preferred)
        elif models:
            preferred = next((model for model in models if "Q4_K_M" in model), models[0])
            self.model_combo.setCurrentText(preferred)
        self.update_performance_profile()
        self.status.showMessage(f"Models found: {len(models)}")
        if warnings:
            QMessageBox.warning(self, "Incomplete GGUF models", "\n".join(warnings))

    def _handle_context_window(self, context_window: int, source: str) -> None:
        model = self.context_worker.config.model if self.context_worker else ""
        if model != self.model_combo.currentText().strip():
            return
        self._declared_model = model
        self._declared_context = context_window if context_window > 0 else None
        self._update_context_display()
        value = str(context_window) if context_window > 0 else "unavailable"
        self.status.showMessage(f"Context declared in GGUF: {value}")

    def _handle_context_error(self, message: str) -> None:
        model = self.context_worker.config.model if self.context_worker else ""
        if model != self.model_combo.currentText().strip():
            return
        self._declared_model = model
        self._declared_context = None
        self._update_context_display()
        self.status.showMessage(message)

    def _start_title_generation(self, config: AppConfig) -> bool:
        if self._close_pending or self.is_generating_title or not config.model:
            return False
        chat = self._current_conversation()
        if chat is None or chat.get("title_source") == "ollama":
            return False
        if not self.pending_user_prompt.strip():
            return False
        assistant_text = self._last_assistant_text().strip()
        if not assistant_text:
            return False

        self.is_generating_title = True
        self._update_buttons()
        worker = TitleWorker(
            self.current_conversation_id,
            config,
            self.pending_user_prompt.strip(),
            assistant_text,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._handle_title_generated)
        worker.failed.connect(self._handle_title_error)
        worker.cancelled.connect(self._handle_title_cancelled)
        worker.cancelled.connect(thread.quit)
        worker.cancelled.connect(worker.deleteLater)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(
            lambda: self._finish_title_generation(thread, worker)
        )
        thread.finished.connect(thread.deleteLater)
        self.title_worker = worker
        self.title_thread = thread
        thread.start()
        return True

    def _handle_title_generated(self, chat_id: str, title: str) -> None:
        for chat in self.conversations:
            if chat.get("id") == chat_id:
                chat["title"] = title
                chat["title_source"] = "ollama"
                chat["updated_at"] = now_iso()
                break
        self._save_chat_store()
        self._refresh_conversation_list()
        self.status.showMessage(f"Chat title: {title}")

    def _handle_title_cancelled(self) -> None:
        self.status.showMessage("Title generation stopped")

    def _handle_title_error(self, _chat_id: str, message: str) -> None:
        self.status.showMessage(message)

    def _handle_generation_done(self) -> None:
        self._flush_stream_updates()
        if self.stop_requested_by_user:
            if self.last_generation_stats is not None:
                self._apply_token_stats(self.last_generation_stats)
            if self._last_assistant_text().strip():
                self._commit_conversation_turn()
                self.status.showMessage("Response stopped and saved")
            else:
                # Ripristina anche un'eventuale bozza scritta durante l'attesa.
                draft = self.prompt_edit.toPlainText()
                restored = self.pending_user_prompt + ("\n\n" + draft if draft.strip() else "")
                attachments = list(self.attachment_paths)
                self._discard_pending_turn()
                self.prompt_edit.setPlainText(restored)
                recovery = "Prompt:\n" + restored
                if attachments:
                    recovery += "\n\nAttachment paths:\n" + "\n".join(attachments)
                self._append_chat("Bozza interrotta", recovery)
                self.status.showMessage("Response stopped: prompt restored and draft saved in the chat")
        else:
            if self.last_generation_stats is not None:
                self._apply_token_stats(self.last_generation_stats)
            self._commit_conversation_turn()
            self.save_current_conversation()
            config = self.generate_worker.config
            title_started = False if self._close_pending else self._start_title_generation(config)
            if config.unload_after_generate and title_started:
                self.pending_title_unload_config = config
                self.status.showMessage("Completed, generating chat title...")
            elif config.unload_after_generate and not self._close_pending:
                self._unload_current_model(config, show_status=True)
            else:
                self.status.showMessage("Completed")
        if self.stop_requested_by_user:
            self.save_current_conversation()
        elif self.pending_history_prompt != self.pending_user_prompt:
            self._clear_all_attachments()
        self.stop_requested_by_user = False
        self.pending_user_prompt = ""
        self.pending_history_prompt = ""
        self.pending_user_message_index = None
        self.pending_assistant_message_index = None
        self._update_context_warning()
        self._update_buttons()

    def _handle_error(self, message: str) -> None:
        self._flush_stream_updates()
        if self.pending_user_prompt:
            draft = self.prompt_edit.toPlainText()
            self.prompt_edit.setPlainText(
                self.pending_user_prompt + ("\n\n" + draft if draft.strip() else "")
            )
            if self.pending_assistant_message_index is not None and self._last_assistant_text().strip():
                self.chat_messages[self.pending_assistant_message_index]["text"] += "\n\n[Incomplete response]"
                self.render_chat()
                message += "\n\nThe partial response was preserved; the prompt was restored."
            else:
                self._discard_pending_turn()
                message += "\n\nThe prompt was restored."
        self.stop_requested_by_user = False
        self.pending_user_prompt = ""
        self.pending_history_prompt = ""
        self.pending_user_message_index = None
        self.pending_assistant_message_index = None
        self.last_generation_stats = None
        self._stats_dirty = False
        self._update_context_warning()
        self.save_current_conversation()
        self.status.showMessage(message)
        self._update_buttons()
        QMessageBox.critical(self, "ZamproBot", message)

    def _discard_pending_turn(self) -> None:
        """Remove a failed turn and its attachments from the view."""
        if self.pending_user_message_index is None:
            return
        del self.chat_messages[self.pending_user_message_index:]
        self.render_chat()

    def load_conversations(self) -> None:
        try:
            store = load_chat_store(self._chat_file.read())
        except OSError as exc:
            store = _empty_chat_store(f"Unable to read chat history: {exc}. Saving is disabled.", read_only=True)
        self._apply_chat_store(store)

    def _apply_chat_store(self, store: dict) -> None:
        self.chat_store_read_only = bool(store.get("read_only"))
        self._chat_extra = store.get("_store_extra", {})
        if self.chat_store_read_only:
            self._set_storage_state("Chat history", "blocked: recovery required")
        self.conversations = store["conversations"]
        self.current_conversation_id = store["current_id"]
        self._refresh_conversation_list()
        self._load_current_conversation()
        self._update_buttons()
        if store.get("warning"):
            QMessageBox.warning(self, "Chat history", store["warning"])

    def _set_storage_state(self, label: str, state: str | None) -> None:
        states = getattr(self, "_storage_states", None)
        if states is None:
            return
        if state:
            states[label] = state
        else:
            states.pop(label, None)
        text = " · ".join(f"{name}: {value}" for name, value in states.items())
        self.storage_label.setText(text or "Storage: main files")

    def retry_storage(self) -> None:
        """Reread without discarding local changes or overwriting conflicts."""
        if (self.is_generating or self.is_counting_tokens or self.is_loading_models
                or self.is_loading_context or self.is_generating_title or self._close_pending):
            QMessageBox.information(self, "Saving", "Wait for the current operation to finish.")
            return
        notices = []
        try:
            candidate = SnapshotFile(CONFIG_PATH)
            raw = candidate.read()
            same_baseline = self._config_baseline_known and candidate.version == self._config_file.version
            if same_baseline and (not self._config_file.loaded or
                                  str(CONFIG_PATH) in self._needs_reconciliation or
                                  "Settings" in self._storage_states):
                # Se il backup iniziale era fallito, lo si ripete prima di
                # consentire qualsiasi sostituzione del file originale.
                if not self._config_file.loaded:
                    try:
                        disk_config = load_config(raw, strict=True)
                        extra, needs_backup = config_parts(raw, disk_config)
                    except (UnicodeError, ValueError):
                        extra, needs_backup = {}, True
                    if needs_backup:
                        backup = preserve_bytes(CONFIG_PATH, raw)
                        notices.append(f"Original configuration preserved at {backup}.")
                    self._config_extra = extra
                self._config_file = candidate
                saved = self.save_current_config(show_status=False, allow_retry=True)
                if not saved or "Settings" in self._storage_states:
                    notices.append("Configuration not restored: saving failed or the file changed.")
                else:
                    notices.append("Configuration: normal saving restored.")
            elif not same_baseline or not self._config_file.loaded:
                original_config = None
                try:
                    disk_config = load_config(raw, strict=True)
                    original_config = json.loads(raw.decode("utf-8")) if raw is not None else None
                    extra, needs_backup = config_parts(raw, disk_config)
                except (UnicodeError, ValueError):
                    disk_config, extra, needs_backup = AppConfig(), {}, True
                current_config = config_payload(self.current_config())
                local_payload = dict(self._config_extra, **current_config)
                disk_payload = dict(extra, **config_payload(disk_config))
                if disk_payload == local_payload and (original_config is None or
                                                      retains_original(original_config, local_payload)):
                    if needs_backup:
                        backup = preserve_bytes(CONFIG_PATH, raw)
                        notices.append(f"Original configuration preserved at {backup}.")
                    self._config_file = candidate
                    self._config_baseline_known = True
                    self._config_extra = extra
                    self._needs_reconciliation.discard(str(CONFIG_PATH))
                    self._set_storage_state("Settings", None)
                    notices.append("Configuration: normal saving restored.")
                else:
                    self._set_storage_state("Settings", "conflict: reconciliation required")
                    notices.append("Configuration: the file and in-memory data differ. Neither was overwritten; reconcile them before retrying.")
        except (OSError, UnicodeError, ValueError) as exc:
            self._set_storage_state("Settings", "blocked: recovery required")
            notices.append(f"Configuration not restored: {exc}")

        if self.chat_store_read_only:
            try:
                candidate = SnapshotFile(CHAT_STORE_PATH)
                raw = candidate.read()
                if self._chat_file.loaded and candidate.version != self._chat_file.version:
                    raise SaveConflict("The file changed after it was read; reconcile the in-memory history before reopening it.")
                store = load_chat_store(raw)
                if store.get("read_only"):
                    raise OSError(store.get("warning", "Backup failed"))
                self._chat_file = candidate
                self._needs_reconciliation.discard(str(CHAT_STORE_PATH))
                self._apply_chat_store(store)
                self._set_storage_state("Chat history", None)
                notices.append("History: reading and normal saving restored.")
            except (OSError, SaveConflict) as exc:
                self._set_storage_state("Chat history", "blocked: recovery required")
                notices.append(f"History not restored: {exc}")
        elif "Chat history" in self._storage_states:
            # Un conflitto può essere risolto esternamente soltanto se il file
            # ora contiene esattamente i dati locali: mai adottare una versione diversa.
            try:
                candidate = SnapshotFile(CHAT_STORE_PATH)
                raw = candidate.read()
                if self._chat_file.loaded and candidate.version == self._chat_file.version:
                    saved = self.save_current_conversation(allow_retry=True)
                    if not saved or "Chat history" in self._storage_states:
                        raise SaveConflict("Saving is still blocked or the file changed.")
                    notices.append("History: normal saving restored.")
                    QMessageBox.information(self, "Restore saving", "\n\n".join(notices))
                    return
                disk = json.loads(raw.decode("utf-8")) if raw is not None else None
                conversations = [dict(chat) for chat in self.conversations]
                for chat in conversations:
                    if chat.get("id") == self.current_conversation_id:
                        chat["messages"] = [dict(message) for message in self.chat_messages]
                        chat["history"] = [dict(message) for message in self.conversation_history]
                        break
                current = dict(self._chat_extra, current_id=self.current_conversation_id,
                               conversations=conversations)
                if disk != current:
                    raise SaveConflict("The file and in-memory data differ; reconcile them before retrying.")
                self._chat_file = candidate
                self._needs_reconciliation.discard(str(CHAT_STORE_PATH))
                self._set_storage_state("Chat history", None)
                notices.append("History: normal saving restored.")
            except (OSError, UnicodeError, ValueError, SaveConflict) as exc:
                notices.append(f"History not restored: {exc}")
        QMessageBox.information(self, "Restore saving", "\n\n".join(notices))

    def _persist(self, snapshot: SnapshotFile, payload: dict, label: str, *, allow_retry: bool = False) -> bool:
        try:
            if not allow_retry and str(snapshot.path) in getattr(self, "_needs_reconciliation", set()):
                raise SaveConflict("Reconciliation is required before normal saving.")
            snapshot.write(payload, atomic_write_json)
            getattr(self, "_needs_reconciliation", set()).discard(str(snapshot.path))
            self._recovery_cache.pop(str(snapshot.path), None)
            LlamaCppGui._set_storage_state(self, label, None)
            return True
        except (OSError, UnicodeError, ValueError, SaveConflict) as exc:
            # Un conflitto resta esplicito fino a riconciliazione, anche se il
            # file esterno torna temporaneamente identico alla vecchia versione.
            if isinstance(exc, SaveConflict):
                getattr(self, "_needs_reconciliation", set()).add(str(snapshot.path))
            # In caso di conflitto o errore non tocchiamo il file originale.
            # La copia è separata e resta disponibile anche se l'app viene chiusa.
            try:
                serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
                cached = self._recovery_cache.get(str(snapshot.path))
                if cached and cached[0] == serialized:
                    try:
                        cached_value = json.loads(cached[1].read_text(encoding="utf-8"))
                        if json.dumps(cached_value, ensure_ascii=False, sort_keys=True) == serialized:
                            LlamaCppGui._set_storage_state(self, label, "recovery copy only: reconciliation required")
                            return True
                    except (OSError, UnicodeError, ValueError):
                        pass
                recovery = snapshot.path.with_name(f"{snapshot.path.name}.recovery-{uuid.uuid4().hex}.json")
                atomic_write_json(recovery, payload)
                self._recovery_cache[str(snapshot.path)] = (serialized, recovery)
                getattr(self, "_needs_reconciliation", set()).add(str(snapshot.path))
                LlamaCppGui._set_storage_state(self, label, "recovery copy only: reconciliation required")
                QMessageBox.warning(self, label, f"Normal save failed: {exc}\n\nData preserved at:\n{recovery}\nReconcile the file with the original before reusing it.")
                return True
            except (OSError, UnicodeError, ValueError) as recovery_exc:
                LlamaCppGui._set_storage_state(self, label, "not saved: retry")
                QMessageBox.critical(self, label, f"Saving failed: {exc}\nThe recovery copy also failed: {recovery_exc}\nChoose another recovery file or cancel and retry: data remains in memory.")
                target, _ = QFileDialog.getSaveFileName(self, "Save a recovery copy", "", "JSON (*.json)")
                if not target:
                    return False
                try:
                    write_new_json(Path(target), payload)
                except (OSError, UnicodeError, ValueError) as export_exc:
                    QMessageBox.critical(self, label, f"Recovery copy not saved: {export_exc}\nData remains in memory; retry.")
                    return False
                self._recovery_cache[str(snapshot.path)] = (serialized, Path(target))
                getattr(self, "_needs_reconciliation", set()).add(str(snapshot.path))
                LlamaCppGui._set_storage_state(self, label, "recovery copy only: reconciliation required")
                QMessageBox.warning(self, label, f"Data preserved at:\n{target}\nReconcile the copy with the original file.")
                return True

    def _save_chat_store(self, *, allow_retry: bool = False) -> bool:
        if self.chat_store_read_only:
            return False
        payload = dict(getattr(self, "_chat_extra", {}), current_id=self.current_conversation_id,
                       conversations=self.conversations)
        return self._persist(self._chat_file, payload, "Chat history", allow_retry=allow_retry)

    def _refresh_conversation_list(self) -> None:
        self.chat_list.blockSignals(True)
        self.chat_list.clear()
        sorted_chats = sorted(
            self.conversations,
            key=lambda chat: str(chat.get("updated_at") or ""),
            reverse=True,
        )
        self.conversations = sorted_chats
        current_row = 0
        for row, chat in enumerate(self.conversations):
            title = str(chat.get("title") or "Chat")
            item = QListWidgetItem("New chat" if title == "Nuova chat" else title)
            item.setData(Qt.ItemDataRole.UserRole, chat["id"])
            self.chat_list.addItem(item)
            if chat["id"] == self.current_conversation_id:
                current_row = row
        self.chat_list.setCurrentRow(current_row)
        self.chat_list.blockSignals(False)

    def _current_conversation(self) -> dict | None:
        for chat in self.conversations:
            if chat.get("id") == self.current_conversation_id:
                return chat
        return None

    def _load_current_conversation(self) -> None:
        chat = self._current_conversation()
        if chat is None:
            return
        self.chat_messages = [dict(message) for message in chat.get("messages", [])]
        self.conversation_history = [
            dict(message)
            for message in chat.get("history", [])
            if isinstance(message, dict) and message.get("role") in ("user", "assistant")
        ]
        self.last_generation_stats = GenerationStats.from_dict(chat.get("last_stats"))
        self._stats_dirty = False
        self.pending_user_prompt = ""
        self.pending_history_prompt = ""
        self.pending_user_message_index = None
        self.pending_assistant_message_index = None
        self.render_chat()
        self._update_token_stats_label(self.last_generation_stats)
        self._update_context_warning()
        self._invalidate_token_count()
        title = chat.get("title") or "Chat"
        self.status.showMessage(f"Chat loaded: {'New chat' if title == 'Nuova chat' else title}")

    def save_current_conversation(self, *, allow_retry: bool = False) -> bool:
        chat = self._current_conversation()
        if chat is None:
            return True
        chat["messages"] = [dict(message) for message in self.chat_messages]
        chat["history"] = [dict(message) for message in self.conversation_history]
        if getattr(self, "_stats_dirty", False):
            if self.last_generation_stats:
                previous_stats = chat.get("last_stats")
                chat["last_stats"] = dict(previous_stats if isinstance(previous_stats, dict) else {},
                                          **self.last_generation_stats.to_dict())
            else:
                chat["last_stats"] = None
            self._stats_dirty = False
        chat["updated_at"] = now_iso()
        if self.chat_messages and str(chat.get("title") or "") == "Nuova chat":
            chat["title"] = self._title_from_messages()
            chat["title_source"] = "heuristic"
        saved = self._save_chat_store(allow_retry=True) if allow_retry else self._save_chat_store()
        self._refresh_conversation_list()
        return saved

    def _title_from_messages(self) -> str:
        for message in self.chat_messages:
            if message.get("sender") == "Tu":
                title = " ".join(str(message.get("text") or "").split())
                if title:
                    return title[:48]
        return "Nuova chat"

    def select_conversation(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None or self.is_generating:
            return
        chat_id = current.data(Qt.ItemDataRole.UserRole)
        if not chat_id or chat_id == self.current_conversation_id:
            return
        self.save_current_conversation()
        self.current_conversation_id = str(chat_id)
        self._save_chat_store()
        self._load_current_conversation()

    def new_conversation(self) -> None:
        if self.is_generating:
            return
        self.save_current_conversation()
        chat = new_chat_record()
        self.conversations.insert(0, chat)
        self.current_conversation_id = chat["id"]
        self._refresh_conversation_list()
        self._load_current_conversation()
        self.save_current_conversation()
        self.status.showMessage("New chat ready")

    def delete_current_conversation(self) -> None:
        if self.is_generating:
            return
        chat = self._current_conversation()
        if chat is None:
            return
        title = chat.get("title") or "Chat"
        display_title = "New chat" if title == "Nuova chat" else title
        answer = QMessageBox.question(
            self,
            "Delete chat",
            f"Delete chat \"{display_title}\"?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.conversations = [
            item for item in self.conversations
            if item.get("id") != self.current_conversation_id
        ]
        if not self.conversations:
            self.conversations.append(new_chat_record())
        self.current_conversation_id = self.conversations[0]["id"]
        self._save_chat_store()
        self._refresh_conversation_list()
        self._load_current_conversation()
        self.status.showMessage("Chat eliminata")

    def _append_chat(self, sender: str, text: str) -> int:
        self.chat_messages.append({"sender": sender, "text": text})
        self.render_chat()
        return len(self.chat_messages) - 1

    def _append_to_last_message(self, text: str) -> None:
        if not text:
            return
        if not self.chat_messages:
            self.chat_messages.append({"sender": "llama.cpp", "text": ""})
        self.chat_messages[-1]["text"] += text
        if not self._stream_timer.isActive():
            self._stream_timer.start()

    def _flush_stream_updates(self) -> None:
        timer = getattr(self, "_stream_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
            self.render_chat()

    def _handle_generation_stats(self, stats: GenerationStats) -> None:
        self.last_generation_stats = stats
        self._stats_dirty = True
        self._update_token_stats_label(stats)

    def _handle_generation_phase(self, phase: str) -> None:
        if not self.stop_requested_by_user:
            self.status.showMessage(phase)
            if phase.startswith("Loading model"):
                self.model_state_label.setText("Model: loading…")
            else:
                self._update_model_state()

    def _apply_token_stats(self, stats: GenerationStats) -> None:
        if self.pending_user_message_index is not None:
            self.chat_messages[self.pending_user_message_index]["tokens"] = self._estimate_user_tokens(stats)
            self.chat_messages[self.pending_user_message_index]["tokens_estimated"] = True
        if self.pending_assistant_message_index is not None:
            self.chat_messages[self.pending_assistant_message_index]["tokens"] = stats.response_tokens
            self.chat_messages[self.pending_assistant_message_index]["tokens_estimated"] = False
        self._update_token_stats_label(stats)
        self.render_chat()

    def _estimate_user_tokens(self, stats: GenerationStats) -> int:
        if stats.prompt_tokens <= 0 or not self.pending_user_prompt.strip():
            return self._rough_token_count(self.pending_user_prompt)

        components = [self.system_prompt_edit.toPlainText(), self.pending_user_prompt]
        components.extend(message["content"] for message in self.conversation_history)
        total_estimate = sum(self._rough_token_count(text) for text in components)
        user_estimate = self._rough_token_count(self.pending_user_prompt)
        if total_estimate <= 0:
            return user_estimate
        return max(1, round(stats.prompt_tokens * user_estimate / total_estimate))

    def _rough_token_count(self, text: str) -> int:
        cleaned = text.strip()
        if not cleaned:
            return 0
        return max(1, round(len(cleaned) / 4))

    def _update_token_stats_label(self, stats: GenerationStats | None = None) -> None:
        if stats is None:
            self.token_stats_label.setText("Tokens: no response")
            return

        num_ctx = self.num_ctx_spin.value()
        used = stats.prompt_tokens + stats.response_tokens
        speed = stats.tokens_per_second
        speed_text = f"{speed:.1f} tok/s" if speed > 0 else "speed unavailable"
        load_text = f" | loading {stats.load_duration_ns / 1e9:.1f} s" if stats.load_duration_ns else ""
        self.token_stats_label.setText(
            "Last response: "
            f"input {stats.prompt_tokens} | "
            f"output {stats.response_tokens} | "
            f"reported total {used} | "
            f"currently requested context {num_ctx} | "
            f"generation {speed_text}{load_text}"
        )

    def _update_context_warning(self, *_args) -> None:
        draft = self.prompt_edit.toPlainText()
        if self.pending_user_prompt and self.is_generating:
            draft = (self.pending_history_prompt or self.pending_user_prompt) + "\n" + draft
        estimate = estimated_context_tokens(
            self.system_prompt_edit.toPlainText(), self.conversation_history, draft
        )
        # L'ultimo conteggio del server può rilevare un utilizzo maggiore della
        # semplice stima per caratteri. È comunque approssimativo per il prossimo turno.
        last_stats = getattr(self, "last_generation_stats", None)
        if self.conversation_history and last_stats is not None:
            measured = last_stats.prompt_tokens + last_stats.response_tokens
            estimate = max(estimate, measured + estimated_context_tokens("", [], draft))
        limit = self.num_ctx_spin.value()
        near_limit = estimate >= limit * 0.8
        if near_limit:
            self.context_warning_label.setText(
                f"Context nearly full: about {estimate}/{limit} text tokens. "
                "This is an approximate estimate: the model may use more tokens. "
                "Consider a new chat or a larger context window."
            )
        self.context_warning_label.setVisible(near_limit)

    def render_chat(self) -> None:
        parts = [
            "<html><body style=\"background:#ffffff; margin:0; padding:16px;\">",
        ]
        if not self.chat_messages:
            parts.append(
                '<p style="margin-top:42px; color:#315b4c; font-size:19px; font-weight:600;">'
                'Start a conversation</p>'
                '<p style="color:#81958a; font-size:13px;">'
                'Enter a message below to get started.</p>'
            )
        for index, message in enumerate(self.chat_messages):
            parts.append(self._message_html(message, index))
        parts.append("</body></html>")
        self.chat_view.setHtml("".join(parts))
        self.chat_view.moveCursor(QTextCursor.End)

    def _copy_chat_message(self, url) -> None:
        if url.scheme() != "copy":
            return
        try:
            index = int(url.path())
            if index < 0:
                return
            message = self.chat_messages[index]
        except (ValueError, IndexError):
            return
        text = str(message.get("text") or "")
        if message.get("sender") in {"Ollama", "llama.cpp"}:
            text = "\n\n".join(
                f"Reasoning:\n{part}" if thinking else part
                for thinking, part in assistant_text_sections(text)
            )
        if text:
            QApplication.clipboard().setText(text)
            self.status.showMessage("Message copied to clipboard", 3000)

    def _message_html(self, message: dict, index: int) -> str:
        sender = str(message["sender"])
        text = str(message["text"])
        text_html = (
            assistant_text_to_html(text) if sender in {"Ollama", "llama.cpp"}
            else message_text_to_html(text)
        )
        font_family = html.escape(self.chat_font_combo.currentFont().family(), quote=True)
        font_size = self.chat_font_size_spin.value()
        token_text = ""

        if sender == "Tu":
            align = "right"
            label = "You"
            bubble_bg = "#e2f3e9"
            text_color = "#244e3e"
        elif sender in {"Ollama", "llama.cpp"}:
            align = "left"
            label = "ZamproBot"
            bubble_bg = "#f3f7f4"
            text_color = "#263e35"
        elif sender == "Immagine":
            align = "right"
            label = "Image"
            bubble_bg = "#fffbeb"
            text_color = "#78350f"
        else:
            align = "left"
            label = html.escape({"Documento": "Document", "Bozza interrotta": "Interrupted draft"}.get(sender, sender))
            bubble_bg = "#f8fafc"
            text_color = "#334155"

        tokens = message.get("tokens")
        if isinstance(tokens, int) and tokens > 0:
            prefix = "~" if message.get("tokens_estimated") else ""
            token_text = f" <span style=\"font-weight:500; opacity:0.75;\">{prefix}{tokens} tok</span>"

        # QTextEdit supporta padding e sfondi delle celle di tabella anche quando
        # parte del CSS moderno per i div non è disponibile.
        spacer = '<td width="18%"></td>'
        content = (
            f'<td bgcolor="{bubble_bg}" style="color:{text_color}; '
            f'font-family:{font_family}; font-size:{font_size}pt;">'
            f'<span style="font-family:sans-serif; font-size:11px; font-weight:700;">'
            f'{label}{token_text}</span> &nbsp; '
            f'<a href="copy:{index}" style="color:#187b68; text-decoration:none;">Copy</a>'
            f'<br><br>{text_html or "&nbsp;"}</td>'
        )
        cells = spacer + content if align == "right" else content + spacer
        return (
            '<table width="100%" cellspacing="0" cellpadding="10" '
            'style="margin-top:5px; margin-bottom:10px;"><tr>'
            f'{cells}</tr></table>'
        )

    def _commit_conversation_turn(self) -> None:
        assistant_text = self._last_assistant_text().strip()
        if not self.pending_user_prompt.strip() or not assistant_text:
            return
        self.conversation_history.append(
            {"role": "user", "content": (self.pending_history_prompt or self.pending_user_prompt).strip()}
        )
        self.conversation_history.append(
            {"role": "assistant", "content": assistant_text}
        )
        max_messages = 16
        if len(self.conversation_history) > max_messages:
            self.conversation_history = self.conversation_history[-max_messages:]

    def _last_assistant_text(self) -> str:
        for message in reversed(self.chat_messages):
            if message["sender"] in {"Ollama", "llama.cpp"}:
                return message["text"]
        return ""

    def current_chat_font(self) -> QFont:
        font = self.chat_font_combo.currentFont()
        font.setPointSize(self.chat_font_size_spin.value())
        return font

    def apply_chat_font(self, *_args) -> None:
        font = self.current_chat_font()
        self.chat_view.setFont(font)
        self.prompt_edit.setFont(font)
        if self.chat_messages:
            self.render_chat()

    def clear_chat(self) -> None:
        self.chat_messages.clear()
        self.conversation_history.clear()
        self.pending_user_prompt = ""
        self.pending_user_message_index = None
        self.pending_assistant_message_index = None
        self.last_generation_stats = None
        self._stats_dirty = True
        self.chat_view.clear()
        self._update_token_stats_label()
        self._update_context_warning()
        self._invalidate_token_count()
        self.save_current_conversation()
        self.status.showMessage("Chat and context cleared")

    def toggle_dictation(self) -> None:
        if self._close_pending or getattr(self, "code_thread", None) is not None:
            return
        if self.dictation_process is not None:
            if not self._dictation_stop_pending:
                self._dictation_stop_pending = True
                if self.dictation_process.state() == QProcess.ProcessState.Running:
                    self.dictation_process.write(b"stop\n")
                self.dictate_button.setText("Transcribing…")
                self.status.showMessage("Stopping recording and transcribing locally…")
                self._update_buttons()
            return
        if self.is_generating or self.is_counting_tokens or self.is_loading_models or self.is_loading_context or self.is_generating_title or self.is_unloading:
            return
        if self.tts_process is not None:
            self.stop_voice()
            self.status.showMessage("Stopping speech; press Dictate again when it finishes.")
            return
        try:
            temporary = tempfile.TemporaryDirectory(prefix="llama-dictation-")
        except OSError as exc:
            QMessageBox.warning(self, "Dictation", f"Unable to create temporary file: {exc}")
            return
        process = QProcess(self)
        process.audio_temp = temporary
        process.cancelled = False
        process.pending_bytes = b""
        process.done = False
        self.dictation_process = process
        self._dictation_stop_pending = False
        process.setProgram(sys.executable)
        process.setArguments([str(APP_DIR / "dictation_process.py"), self.whisper_model_edit.text().strip() or "small",
                              str(Path(temporary.name) / "registrazione.wav")])
        process.started.connect(lambda: self._dictation_started(process))
        process.readyReadStandardOutput.connect(lambda: self._dictation_output(process))
        process.finished.connect(lambda code, _status: self._finish_dictation(process, code))
        process.errorOccurred.connect(lambda _error: self._dictation_process_error(process))
        self.dictate_button.setText("Stop dictation")
        self.status.showMessage("Starting microphone…")
        self._update_buttons()
        process.start()

    def _dictation_started(self, process: QProcess) -> None:
        if process is self.dictation_process and self._dictation_stop_pending:
            process.write(b"stop\n")

    def _dictation_output(self, process: QProcess) -> None:
        process.pending_bytes += bytes(process.readAllStandardOutput())
        while b"\n" in process.pending_bytes:
            line, process.pending_bytes = process.pending_bytes.split(b"\n", 1)
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeError, ValueError):
                continue
            if process.cancelled or process is not self.dictation_process or self._close_pending:
                continue
            if event.get("event") == "recording" and not self._dictation_stop_pending:
                self.status.showMessage("Recording: press Stop dictation to transcribe.")
            elif event.get("event") == "transcribing":
                self._dictation_stop_pending = True
                self.dictate_button.setText("Transcribing…")
                self._update_buttons()
                self.status.showMessage("Local Whisper transcription in progress…")
            elif event.get("event") == "result" and isinstance(event.get("text"), str):
                text = event["text"].strip()
                if text:
                    self.prompt_edit.moveCursor(QTextCursor.End)
                    self.prompt_edit.insertPlainText((" " if self.prompt_edit.toPlainText() else "") + text)
                    self.status.showMessage("Dictation inserted into message")
                else:
                    self.status.showMessage("No speech detected")

    def cancel_dictation(self) -> None:
        process = self.dictation_process
        if process is not None and not process.cancelled:
            process.cancelled = True
            process.kill()
            self.status.showMessage("Stopping dictation…")

    def _dictation_process_error(self, process: QProcess) -> None:
        if process.error() == QProcess.ProcessError.FailedToStart:
            self._finish_dictation(process, -1)

    def _finish_dictation(self, process: QProcess, code: int) -> None:
        if process.done:
            return
        process.done = True
        self._dictation_output(process)
        error = bytes(process.readAllStandardError()).decode("utf-8", errors="replace").strip()
        cleanup_error = self._cleanup_voice_temp(process.audio_temp)
        if process is self.dictation_process:
            self.dictation_process = None
            self._dictation_stop_pending = False
            self.dictate_button.setText("Dictate")
            self._update_buttons()
            if code and not process.cancelled and not self._close_pending:
                QMessageBox.warning(self, "Dictation", error or process.errorString() or "Transcription unavailable")
                self.status.showMessage("Dictation failed")
            elif process.cancelled and not self._close_pending:
                self.status.showMessage("Dictation cancelled")
        process.deleteLater()
        if cleanup_error:
            QMessageBox.warning(self, "Temporary files", cleanup_error)

    @staticmethod
    def _cleanup_voice_temp(temporary) -> str:
        if temporary is None:
            return ""
        try:
            temporary.cleanup()
        except OSError as exc:
            return f"Unable to remove temporary files at {temporary.name}: {exc}"
        return ""

    def read_response_aloud(self) -> None:
        text = self._last_assistant_text()
        text = " ".join(part for thinking, part in assistant_text_sections(text) if not thinking)
        if not text.strip():
            QMessageBox.information(self, "Read response", "No response to read.")
            return
        self._start_voice(text)

    def read_chat_aloud(self) -> None:
        text = self._chat_text_for_speech()
        if not text.strip():
            QMessageBox.information(self, "Read chat", "The chat is empty.")
            return
        self._start_voice(text)

    def _start_voice(self, text: str) -> None:
        if self._close_pending or self.dictation_process is not None:
            return
        if self.tts_process is not None:
            self.stop_voice()
            self.status.showMessage("Stopping speech; retry when it finishes.")
            return
        config = self.current_config()
        process = QProcess(self)
        process.cancelled = False
        process.done = False
        process.audio_temp = None
        if config.tts_engine == "kokoro":
            try:
                process.audio_temp = tempfile.TemporaryDirectory(prefix="llama-kokoro-")
            except OSError as exc:
                QMessageBox.warning(self, "Kokoro", f"Unable to create temporary file: {exc}")
                process.deleteLater()
                return
            executable = resolve_kokoro_python(config.kokoro_python)
            process.setProgram(str(executable))
            process.setArguments([str(APP_DIR / "kokoro_tts.py")])
            payload = json.dumps({"text": text, "voice": config.kokoro_voice, "speed": config.kokoro_speed,
                                  "audio_path": str(Path(process.audio_temp.name) / "risposta.wav")}, ensure_ascii=False).encode('utf-8')
        else:
            command = self._tts_command(text)
            if command is None:
                QMessageBox.warning(self, "Speech", "No cancellable synthesizer found: install espeak-ng or espeak, or configure Kokoro. Speech Dispatcher is not used because its command-line stop affects other applications.")
                process.deleteLater()
                return
            process.setProgram(command[0])
            process.setArguments(command[1:])
            payload = text.encode('utf-8') if command[0] in {"espeak-ng", "espeak"} else b""
        self.tts_process = process
        def send():
            if not process.cancelled:
                if payload:
                    process.write(payload)
                process.closeWriteChannel()
        process.started.connect(send)
        process.finished.connect(lambda code, _status: self._finish_voice(process, code))
        process.errorOccurred.connect(lambda _error: self._voice_process_error(process))
        self.stop_voice_button.setEnabled(True)
        self.status.showMessage("Synthesizing and playing speech…")
        process.start()

    def _voice_process_error(self, process: QProcess) -> None:
        if process.error() == QProcess.ProcessError.FailedToStart:
            self._finish_voice(process, -1)

    def _finish_voice(self, process: QProcess, code: int) -> None:
        if process.done:
            return
        process.done = True
        error = bytes(process.readAllStandardError()).decode('utf-8', errors='replace').strip()
        cleanup_error = self._cleanup_voice_temp(process.audio_temp)
        if process is self.tts_process:
            self.tts_process = None
            self.stop_voice_button.setDisabled(True)
            if code and not process.cancelled and not self._close_pending:
                QMessageBox.warning(self, "Speech", error or process.errorString() or "Speech playback failed")
                self.status.showMessage("Speech playback failed")
            elif not self._close_pending:
                self.status.showMessage("Speech playback stopped" if process.cancelled else "Speech playback finished")
        process.deleteLater()
        if cleanup_error:
            QMessageBox.warning(self, "Temporary files", cleanup_error)

    def stop_voice(self) -> None:
        process = self.tts_process
        if process is not None and not process.cancelled:
            process.cancelled = True
            process.kill()
            self.status.showMessage("Stopping speech…")

    def _chat_text_for_speech(self) -> str:
        lines: list[str] = []
        for message in self.chat_messages:
            sender = message["sender"]
            if sender == "Immagine":
                lines.append(f"Image: attached image {message['text']}")
            elif sender in {"Ollama", "llama.cpp"}:
                parts = [f"Reasoning: {part}" if thinking else part
                         for thinking, part in assistant_text_sections(message["text"])]
                if parts:
                    lines.append(f"ZamproBot: {' '.join(parts)}")
            else:
                label = {"Tu": "You", "Documento": "Document", "Bozza interrotta": "Interrupted draft"}.get(sender, sender)
                lines.append(f"{label}: {message['text']}")
        return "\n\n".join(lines)

    def _tts_command(self, text: str) -> list[str] | None:
        if shutil.which("espeak-ng"):
            return ["espeak-ng", "-v", "it", "--stdin"]
        if shutil.which("espeak"):
            return ["espeak", "-v", "it", "--stdin"]
        return None

    def _mark_kokoro_speed_changed(self, _value: float) -> None:
        self._kokoro_speed_changed = True
        self.kokoro_speed_spin.setToolTip("")

    def choose_attachment(self) -> None:
        selected, _ = QFileDialog.getOpenFileNames(
            self, "Select attachments", str(Path.home()),
            "Images, documents, audio and video (*.png *.jpg *.jpeg *.webp *.bmp *.pdf *.txt *.md *.markdown *.csv *.json *.xml *.yaml *.yml *.py *.js *.ts *.tsx *.jsx *.html *.css *.c *.h *.cpp *.hpp *.java *.rs *.go *.sh *.sql *.log *.wav *.mp3 *.m4a *.flac *.ogg *.opus *.mp4 *.mkv *.webm *.mov *.avi);;All files (*)",
        )
        if selected:
            new_paths = list(dict.fromkeys(self.attachment_paths + selected))
            if len(new_paths) > 8:
                QMessageBox.information(self, "Too many attachments", "You can select up to 8 attachments.")
                return
            self.attachment_paths = new_paths
            self._attachment_cache = None
            self._refresh_attachments()
            self._invalidate_token_count()
            self.status.showMessage(f"Selected attachments: {len(self.attachment_paths)}")
            self._update_buttons()

    def clear_attachment(self) -> None:
        index = self.attachment_combo.currentIndex()
        if 0 <= index < len(self.attachment_paths):
            self.attachment_paths.pop(index)
        self._attachment_cache = None
        self._refresh_attachments()
        self._invalidate_token_count()
        self._update_buttons()

    def _refresh_attachments(self) -> None:
        self.attachment_combo.clear()
        for path in self.attachment_paths:
            self.attachment_combo.addItem(Path(path).name, path)
        if self.attachment_paths:
            self.attachment_combo.setCurrentIndex(0)
        self.attachment_label.setText(f"Attachments ({len(self.attachment_paths)})" if self.attachment_paths else "Attachments")
        self.attachment_combo.setToolTip("\n".join(self.attachment_paths) or "No attachments")

    def _clear_all_attachments(self) -> None:
        self.attachment_paths.clear()
        self._attachment_cache = None
        self._refresh_attachments()
        self._invalidate_token_count()

    def _validate_attachments(self) -> bool:
        try:
            attachment_fingerprint(self.attachment_paths)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Attachment unavailable", str(exc))
            return False
        visual = any(Path(path).suffix.lower() in IMAGE_MIME_TYPES or
                     Path(path).suffix.lower() in VIDEO_EXTENSIONS for path in self.attachment_paths)
        if visual and not Path(self.mmproj_edit.text().strip()).expanduser().is_file():
            QMessageBox.information(self, "Projector missing", "Select a compatible mmproj file in Settings for images and video.")
            return False
        return True

    def choose_mmproj(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(self, "Select mmproj projector", self.models_dir, "GGUF (*.gguf);;All files (*)")
        if selected:
            self.mmproj_edit.setText(selected)

    def choose_models_dir(self) -> None:
        if self.is_counting_tokens or self.is_generating or self.is_loading_models or self.is_loading_context or self.is_generating_title or self.is_unloading or self._close_pending:
            return
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select GGUF model folder",
            self.models_dir.strip() or DEFAULT_MODELS_DIR,
        )
        if selected:
            self.models_dir = selected
            self.refresh_models()

    def choose_system_prompt_file(self) -> None:
        current_path = resolve_system_prompt_path(self.system_prompt_file_edit.text().strip())
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select system prompt file",
            str(current_path.parent),
            "JSON (*.json);;All files (*)",
        )
        if not selected:
            return
        self.system_prompt_file_edit.setText(selected)
        self.load_system_prompts()

    def load_system_prompts(self) -> None:
        path_text = self.system_prompt_file_edit.text().strip() or "system_prompt.json"
        path = resolve_system_prompt_path(path_text)
        snapshot = SnapshotFile(path)
        self._system_prompt_file = snapshot
        self._system_prompt_backup = None
        try:
            try:
                raw = snapshot.read()
            except OSError:
                # A readable file can still be used when its lock is unavailable.
                # Saving remains blocked until a reload obtains a valid snapshot.
                snapshot.loaded = False
                raw = path.read_bytes()
            prompts = {} if raw is None else parse_system_prompts(path, raw=raw)
            if raw is not None and json.loads(raw.decode("utf-8")) != system_prompt_payload(prompts):
                # Preserve legacy formats and any entries lost during normalization.
                self._system_prompt_backup = raw
        except FileNotFoundError:
            # A missing parent directory prevents creating the lock file.
            self._system_prompt_file = None
            self.system_prompts = {}
            self.status.showMessage(f"System prompt file not found: {path}")
            return
        except (OSError, UnicodeError, ValueError, RecursionError) as exc:
            snapshot.loaded = False
            self.system_prompts = {}
            self.status.showMessage(f"System prompt error: {exc}")
            QMessageBox.warning(self, "System prompt", f"Unable to read file:\n{path}\n\n{exc}")
            return

        self.system_prompts = prompts
        if not snapshot.loaded:
            QMessageBox.warning(
                self, "System prompt",
                "The prompt file was loaded for reading only. Reload it when its lock is available before saving."
            )
        if raw is None:
            self.status.showMessage(f"System prompt file not found: {path}")
            return
        current_name = self.system_prompt_combo.currentText().strip() or self.config_data.system_prompt_name
        self.system_prompt_combo.blockSignals(True)
        self.system_prompt_combo.clear()
        self.system_prompt_combo.addItems(prompts.keys())
        self.system_prompt_combo.blockSignals(False)

        if current_name in prompts:
            self.system_prompt_combo.setCurrentText(current_name)
        elif prompts:
            self.system_prompt_combo.setCurrentIndex(0)
        else:
            self.status.showMessage(f"No prompts found in: {path}")
            return

        self.apply_selected_system_prompt(self.system_prompt_combo.currentText())
        self.status.showMessage(f"System prompts loaded: {len(prompts)}")

    def apply_selected_system_prompt(self, name: str) -> None:
        prompt = self.system_prompts.get(name)
        if prompt is None:
            return
        self.system_prompt_edit.setPlainText(prompt)

    def new_system_prompt(self) -> None:
        base_name = "New prompt"
        name = base_name
        index = 2
        while name in self.system_prompts:
            name = f"{base_name} {index}"
            index += 1
        self.system_prompt_combo.setCurrentText(name)
        self.system_prompt_edit.clear()
        self.system_prompt_edit.setFocus()
        self.status.showMessage("New system prompt ready")

    def save_system_prompt(self) -> None:
        name = self.system_prompt_combo.currentText().strip()
        prompt = self.system_prompt_edit.toPlainText().strip()
        if not name:
            QMessageBox.information(self, "Name missing", "Enter a name for the system prompt.")
            return
        if not prompt:
            QMessageBox.information(self, "Prompt missing", "Enter the system prompt text.")
            return

        path_text = self.system_prompt_file_edit.text().strip() or "system_prompt.json"
        path = resolve_system_prompt_path(path_text)
        snapshot = self._system_prompt_file
        backup_raw = self._system_prompt_backup
        prompts = dict(self.system_prompts)
        prompts[name] = prompt
        backup_path = None

        try:
            if snapshot is None or snapshot.path != path:
                # A new destination can be created, but an existing one must
                # first be loaded so its prompts and original version are known.
                path.parent.mkdir(parents=True, exist_ok=True)
                snapshot = SnapshotFile(path)
                if snapshot.read() is not None:
                    raise SaveConflict("The selected file already exists and has not been loaded.")
                backup_raw = None

            def write_prompts(target, values):
                nonlocal backup_path
                if backup_raw is not None:
                    backup_path = preserve_bytes(target, backup_raw)
                save_system_prompts(target, values)

            snapshot.write(prompts, write_prompts)
        except SaveConflict as exc:
            self.status.showMessage("System prompt save blocked: reload required")
            QMessageBox.warning(
                self, "System prompt", f"Saving blocked:\n{path}\n\n{exc}\n"
                "The original file was left untouched. Copy your edited prompt if needed, "
                "then reload the file and reconcile its contents, or choose a new file."
            )
            return
        except (OSError, UnicodeError, ValueError) as exc:
            QMessageBox.critical(self, "System prompt", f"Unable to save file:\n{path}\n\n{exc}")
            return

        self._system_prompt_file = snapshot
        self._system_prompt_backup = None
        self.system_prompts = prompts
        if backup_path is not None:
            QMessageBox.warning(self, "System prompt", f"Original prompt file preserved at:\n{backup_path}")
        self.system_prompt_combo.blockSignals(True)
        self.system_prompt_combo.clear()
        self.system_prompt_combo.addItems(self.system_prompts.keys())
        self.system_prompt_combo.setCurrentText(name)
        self.system_prompt_combo.blockSignals(False)
        self.save_current_config(show_status=False)
        self.status.showMessage(f"System prompt saved: {name}")

    def current_config(self) -> AppConfig:
        return AppConfig(
            models_dir=self.models_dir.strip() or DEFAULT_MODELS_DIR,
            model=self.model_combo.currentText().strip(),
            mmproj_path=self.mmproj_edit.text().strip(),
            system_prompt_file=self.system_prompt_file_edit.text().strip() or "system_prompt.json",
            system_prompt_name=self.system_prompt_combo.currentText().strip(),
            system_prompt=self.system_prompt_edit.toPlainText().strip(),
            temperature=float(self.temperature_spin.value()),
            top_p=float(self.top_p_spin.value()),
            num_predict=int(self.num_predict_spin.value()),
            num_ctx=int(self.num_ctx_spin.value()),
            n_threads=int(self.n_threads_spin.value()),
            n_gpu_layers=int(self.n_gpu_layers_spin.value()),
            gpu_mode=str(self.gpu_mode_combo.currentData()),
            flash_attention=bool(self.flash_attention_check.isChecked()),
            kv_cache_type=self.kv_cache_combo.currentText(),
            thinking=bool(self.thinking_check.isChecked()),
            stream=bool(self.stream_check.isChecked()),
            unload_after_generate=bool(self.unload_after_generate_check.isChecked()),
            chat_font_family=self.chat_font_combo.currentFont().family(),
            chat_font_size=int(self.chat_font_size_spin.value()),
            whisper_model_path=self.whisper_model_edit.text().strip() or "small",
            tts_engine=self.tts_engine_combo.currentData(),
            kokoro_python=self.kokoro_python_edit.text().strip() or AppConfig.kokoro_python,
            kokoro_voice=self.kokoro_voice_combo.currentText(),
            kokoro_speed=(float(self.kokoro_speed_spin.value()) if self._kokoro_speed_changed
                          else self._kokoro_speed_original),
        )

    def save_current_config(self, show_status: bool = True, *, allow_retry: bool = False) -> bool:
        payload = dict(self._config_extra, **config_payload(self.current_config()))
        saved = self._persist(self._config_file, payload, "Settings", allow_retry=allow_retry)
        if saved and show_status:
            self.status.showMessage("Check save status in the bottom bar")
        return saved

    def _invalidate_token_count(self, *_args) -> None:
        self.token_preview_label.setText("Tokens before sending: not counted")
        if hasattr(self, "_declared_context"):
            self._update_context_display()

    def _token_count_key(self) -> tuple:
        return (json.dumps(vars(self.current_config()), sort_keys=True),
                self.prompt_edit.toPlainText().strip(),
                json.dumps(self.conversation_history, sort_keys=True, ensure_ascii=False),
                attachment_fingerprint(self.attachment_paths))

    def start_token_count(self) -> None:
        if getattr(self, "code_thread", None) is not None:
            return
        if self.is_counting_tokens or self.is_generating or self.is_loading_models or self.is_loading_context or self.is_generating_title or self.is_unloading or self._close_pending:
            return
        prompt = self.prompt_edit.toPlainText().strip()
        config = self.current_config()
        if not prompt or not config.model:
            QMessageBox.information(self, "Token count", "Select a model and enter a message.")
            return
        if not self._validate_attachments():
            return
        try:
            key = self._token_count_key()
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Attachment unavailable", str(exc))
            return
        worker = TokenCountWorker(config, prompt, self.conversation_history.copy(), self.attachment_paths.copy(), key)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.phase.connect(self._handle_generation_phase)
        worker.finished.connect(self._handle_token_count_done)
        worker.failed.connect(self._handle_token_count_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._finish_token_count(thread, worker))
        thread.finished.connect(thread.deleteLater)
        self.count_thread, self.count_worker = thread, worker
        self.is_counting_tokens = True
        self.token_preview_label.setText("Preparing and counting tokens…")
        self._update_buttons()
        thread.start()

    def _handle_token_count_done(self, result: dict) -> None:
        if result.get("cancelled"):
            self._invalidate_token_count()
            self.status.showMessage("Token counting cancelled")
            return
        try:
            current = self._token_count_key()
        except (OSError, ValueError):
            current = None
        if current != result["key"]:
            self.token_preview_label.setText("Content changed: count tokens again.")
            return
        self._attachment_cache = (result["fingerprint"], result["prepared"])
        count = result["count"]
        limit = result.get("server_context")
        visual = result["visual"]
        if visual:
            text = (f"Text-only estimate: {count} token · excluding visual tokens and markers "
                    f"for {visual} images/frames")
        else:
            text = f"Text prompt tokens (server template): {count}"
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            text += " · actual server context unavailable: remaining space not calculated"
        else:
            remaining = max(0, limit - count)
            if visual:
                text += f" · partial maximum space: {remaining} / {limit}"
            else:
                text += f" / {limit} · remaining space: {remaining}"
            if count >= limit:
                text += " · limit reached: reduce content or increase context"
            elif remaining < self.num_predict_spin.value():
                text += " · the requested response may not fit completely"
        self._update_context_display()
        self.token_preview_label.setText(text)
        self.status.showMessage("Token count complete")

    def _handle_token_count_error(self, message: str) -> None:
        self._invalidate_token_count()
        self.status.showMessage("Token counting failed")
        QMessageBox.warning(self, "Token count", message)

    def _finish_token_count(self, thread: QThread, worker: TokenCountWorker) -> None:
        if self.count_thread is not thread or self.count_worker is not worker:
            return
        self.count_thread = None
        self.count_worker = None
        self.is_counting_tokens = False
        self._update_buttons()

    def _finish_model_refresh(self, thread: QThread, worker: ModelWorker) -> None:
        if self.model_thread is not thread or self.model_worker is not worker:
            return
        self.is_loading_models = False
        self.model_thread = None
        self.model_worker = None
        self._update_buttons()
        if self.model_combo.currentText().strip():
            self.refresh_context_window()

    def _finish_context_refresh(
        self, thread: QThread, worker: ModelContextWorker
    ) -> None:
        if self.context_thread is not thread or self.context_worker is not worker:
            return
        stale = worker.config.model != self.model_combo.currentText().strip()
        self.is_loading_context = False
        self.context_thread = None
        self.context_worker = None
        self._update_buttons()
        if stale and not self._close_pending:
            self._context_refresh_needed = True
            self._context_timer.start()

    def _finish_title_generation(self, thread: QThread, worker: TitleWorker) -> None:
        if self.title_thread is not thread or self.title_worker is not worker:
            return
        self.is_generating_title = False
        self.title_thread = None
        self.title_worker = None
        unload_config = self.pending_title_unload_config
        self.pending_title_unload_config = None
        if unload_config is not None:
            self._unload_current_model(unload_config, show_status=True)
        self._update_buttons()

    def _finish_generation_thread(
        self, thread: QThread, worker: GenerateWorker
    ) -> None:
        if self.generate_thread is not thread or self.generate_worker is not worker:
            return
        self.is_generating = False
        self.generate_thread = None
        self.generate_worker = None
        self._update_buttons()

    def _update_buttons(self) -> None:
        code_mode = hasattr(self, "mode_combo") and self.mode_combo.currentData() == "code"
        model_busy = (
            self.is_generating
            or getattr(self, "code_thread", None) is not None
            or self.is_counting_tokens
            or self.is_loading_models
            or self.is_loading_context
            or self.is_generating_title
            or getattr(self, "is_unloading", False)
            or self.dictation_process is not None
            or getattr(self, "_close_pending", False)
        )
        self.generate_button.setDisabled(model_busy or self.chat_store_read_only)
        self.send_action.setEnabled(not model_busy and not self.chat_store_read_only)
        self.tabs.setTabEnabled(1, not self._close_pending)
        self.prompt_edit.setReadOnly(self._close_pending)
        self.refresh_button.setDisabled(model_busy)
        self.num_ctx_button.setDisabled(model_busy)
        self.chat_list.setDisabled(model_busy)
        self.new_chat_button.setDisabled(model_busy or self.chat_store_read_only)
        self.delete_chat_button.setDisabled(model_busy or self.chat_store_read_only)
        self.clear_button.setDisabled(model_busy or self.chat_store_read_only)
        self.stop_button.setDisabled(not (self.is_generating or self.is_counting_tokens or self.is_generating_title
                                          or getattr(self, "code_thread", None) is not None))
        self.save_button.setDisabled(model_busy)
        self.storage_retry_button.setDisabled(model_busy)
        self.attachment_button.setDisabled(model_busy or code_mode)
        self.attachment_combo.setDisabled(model_busy)
        self.remove_attachment_button.setDisabled(model_busy or not self.attachment_paths)
        self.count_tokens_button.setDisabled(model_busy or self.chat_store_read_only or code_mode)
        self.unload_after_generate_check.setDisabled(model_busy)
        self.read_chat_button.setDisabled(model_busy)
        self.read_response_button.setDisabled(model_busy)
        dictating = self.dictation_process is not None
        self.dictate_button.setDisabled(self._close_pending or (model_busy and not dictating) or self._dictation_stop_pending)
        self.cancel_dictation_button.setEnabled(dictating and not self._close_pending)
        if hasattr(self, "workspace_button"):
            self.workspace_button.setDisabled(model_busy)
            self.code_review_button.setDisabled(model_busy or not self.code_proposals)
            self.mode_combo.setDisabled(model_busy)
        self._update_model_state()

    def closeEvent(self, event) -> None:
        self.stop_voice()
        self.cancel_dictation()
        if not self._prepare_threads_for_close():
            event.ignore()
            return

        if getattr(self, "code_proposals", None):
            answer = QMessageBox.question(
                self, "Discard proposed diff?",
                "Closing will discard the in-memory diff. Export it first if you need to keep it. Close anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                self._close_pending = False
                self._close_timer.stop()
                self._update_buttons()
                event.ignore()
                return
            self.code_proposals = {}

        self._flush_stream_updates()
        config = self.current_config()
        config_saved = self.save_current_config(show_status=False)
        chats_saved = True if self.chat_store_read_only else self.save_current_conversation()
        if not config_saved or not chats_saved:
            self._close_pending = False
            self._close_timer.stop()
            self._update_buttons()
            event.ignore()
            return

        self._close_pending = True
        self._context_timer.stop()
        self._resource_timer.stop()
        self._gpu_timeout.stop()
        if self._gpu_process.state() != QProcess.ProcessState.NotRunning:
            self._gpu_process.kill()
            self.status.showMessage("Waiting for the GPU monitor to stop…")
            self._close_timer.start()
            event.ignore()
            return

        if not self._close_unload_started:
            self._close_unload_started = True
            self._unload_current_model(config, show_status=False)
            self._close_timer.start()
            event.ignore()
            return
        if self.is_unloading:
            self.status.showMessage("Unloading model…")
            self._close_timer.start()
            event.ignore()
            return
        self._close_timer.stop()
        super().closeEvent(event)

    def _prepare_threads_for_close(self) -> bool:
        threads = (self.count_thread, self.generate_thread, self.model_thread,
                   self.context_thread, self.title_thread, self.unload_thread, self.code_thread)
        running = (any(thread is not None and thread.isRunning() for thread in threads)
                   or self.dictation_process is not None or self.tts_process is not None)
        if not running:
            return True
        if not self._close_pending:
            if self.is_generating:
                answer = QMessageBox.question(
                    self, "Generation in progress",
                    "Generation is in progress. Stop it and close?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return False
            self._close_pending = True
            if self.count_worker is not None and self.is_counting_tokens:
                self.count_worker.request_stop()
            if self.generate_worker is not None and self.is_generating:
                self._request_generation_stop()
            if self.title_worker is not None and self.is_generating_title:
                self.title_worker.request_stop()
            if self.code_worker is not None:
                self.code_worker.request_stop()
            self._update_buttons()
        self.status.showMessage("Closing: waiting for operations to stop…")
        self._close_timer.start()
        return False

    def _continue_close(self) -> None:
        if not self._close_pending:
            self._close_timer.stop()
            return
        threads = (self.count_thread, self.generate_thread, self.model_thread,
                   self.context_thread, self.title_thread, self.unload_thread, self.code_thread)
        if (any(thread is not None and thread.isRunning() for thread in threads)
                or self.dictation_process is not None or self.tts_process is not None):
            return
        self.close()

    def _unload_current_model(self, config: AppConfig, show_status: bool) -> None:
        if self.is_unloading:
            return
        self.is_unloading = True
        worker = UnloadWorker()
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(lambda error: self._handle_unload_result(error, show_status))
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._finish_unload(thread, worker))
        thread.finished.connect(thread.deleteLater)
        self.unload_worker, self.unload_thread = worker, thread
        self.status.showMessage("Unloading model…")
        self._update_buttons()
        thread.start()

    def _handle_unload_result(self, error: str, show_status: bool) -> None:
        if error:
            was_closing = self._close_pending
            self._close_pending = False
            self._close_unload_started = False
            self._close_timer.stop()
            if was_closing:
                self._resource_timer.start()
            QMessageBox.warning(self, "Unload model", f"Unload failed: {error}")
        elif show_status:
            self.status.showMessage("Completed, model unloaded from RAM")

    def _finish_unload(self, thread: QThread, worker: UnloadWorker) -> None:
        if self.unload_thread is not thread or self.unload_worker is not worker:
            return
        self.unload_thread = None
        self.unload_worker = None
        self.is_unloading = False
        self._update_buttons()


def prepare_data_location() -> bool:
    """Prepare the fixed data directory before loading user data."""
    try:
        if DATA_DIR.is_symlink():
            raise OSError("The data directory must not be a symbolic link.")
        DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not DATA_DIR.is_dir():
            raise OSError("The data path is not a directory.")
        # Do not silently open data from an interrupted older migration.
        journal = DATA_DIR / ".migration-in-progress.json"
        if journal.exists() or journal.is_symlink():
            raise OSError("An incomplete previous migration needs manual recovery before opening this folder.")
        with os.scandir(DATA_DIR):
            pass
        with tempfile.TemporaryFile(dir=DATA_DIR):
            pass
        return True
    except OSError as exc:
        QMessageBox.critical(None, "Data folder unavailable",
                             f"Cannot access or write the data folder {DATA_DIR}: {exc}\n\n"
                             "Fix its permissions or storage and restart ZamproBot.")
        return False


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("ZamproBot")
    if not prepare_data_location():
        return
    window = LlamaCppGui()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
