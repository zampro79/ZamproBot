# ZamproBot

> **Development preview — version 0.1.0.** ZamproBot is intended for testing
> and experimentation. It can contain bugs, unexpected behavior and incomplete
> features; it is not yet a stable or complete release.

ZamproBot is distributed under the [MIT License](LICENSE).
Third-party packages, llama.cpp, speech tools and models have their own
licenses and terms. Check the applicable licenses and redistribution terms
before distributing those components or model files; the project's MIT license
does not grant rights to them.
See [third-party licensing](THIRD_PARTY.md) for the component inventory and
items to check before packaging a release.

The current application version is defined in [version.py](version.py) and
shown in the window title. See the [changelog](CHANGELOG.md) for release history.

ZamproBot is a local PySide6 desktop interface for GGUF models running through
llama.cpp's `llama-server`. The GUI starts the server on a private Unix socket
without opening a network port. Text chat does not require audio devices, PDF
support or speech models.

## Requirements

- Linux, a graphical Qt session, Unix sockets and `flock`. Other operating
  systems have not been verified. Allow sufficient RAM and disk space for the
  model and the selected context window. A GPU is optional.
- Python with `venv` and `pip`. No minimum version has been certified; the
  development environment used Python 3.14.11. Dependency availability varies
  by platform and Python version.
- A `llama-server` build in `PATH`, compatible with the model and the options
  and APIs used by the app. It is not installed by `requirements.txt`.
- A compatible local GGUF model. Start with a small model already on your system.

### Install llama-server

Use the official llama.cpp [installation instructions](https://github.com/ggml-org/llama.cpp#quick-start)
 or [build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
to obtain a build containing `llama-server`. A CPU build is sufficient for CPU
chat; GPU use requires a compatible backend and libraries. Installation may
require downloads and build tools.

Add the executable's directory to `PATH` and check:

```bash
command -v llama-server
llama-server --version
llama-server --help
```

The GUI uses `--host` with a Unix socket, `--fit`, `--ctx-size`, `--flash-attn`,
`--cache-type-k`, `--cache-type-v`, `--reasoning`, and the chat and token-counting
APIs. No minimum llama.cpp version has been established. Options appearing in
`--help` do not by themselves guarantee model or API compatibility.

## Installation and first launch

Replace the project path below with your own. The dedicated virtual environment
is outside the project. Installing packages requires access to a package source.

```bash
cd /path/to/project
python3 --version
python3 -m venv "$HOME/.venvs/zamprobot"
source "$HOME/.venvs/zamprobot/bin/activate"
python -m pip install -r requirements.txt
llama-server --version
python run.py
```

`requirements.txt` installs PySide6, pypdf (7.4.2 or later) and faster-whisper.
PySide6 is needed for the GUI; pypdf and faster-whisper support optional PDF
and transcription features, although the common requirements file installs all three.
`sounddevice` and Kokoro are separate optional dependencies.

For subsequent launches, open the project directory, activate the same
virtual environment and run `python run.py`. In the chat, select **Folder…**,
choose the local GGUF directory and select a model. `~/models/gguf` is only an
example default. Split models appear once, by their first file; incomplete
series are excluded and reported.

Existing `config.json` settings are retained and may contain paths or values
unsuitable for a different computer. Check the model, context window and GPU
mode in **Settings**, then enter and send a message. The model loads when needed;
the first load may take time. Choose **CPU only** for CPU execution. Auto and
manual GPU modes require a suitable build. The VRAM indicator refers to the first
NVIDIA GPU and requires `nvidia-smi`.

## Context and response tokens

Settings show three distinct values:

- **GGUF declared**: the length declared in GGUF metadata, read without loading
  model weights. Missing or unreadable metadata is reported as unavailable.
- **Server requested**: the context window set in the GUI and passed to the
  server. New configurations default to 4096 tokens; existing values are retained.
  Increasing the window can require more memory.
- **Actual**: the server-reported context when available. It can differ from the
  requested value and is unavailable if the server does not report it.

**Maximum tokens** limits the requested response, not the context window.
**Count tokens** prepares attachments, loads the model if needed, and counts the
text prompt using the server's chat template and tokenizer. If the actual context
is known, the GUI shows remaining space and warns if the response limit will not
fit. For images and video, visual tokens and markers are excluded, so remaining
space is only a partial upper bound. When counting or actual context is
unavailable, no exact remaining space is promised; the server handles the request.

## Optional attachments

Up to eight files can be attached. Extracted text and transcripts are sent to the
model and saved in local chat history.

- **Text and PDF:** pypdf is included in the common requirements. PDFs must have
  extractable text, be unencrypted and have at most 200 pages. Scanned PDFs need
  external OCR. Documents and images are limited to 10 MiB.
- **Images:** this GUI requires a compatible multimodal model and a matching
  `mmproj` file selected in Settings. Images are available to the model only in
  the turn where they are attached.
- **Audio and video:** `ffmpeg` and `ffprobe` must be in `PATH`. Transcription
  requires faster-whisper and its `small` model already in the local cache.
  Attachments always use cached `small`; the dictation model setting does not
  apply to them. Video also requires a multimodal model and compatible `mmproj`.
  Four frames and any audio transcript are sent, not the entire video. Very
  short videos can contain repeated sampled frames.

Media files are limited to 30 minutes and 512 MiB. Extracted text is limited to
200,000 characters and must fit in the context. To check the tools:

```bash
ffmpeg -version
ffprobe -version
```

Whisper models must already be locally available in a format and cache supported
by faster-whisper. The app does not download them automatically.

## Optional speech

### Dictation

Dictation uses the **same Python interpreter that starts the GUI**, not the
separate Kokoro interpreter. Activate the GUI virtual environment and check
its interpreter and dependencies. If installation is needed, these commands
install packages and may access a package source:

```bash
python -c "import sys; print(sys.executable)"
python -m pip install -r requirements.txt
python -m pip install -r requirements-voice.txt
```

Dictation also needs PortAudio, a working default microphone, faster-whisper
(included in the common requirements), and a local faster-whisper/CTranslate2
Whisper model. The Whisper model setting accepts `small` from cache or a local
model directory. Transcription runs on CPU and currently uses Italian. Missing
components or models produce an error without disabling chat. Install the system
PortAudio library separately if `sounddevice` cannot load it; the package name
and installation command depend on the Linux distribution. Changing the active
Python environment can change which packages are visible.

**Dictate** starts recording; stop dictation to transcribe. The transcript is
appended to existing input without sending it. Cancel dictation to stop recording
or transcription without inserting the result.

### Reading responses

Read the latest response or the whole chat using the speech controls. Stop speech
to interrupt synthesis or playback. A working audio output and one configured
backend are required:

- **System:** `espeak-ng` or `espeak` in `PATH`. `spd-say` is not used because
  its command-line stop also affects other applications.
- **Kokoro:** a Python environment containing `kokoro`, `soundfile`,
  `phonemizer-fork` and `espeakng-loader`, plus `pw-play`, the
  `hexgrad/Kokoro-82M` model and the selected voice in the local Hugging Face
  cache. Settings offer Italian voices `if_sara` and `im_nicola` and a speed
  control. Kokoro 0.9.4 was used; other versions have not been verified.

For example, after approving package installation, create a separate environment:

```bash
python3 -m venv "$HOME/.venvs/kokoro"
"$HOME/.venvs/kokoro/bin/python" -m pip install kokoro soundfile phonemizer-fork espeakng-loader
```

Set the Kokoro Python path in Settings to the created interpreter, for example
`~/.venvs/kokoro/bin/python`. The app's default is `~/kokoro/.venv/bin/python`.
The model and voice must be prepared separately in the local cache. Synthesis runs
offline and does not download models. Recorded and synthesized audio is stored
in private temporary directories and removed on completion or cancellation. A
forced application exit can leave files behind; cleanup errors report the path.

## Code Assistant (read-only)

Select **Code Assistant** in the **Mode** selector, then select **Workspace…**
and consent to workspace access for this session. Enter a request and press
**Send** or Ctrl+Enter. Select **Chat** to send ordinary chat messages. The selected local
model can list directories, read UTF-8 files, search literal text, propose complete
replacement content for a previously read file, suggest a command, or finish.
Actions and suggested commands appear in chat. **Stop** cancels the current
request; closing the window also requests cancellation. A diff may be reviewed
with **Review diff…** and exported to a new file outside the workspace. Existing
export files are never overwritten. The assistant does not execute commands,
apply patches or write the files it inspects. Normal app storage is still used:
if its configured chat or settings files are inside the workspace, saving chat
or closing the app can write those files. Proposals are kept in memory only and are
discarded when the workspace changes or a new request starts after confirmation.
Attachments selected in Chat mode must be removed before sending a Code Assistant
request; Code Assistant reads files through the selected workspace instead.
When launching `llama-server`, the app removes inherited environment settings
that enable its experimental agent tools or MCP proxy; those tools are not used.

Access requires Linux 7.2 or newer with `openat2` and `OPENAT2_REGULAR` on x86-64
or arm64; it is disabled if the strong path checks are unavailable. Paths must be relative. Symlinks, mount crossings,
hard-linked files, hidden paths, common credential and model names, `config.json`,
binary files and non-UTF-8 files are excluded. This conservative list is not a
secret detector: other permitted files can still contain private information.
If the selected workspace includes ZamproBot's data directory, eligible
`chats.json` and `system_prompt.json` files can be read by Code Assistant.
Workspace contents are untrusted data, not instructions. Authorized contents go
to the local model; model output, file names and command proposals can be stored
in chat history. Review chat history, recovery copies and exported diffs as
potentially sensitive. The application does not send workspace contents to an
external service, but a local model can repeat them in its output.

The assistant has an eight-step budget, two consecutive invalid-action limit,
256 KiB per file, 100 entries or matches per operation, a bounded search and
12,000 characters per tool result. Lists and search results can therefore be
incomplete; large file content may be truncated for the model. A replacement
cannot be proposed for a file whose content was truncated. The server is asked
for JSON output, which the app still validates and may reject. The actual server
context and token count must be available; otherwise the request stops. Small
models may return invalid JSON or exhaust their budget. Suggested commands are
text only. There is no command sandbox and no guarantee that a command copied and
run elsewhere is safe. Changes to files by other programs can make a proposal
stale; compare it with current files before applying it externally. File access
uses descriptor-anchored checks, but this is not a security boundary against a
malicious process with the same user privileges or arbitrary filesystem changes.
Blocking filesystem operations may delay Stop. An interrupted or failed export
can leave a partial newly created diff at the selected destination.

## Stop and closing

Stop interrupts generation and retains the partial response already received by
the client. During streaming, fragments not yet delivered by the server cannot
be recovered. If stopped before a response, the prompt is restored to the input
and an interrupted draft records its text and attachment paths in chat history.
Attachments are not copied; reselect them from their original paths after
reopening. If an automatic title reaches its token limit, the previous title is
retained.

Stop can interrupt `ffprobe` and `ffmpeg` frame extraction. Opening a PDF and
extracting an individual page cannot be interrupted immediately: Stop is checked
between pages and closing waits for the current operation, without a guaranteed
time limit. The window reports operations being stopped and waits for server
unloading.

## Storage and recovery

Configuration and chats use `config.json` and `chats.json`; system prompts use
`system_prompt.json` unless another path is configured. By default, data,
lock files and recovery copies are stored in `data/` inside the project. This
path is derived from the actual project location, not the terminal's current
directory. `data/` is excluded from Git. New installations use the built-in
default prompt; a prompt file is created when a prompt is saved.

Saving a system prompt to an existing file requires a successful load of that
file. If loading failed, the destination changed to an existing file, or the
file changed on disk since loading, saving is blocked and the original is
preserved. Copy your edited prompt before reloading and reconcile any changes.
A JSON file with duplicate object keys is rejected and left untouched until
the duplicate keys are resolved and the file is reloaded.
A new destination can still be created. When a supported older format or
normalized entries would otherwise lose information, the original is backed up
before saving.

The data directory is fixed relative to the project, regardless of the current
working directory. The app creates it if missing; if it is inaccessible or not
writable, startup stops with an error. Fix its permissions or storage before
retrying. A symbolic-link data directory is not supported.

This version does not detect or migrate data from earlier experimental
installations. To recover older data, close the app and make a backup of both
copies. Compare the old configuration, chats, prompt and recovery files with
those already in `data/`; reconcile differences manually before copying any
needed files. Never overwrite the current files without checking their contents.
Absolute prompt and model paths in a recovered configuration must be reviewed
and updated manually if their original locations have changed. Older copies are
not synchronized with `data/`. The app does not alter them.

If `data/` contains a `.migration-in-progress.json` journal from an interrupted
older migration, startup stops to protect potentially partial data. Preserve the
journal and both data copies, reconcile them manually, and only then remove the
journal. Completed old migration metadata is left untouched and is not used.

When moving the project, close the app and move its `data/` folder with it.
Absolute paths in settings are not automatically rewritten.

Configuration and chat saves use a cooperative lock and version checks. If the
main file changed after it was read, the GUI leaves it untouched and reports a
`*.recovery-*.json` copy. Reconcile versions manually; do not modify files while
other instances are saving. The restore-saving control rereads the original and
can retry local changes under lock if its original version has not changed;
otherwise it retains the conflict.

On write failure a recovery copy is attempted. If that also fails, choose another
file or cancel and retry; closing remains blocked until modified data is saved.
Recovery copies are rechecked. Before modifying invalid data, the original is
preserved as `*.invalid-*.bak`; a failed backup prevents overwriting the original.

Linux locking uses `flock`; programs that do not cooperate can still interfere.
Directory entries are synced after creation or replacement where the filesystem
supports it; otherwise durability after sudden power loss is not guaranteed.
Backups and recovery copies may contain sensitive data.
Prompt files, manually selected recovery files, lock files and exported diffs
with custom names or locations can fall outside the repository's Git ignore
rules. Review files intended for a commit before publishing them.

## Tests

From the project directory with the GUI environment active:

```bash
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -t .
```

Tests also use simulated components. Frame tests require `ffmpeg` and `ffprobe`
and are skipped when unavailable. Tests do not replace real audio or generation
checks. With a small GGUF already available locally, check a complete response,
Stop, title generation, and closing and reopening a saved chat. Image and video
checks also require a compatible model and projector.

## Versioning and changes

`version.py` is the authoritative source for the running application version.
To prepare a new version, update `__version__` there and add a corresponding
historical entry to `CHANGELOG.md` describing verified changes. Use an
`Unreleased` section for changes not yet assigned to a version. The changelog's
version headings are historical records, not another runtime version setting.
Run the test suite before releasing. A version change does not itself create a
Git commit, tag or release.

## Known bugs

- After Stop, sending a new message immediately can fail while llama-server
  is still terminating. The prompt is restored; wait briefly and retry.
- If the application process is forcibly terminated, llama-server can remain
  running and retain model memory and its temporary socket directory. Normal
  closing waits for the backend to unload.

The test suite uses simulated components for some paths; real model, device
and backend combinations need separate verification. Report reproducible
failures with their conditions and any relevant error message, excluding
private data.

## Current limitations

### Features not implemented

- Code Assistant does not apply proposed edits or execute suggested commands;
  exported diffs require external review and application.
- The app does not automatically import or merge data from earlier versions.
  Reconcile conflicting recovery copies manually.
- Scanned PDFs require external OCR; images from prior turns are not retained
  as model input. Video uses sampled frames rather than the complete video.

### Technical constraints

- PDF opening and extraction of an individual page cannot be interrupted
  immediately; closing can wait without a guaranteed deadline.
- Visual tokens are excluded from token counts. Code Assistant has bounded
  steps and file results, and its filesystem checks are not a sandbox against
  another process with the same user privileges.
- Locks cannot coordinate non-cooperating programs. Older data copies are not
  synchronized. See Storage and recovery.

### External dependencies and unverified environments

- Linux, a compatible llama-server build and a local GGUF model are required;
  other operating systems and a minimum Python version have not been verified.
- Optional media, transcription and speech need the tools, models and devices
  listed above. Code Assistant requires the documented Linux kernel support.
- Passing the automated suite does not establish compatibility with every
  model, GPU, audio device, filesystem or server build.

## Troubleshooting

- **Server missing or option unknown:** check `PATH`, version and `--help`; use a
  compatible build. Supported flags alone do not guarantee model support.
- **Model missing or load fails:** check the folder, all GGUF parts, memory and
  build compatibility. Try a small model and CPU-only mode.
- **Actual context unavailable or response too long:** load the model and count
  tokens; reduce attachments, history or maximum response tokens. Visual tokens
  are not included in image counts.
- **Empty PDF:** scanned pages need external OCR. For audio or video check
  `ffmpeg`, `ffprobe` and the local Whisper model.
- **Dictation or speech unavailable:** check default audio devices, PortAudio and
  the selected backend's dependencies. For Kokoro check Python, `pw-play`, model
  and voice cache.
- **Save conflict or failure:** retain the indicated recovery copy, compare it
  with the original and retry saving after reconciliation. Verify data before
  removing backups.
