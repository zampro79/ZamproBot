# Third-party components and release preparation

This inventory describes the current source checkout and separately installed
components. It is not a complete bill of materials for a packaged release or a
legal opinion. Requirements specify minimum versions rather than pinned builds;
check the exact versions, wheels, native libraries and licenses actually shipped.

## Included in the repository

The tracked tree contains application source, tests, documentation and an
example prompt. No model weights, third-party executables or Python dependency
packages were identified in the tracked tree. This inventory does not establish
the provenance of every individual source contribution; review provenance if
third-party material is later added. The project license is in [LICENSE](LICENSE).

## Installed separately

The app and its documentation refer to the following external components. They
are not included in this repository. For a future bundle, record exact versions
and review the notices and licenses of each component and its dependencies.

| Component | Upstream license information and release considerations |
| --- | --- |
| Python | [Python licenses and third-party notices](https://docs.python.org/3/license.html); inspect the selected interpreter distribution if bundled. |
| PySide6, Shiboken and Qt | [Qt for Python licensing](https://doc.qt.io/qtforpython-6.10/index.html) identifies LGPLv3/GPLv3 and commercial options. Qt modules and [third-party components](https://doc.qt.io/qtforpython-6/licenses.html) may have different terms. A bundle needs a component-specific compliance review, including applicable notices, source availability and relinking/replacement rights. |
| pypdf | [BSD-3-Clause](https://github.com/py-pdf/pypdf/blob/main/pyproject.toml); preserve applicable copyright and license notices when redistributing. |
| faster-whisper | [MIT](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE); preserve the copyright and license notice. CTranslate2, PyAV and other dependencies need their own review. |
| sounddevice | [MIT](https://github.com/spatialaudio/python-sounddevice); also requires [PortAudio](https://github.com/PortAudio/portaudio/blob/master/LICENSE.txt), which has its own permissive license and notice conditions. |
| llama.cpp / llama-server | [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE); retain the notice when distributing. Check the actual build, linked backends and third-party components separately. |
| ffmpeg and ffprobe | [FFmpeg licensing](https://ffmpeg.org/legal.html) depends on configuration and enabled libraries; LGPL, GPL or nonfree build options have different consequences. Check the exact binaries, source and configuration before redistribution. |
| espeak-ng; espeak fallback | [espeak-ng](https://github.com/espeak-ng/espeak-ng) states GPL-3.0-or-later, with additional component licenses. Verify the separately installed `espeak` implementation and version independently. Distribution requires review of applicable GPL obligations and how the packaged components interact. |
| PipeWire `pw-play` | Part of [PipeWire](https://github.com/PipeWire/pipewire/blob/master/COPYING); check the actual build and component-specific licenses before bundling. |
| Kokoro Python library | [Apache-2.0](https://github.com/hexgrad/kokoro/blob/main/LICENSE); distribution requires the applicable license, notices and change information. Its dependencies need separate review. |
| soundfile, phonemizer-fork, espeakng-loader | [soundfile](https://github.com/bastibe/python-soundfile/blob/master/LICENSE) is BSD-3-Clause; [phonemizer-fork](https://pypi.org/project/phonemizer-fork/) declares GPL-3.0-or-later. For [espeakng-loader](https://pypi.org/project/espeakng-loader/), verify the exact package license and bundled native libraries. Review the applicable GPL obligations and component interactions before packaging; check libsndfile and espeak-ng separately. |
| NVIDIA tooling | `nvidia-smi` is optional and supplied separately; inspect the applicable NVIDIA driver and distribution terms for the actual package. |

## Models and voice files

Models and projectors are supplied separately by the user. GGUF is a file
format, not a license: inspect the original model, conversion, projector and
any usage restrictions for each file before use or redistribution.

The [Systran faster-whisper-small model card](https://huggingface.co/Systran/faster-whisper-small)
declares MIT for that particular conversion. Other Whisper-compatible models
must be checked individually. The [hexgrad/Kokoro-82M model card](https://huggingface.co/hexgrad/Kokoro-82M)
declares Apache-2.0 for that model and lists CC BY training-audio attributions;
review the card, the exact revision and any separately distributed voice assets.
Neither statement applies to unrelated models.

## Before a packaged release

Choose the exact binaries, model files and distribution method, generate a
complete dependency inventory, and review each artifact's notices and source
requirements. Include license texts and attribution where required; review
LGPL/GPL obligations and Apache NOTICE and modification requirements where
applicable. Check model redistribution and use terms independently. Source-only
publication of this repository does not by itself distribute the separately
installed tools or downloaded models, but any third-party material actually
included must still satisfy its own terms.
