# Changelog

## 0.1.0

First development version and initial versioned baseline; intended for testing
and experimentation and may contain bugs and unexpected behavior.

- Renamed the project to ZamproBot and fixed configuration and chat storage to
  the project data directory; previous experimental data requires manual recovery.
- Removed the environment-dependent test of launchers outside this repository;
  documented that those launchers are not part of the project.

- Local GGUF chat through llama-server, with streaming, Stop and saved chats.
- Configurable context and response limits, and optional token counting.
- Text, PDF, image, audio and video attachments with the dependencies and
  restrictions described in the README.
- Optional dictation and response playback through system speech or Kokoro.
- Read-only Code Assistant with workspace consent, structured actions, diff
  proposals and command suggestions; it does not apply changes or run commands.
- Local data storage and recovery on save conflicts or failures.
