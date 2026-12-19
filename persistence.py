"""Save with conflict detection between cooperating processes."""
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path


class SaveConflict(Exception):
    pass


class SnapshotFile:
    def __init__(self, path: Path):
        self.path = path
        self.version = None
        self.loaded = False

    @contextlib.contextmanager
    def _locked(self):
        # Il file di lock non viene mai sostituito, a differenza del JSON.
        lock_path = self.path.with_name(self.path.name + '.lock')
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(fd, 'r+b') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _read(self):
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            return None

    @staticmethod
    def _version(raw):
        return None if raw is None else hashlib.sha256(raw).digest()

    def read(self):
        with self._locked():
            raw = self._read()
            self.version = self._version(raw)
            self.loaded = True
            return raw

    def write(self, payload, writer):
        if not self.loaded:
            raise SaveConflict('The original file could not be read: saving is blocked.')
        with self._locked():
            if self._version(self._read()) != self.version:
                raise SaveConflict('The file was modified by another instance or program.')
            writer(self.path, payload)
            # Calcolare la versione dai byte effettivamente scritti.
            self.version = self._version(self._read())
