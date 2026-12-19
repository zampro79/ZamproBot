"""Read-only workspace access using Linux openat2 without symlink traversal."""
import ctypes
import errno
import fnmatch
import os
import platform
import stat
from pathlib import PurePosixPath

MAX_FILE_BYTES = 256 * 1024
MAX_RESULTS = 100
MAX_VISITED = 2000
MAX_DEPTH = 12
EXCLUDED_NAMES = {'.git', '.hg', '.svn', '__pycache__', 'node_modules', 'venv', 'env', '.venv', 'config.json',
                  '.cache', 'cache', 'models', 'model', 'checkpoints', 'credentials', 'secrets'}
EXCLUDED_PATTERNS = ('.*', '*.pem', '*.key', '*.p12', '*.pfx', '*.crt', '*.gguf', '*.ggml',
                     '*.bin', '*.onnx', '*.pt', '*.pth', '*.safetensors', '*.sqlite', '*.sqlite3',
                     '*.db', '*.wav', '*.mp3', '*.mp4', '*.bak', '*.recovery-*.json', '*.lock',
                     '*secret*', '*credential*', '*token*', '*password*', 'id_rsa*', 'id_ed25519*')

class WorkspaceError(Exception):
    pass

class _OpenHow(ctypes.Structure):
    _fields_ = [('flags', ctypes.c_uint64), ('mode', ctypes.c_uint64), ('resolve', ctypes.c_uint64)]

# openat2 is syscall 437 on the supported Linux x86-64 and arm64 ABIs.
_SYS_OPENAT2 = 437
_RESOLVE = 0x01 | 0x02 | 0x04 | 0x08  # NO_XDEV, NO_MAGICLINKS, NO_SYMLINKS, BENEATH
_OPENAT2_REGULAR = 1 << 32  # Linux 7.2+: reject special files before opening them.
_libc = ctypes.CDLL(None, use_errno=True)


def _openat2(directory, path, flags, resolve=_RESOLVE):
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'aarch64'):
        raise WorkspaceError('Secure workspace access requires Linux openat2 on x86-64 or arm64.')
    how = _OpenHow(flags | os.O_CLOEXEC, 0, resolve)
    result = _libc.syscall(_SYS_OPENAT2, directory, ctypes.c_char_p(os.fsencode(path)),
                           ctypes.byref(how), ctypes.sizeof(how))
    if result < 0:
        code = ctypes.get_errno()
        if code in (errno.ENOSYS, errno.EINVAL, errno.EPERM):
            raise WorkspaceError('Secure openat2 path resolution is unavailable; workspace access is disabled.')
        raise OSError(code, os.strerror(code), path)
    return result


def _parts(path, allow_root=False):
    if (not isinstance(path, str) or not path or len(path) > 1024 or '\\' in path
            or any(not char.isprintable() for char in path)):
        raise WorkspaceError('Invalid workspace path.')
    if path == '.' and allow_root:
        return ()
    p = PurePosixPath(path)
    pieces = path.split('/')
    if p.is_absolute() or any(piece in ('', '.', '..') for piece in pieces):
        raise WorkspaceError('Only relative paths inside the workspace are allowed.')
    for piece in pieces:
        lower = piece.lower()
        if lower in EXCLUDED_NAMES or any(fnmatch.fnmatchcase(lower, pattern) for pattern in EXCLUDED_PATTERNS):
            raise WorkspaceError('This path is excluded from workspace access.')
    return tuple(pieces)


class Workspace:
    def __init__(self, path):
        self.root = os.path.abspath(os.fspath(path))
        if self.root in ('/', os.path.expanduser('~')):
            raise WorkspaceError('Select a project directory, not the filesystem root or home directory.')
        _parts(self.root.lstrip('/'))
        root_fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            # Mounts on the way to the selected root are allowed; symlinks are not.
            self.fd = _openat2(root_fd, self.root.lstrip('/') or '.',
                               os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                               _RESOLVE & ~0x01)
        finally:
            os.close(root_fd)
        try:
            probe = _openat2(self.fd, '.', os.O_RDONLY | os.O_DIRECTORY)
            os.close(probe)
            try:
                probe = _openat2(self.fd, '.', os.O_RDONLY | _OPENAT2_REGULAR)
            except OSError as exc:
                if exc.errno != getattr(errno, 'EFTYPE', 134):
                    raise WorkspaceError('Cannot verify regular-file-only access; workspace access is disabled.') from exc
            else:
                os.close(probe)
                raise WorkspaceError('Regular-file-only access is not enforced; workspace access is disabled.')
        except BaseException:
            os.close(self.fd)
            raise

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self): return self
    def __exit__(self, *_args): self.close()

    def _open(self, path, directory=False):
        parts = _parts(path, allow_root=directory)
        name = '/'.join(parts) or '.'
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
        if directory: flags |= os.O_DIRECTORY
        else: flags |= _OPENAT2_REGULAR
        fd = _openat2(self.fd, name, flags)
        info = os.fstat(fd)
        if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
            os.close(fd)
            raise WorkspaceError('Only regular files and directories are supported.')
        if not directory and info.st_nlink != 1:
            os.close(fd)
            raise WorkspaceError('Files with multiple hard links are excluded.')
        return fd

    def read(self, path, stopped=lambda: False):
        if stopped(): raise InterruptedError('Stopped')
        fd = self._open(path)
        try:
            before = os.fstat(fd)
            if before.st_size > MAX_FILE_BYTES: raise WorkspaceError('File exceeds the size limit.')
            chunks, length = [], 0
            while True:
                if stopped(): raise InterruptedError('Stopped')
                chunk = os.read(fd, min(65536, MAX_FILE_BYTES + 1 - length))
                if not chunk: break
                chunks.append(chunk); length += len(chunk)
                if length > MAX_FILE_BYTES: raise WorkspaceError('File exceeds the size limit.')
            after = os.fstat(fd)
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_nlink) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_nlink):
                raise WorkspaceError('File changed while reading; retry.')
            data = b''.join(chunks)
            if b'\x00' in data: raise WorkspaceError('Binary files are excluded.')
            try: return data.decode('utf-8')
            except UnicodeDecodeError as exc: raise WorkspaceError('Only UTF-8 text files are supported.') from exc
        finally:
            os.close(fd)

    def list(self, path='.', stopped=lambda: False):
        fd = self._open(path, directory=True)
        result = []
        try:
            with os.scandir(fd) as entries:
                for index, entry in enumerate(entries):
                    if stopped(): raise InterruptedError('Stopped')
                    if index >= MAX_VISITED: break
                    rel = entry.name if path == '.' else path + '/' + entry.name
                    try:
                        _parts(rel)
                        if entry.is_symlink(): continue
                        if entry.is_dir(follow_symlinks=False): kind = 'directory'
                        elif entry.is_file(follow_symlinks=False): kind = 'file'
                        else: continue
                        # Verify the path against openat2 before returning it.
                        check = self._open(rel, directory=(kind == 'directory'))
                        os.close(check)
                        result.append({'path': rel, 'type': kind})
                    except (OSError, WorkspaceError): continue
                    if len(result) >= MAX_RESULTS: break
            return result
        finally: os.close(fd)

    def search(self, query, stopped=lambda: False):
        if not isinstance(query, str) or not query or len(query) > 200 or '\n' in query:
            raise WorkspaceError('Search must be a non-empty single line of at most 200 characters.')
        matches, pending, visited, bytes_read = [], [('.', 0)], 0, 0
        while pending and visited < MAX_VISITED and len(matches) < MAX_RESULTS:
            if stopped(): raise InterruptedError('Stopped')
            directory, depth = pending.pop()
            for entry in self.list(directory, stopped):
                visited += 1
                if stopped(): raise InterruptedError('Stopped')
                if entry['type'] == 'directory':
                    if depth < MAX_DEPTH: pending.append((entry['path'], depth + 1))
                    continue
                try: content = self.read(entry['path'], stopped)
                except (OSError, WorkspaceError): continue
                bytes_read += len(content.encode('utf-8'))
                if bytes_read > 2 * 1024 * 1024:
                    return matches
                for line_no, line in enumerate(content.splitlines(), 1):
                    if query in line:
                        matches.append({'path': entry['path'], 'line': line_no, 'text': line[:500]})
                        if len(matches) >= MAX_RESULTS: break
                if len(matches) >= MAX_RESULTS or visited >= MAX_VISITED: break
        return matches


def export_diff(destination, text, workspace_identity):
    """Create a new diff outside the workspace without following symlinks."""
    target = os.path.abspath(os.fspath(destination))
    parent, name = os.path.split(target)
    if not name or name in ('.', '..') or '\x00' in name:
        raise WorkspaceError('Invalid export path.')
    root = os.open('/', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        parent_fd = _openat2(root, parent.lstrip('/') or '.', os.O_RDONLY | os.O_DIRECTORY, _RESOLVE & ~0x01)
    finally:
        os.close(root)
    try:
        current = os.dup(parent_fd)
        try:
            for _ in range(512):
                info = os.fstat(current)
                if (info.st_dev, info.st_ino) == tuple(workspace_identity):
                    raise WorkspaceError('Export the diff outside the workspace.')
                upper = os.open('..', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=current)
                upper_info = os.fstat(upper)
                if (upper_info.st_dev, upper_info.st_ino) == (info.st_dev, info.st_ino):
                    os.close(upper)
                    break
                os.close(current)
                current = upper
            else:
                raise WorkspaceError('Unable to verify export location.')
        finally:
            os.close(current)
        fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
                     0o600, dir_fd=parent_fd)
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
    finally:
        os.close(parent_fd)
