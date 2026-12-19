"""Lightweight system memory monitoring."""
from pathlib import Path


def system_memory(path: Path = Path('/proc/meminfo')) -> tuple[int, int] | None:
    """Return used and total memory in bytes using Linux MemAvailable."""
    try:
        fields = {}
        for line in path.read_text(encoding='ascii').splitlines():
            name, _, value = line.partition(':')
            if name in {'MemTotal', 'MemAvailable'}:
                fields[name] = int(value.split()[0]) * 1024
        total = fields['MemTotal']
        available = fields['MemAvailable']
        if total <= 0 or not 0 <= available <= total:
            return None
        return total - available, total
    except (OSError, UnicodeError, KeyError, ValueError, IndexError):
        return None


def parse_nvidia_memory(output: str) -> tuple[int, int] | None:
    """Use the first GPU reported by nvidia-smi, in MiB."""
    try:
        used, total = (int(value.strip()) for value in output.splitlines()[0].split(','))
        if total <= 0 or not 0 <= used <= total:
            return None
        return used, total
    except (ValueError, IndexError):
        return None
