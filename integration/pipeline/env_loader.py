"""
pipeline/env_loader.py — loads the integration project's .env file into
os.environ (python's os.getenv does not read .env files by itself).

Existing environment variables are never overwritten, so a value set in the
terminal still wins over the file. Works with or without python-dotenv.
"""
import os

_loaded_from = []


def _candidate_paths():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # integration root
    seen = []
    for d in (root, os.getcwd()):
        p = os.path.join(d, ".env")
        if p not in seen:
            seen.append(p)
    return seen


def _parse_line(line):
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    if line.lower().startswith("export "):
        line = line[7:].lstrip()
    key, value = line.split("=", 1)
    key, value = key.strip(), value.strip()
    if value[:1] in ('"', "'") and value[-1:] == value[:1] and len(value) >= 2:
        value = value[1:-1]
    elif " #" in value:                      # trailing comment on an unquoted value
        value = value.split(" #", 1)[0].rstrip()
    return (key, value) if key else None


def load_env(verbose=False):
    """Returns the list of .env files that were read."""
    if _loaded_from:
        return list(_loaded_from)
    for path in _candidate_paths():
        if not os.path.isfile(path):
            continue
        try:
            # utf-8-sig: Windows Notepad saves a BOM that would otherwise
            # corrupt the first variable name.
            with open(path, "r", encoding="utf-8-sig") as f:
                for raw in f:
                    kv = _parse_line(raw)
                    if kv and kv[0] not in os.environ:
                        os.environ[kv[0]] = kv[1]
            _loaded_from.append(path)
        except OSError as exc:
            print(f"[env] Could not read {path}: {exc}")
    if verbose:
        print("[env] loaded:", _loaded_from or "no .env file found")
    return list(_loaded_from)