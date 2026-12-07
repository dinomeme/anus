"""Local settings and Windows user-bound credential storage."""

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
from uuid import uuid4


def directory():
    return Path(os.getenv("LOCALAPPDATA") or Path.home()) / "Kadr"


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_settings():
    try:
        data = json.loads((directory() / "settings.json").read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(data):
    atomic_write(directory() / "settings.json", json.dumps(data).encode())


class Blob(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def dpapi(data, encrypt):
    if os.name != "nt":
        raise OSError("Credential storage requires Windows.")
    library = ctypes.WinDLL("crypt32", use_last_error=True)
    protected = ctypes.WinDLL("kernel32", use_last_error=True)
    release = protected.LocalFree
    release.argtypes = [ctypes.c_void_p]
    release.restype = ctypes.c_void_p
    function = library.CryptProtectData if encrypt else library.CryptUnprotectData
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    function.restype = wintypes.BOOL
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source, target = Blob(len(data), buffer), Blob()
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(target.data, target.length)
    finally:
        release(target.data)


def save_session(data, path=None):
    path = path or directory() / "openai-session.bin"
    atomic_write(path, dpapi(json.dumps(data).encode(), encrypt=True))


def load_session(path=None):
    path = path or directory() / "openai-session.bin"
    try:
        data = json.loads(dpapi(path.read_bytes(), encrypt=False))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None
