"""Lightweight Python ctypes binding for goom-core via libgoom_android."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, Optional


def _default_lib_name() -> str:
    if sys.platform == "darwin":
        return "libgoom_android.dylib"
    if sys.platform == "win32":
        return "goom_android.dll"
    return "libgoom_android.so"


def find_library(lib_path: Optional[str | os.PathLike[str]] = None) -> Path:
    """Locate the compiled goom_android shared library."""
    if lib_path is not None:
        p = Path(lib_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Goom shared library not found at: {p}")

    env_path = os.environ.get("GOOM_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    root = Path(__file__).resolve().parents[2]
    name = _default_lib_name()
    for profile in ("release", "debug"):
        candidate = root / "target" / profile / name
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find {name} in target/release or target/debug. "
        "Run: cargo build --release -p goom-android"
    )


class GoomEngine:
    """Python wrapper around the native Goom visualization engine."""

    SCENE_NEON_HIGHWAY = 0
    SCENE_CYBER_TENTACLES = 1
    SCENE_MYSTIC_IFS = 2
    SCENE_HYPERSPACE = 3

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        sample_rate: float = 44100.0,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")

        self._lib = ctypes.CDLL(str(find_library(lib_path)))
        self._configure_ffi()

        self._width = int(width)
        self._height = int(height)
        self._handle = self._lib.goom_android_create(
            ctypes.c_uint32(self._width),
            ctypes.c_uint32(self._height),
            ctypes.c_float(sample_rate),
        )
        if not self._handle:
            raise RuntimeError("goom_android_create returned null")

    def _configure_ffi(self) -> None:
        lib = self._lib
        lib.goom_android_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float]
        lib.goom_android_create.restype = ctypes.c_void_p

        lib.goom_android_destroy.argtypes = [ctypes.c_void_p]
        lib.goom_android_destroy.restype = None

        lib.goom_android_resize.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.goom_android_resize.restype = None

        lib.goom_android_render_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.goom_android_render_f32.restype = None

        lib.goom_android_get_buffer_ptr.argtypes = [ctypes.c_void_p]
        lib.goom_android_get_buffer_ptr.restype = ctypes.POINTER(ctypes.c_uint8)

        lib.goom_android_get_buffer_len.argtypes = [ctypes.c_void_p]
        lib.goom_android_get_buffer_len.restype = ctypes.c_size_t

        lib.goom_android_set_scene.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        lib.goom_android_set_scene.restype = None

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def resize(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self._width = int(width)
        self._height = int(height)
        self._lib.goom_android_resize(
            self._handle, ctypes.c_uint32(self._width), ctypes.c_uint32(self._height)
        )

    def set_scene(self, scene_id: int) -> None:
        self._lib.goom_android_set_scene(self._handle, ctypes.c_uint8(scene_id))

    def render_f32(self, samples: Iterable[float], channels: int = 2) -> bytes:
        """Render one frame from normalized f32 PCM samples and return RGBA bytes."""
        if channels <= 0:
            raise ValueError("channels must be positive")
        sample_list = list(samples) if not isinstance(samples, (list, tuple)) else samples
        n = len(sample_list)
        pcm_arr = (ctypes.c_float * n)(*sample_list)
        self._lib.goom_android_render_f32(
            self._handle,
            pcm_arr,
            ctypes.c_size_t(n),
            ctypes.c_size_t(channels),
            None,
        )
        ptr = self._lib.goom_android_get_buffer_ptr(self._handle)
        buf_len = self._lib.goom_android_get_buffer_len(self._handle)
        return ctypes.string_at(ptr, buf_len)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.goom_android_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "GoomEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
