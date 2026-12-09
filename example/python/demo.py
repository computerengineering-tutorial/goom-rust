"""Minimal demo rendering Goom frames from synthetic PCM audio to a PPM image."""

from __future__ import annotations

import math
import time
from pathlib import Path

from goom import GoomEngine


def write_ppm(path: Path, width: int, height: int, rgba: bytes) -> None:
    """Save RGBA buffer as a binary P6 PPM file without external dependencies."""
    rgb = bytearray(width * height * 3)
    for i in range(width * height):
        src = i * 4
        dst = i * 3
        rgb[dst] = rgba[src]
        rgb[dst + 1] = rgba[src + 1]
        rgb[dst + 2] = rgba[src + 2]
    with path.open("wb") as f:
        f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        f.write(rgb)


def main() -> None:
    width, height = 320, 180
    frames = 30
    samples_per_ch = 512

    with GoomEngine(width=width, height=height, sample_rate=44100.0) as engine:
        engine.set_scene(GoomEngine.SCENE_NEON_HIGHWAY)
        t0 = time.perf_counter()
        last_rgba = b""

        for frame_idx in range(frames):
            pcm = []
            beat_env = max(0.0, math.sin(frame_idx * 0.35)) ** 4
            for i in range(samples_per_ch):
                t = frame_idx * samples_per_ch + i
                l = math.sin(t * 0.02) * (0.3 + 0.65 * beat_env)
                r = math.sin(t * 0.05) * (0.25 + 0.55 * beat_env)
                pcm.extend((l, r))
            last_rgba = engine.render_f32(pcm, channels=2)

        elapsed = time.perf_counter() - t0

    non_zero = sum(1 for b in last_rgba if b != 0)
    out_path = Path(__file__).resolve().parent / "output_frame.ppm"
    write_ppm(out_path, width, height, last_rgba)
    print(
        f"Rendered {frames} frames ({width}x{height}) in {elapsed:.3f}s "
        f"({frames / elapsed:.1f} FPS), non-zero bytes: {non_zero}/{len(last_rgba)}"
    )
    print(f"Saved preview image: {out_path}")


if __name__ == "__main__":
    main()
