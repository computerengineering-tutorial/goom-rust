# Goom Desktop Example

Lightweight launcher for `crates/goom-desktop` (`pixels` + `winit` + `symphonia`).

## Run

```bash
# Default (synthetic audio + file open support via 'O' key / drag-and-drop)
./run.sh

# With live microphone/system audio capture (requires ALSA dev headers on Linux)
./run.sh --live-audio
```

Or directly from the workspace root:

```bash
cargo run --release -p goom-desktop
```
