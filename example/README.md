# Goom Rust — Lightweight Examples

Minimal, self-contained examples for every target platform in `crates/`:

| Target | Directory | Stack | Build / Run |
| --- | --- | --- | --- |
| **Web (WASM)** | [web/](web/) | `goom-web` + HTML5 Canvas + Web Audio API | `cd web && ./build.sh && python3 -m http.server 8080` |
| **Android APK** | [android/](android/) | `goom-android` JNI + `SurfaceView` + NDK/SDK `aapt2`/`d8`/`apksigner` | `cd android && ./build_apk.sh` |
| **Python Binding** | [python/](python/) | Pure Python `ctypes` over `libgoom_android.so` (`c_api`) | `cd python && ./build.sh` |
| **Desktop** | [desktop/](desktop/) | `goom-desktop` (`winit` + `pixels` + `symphonia`) | `cd desktop && ./run.sh` |
