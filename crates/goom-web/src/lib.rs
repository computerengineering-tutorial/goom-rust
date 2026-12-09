//! WebAssembly (`wasm-bindgen`) bindings for `goom-core`.
//!
//! Exposes [`GoomWeb`] to JavaScript/TypeScript so browser applications can
//! stream `Float32Array` PCM audio into the visualizer and read the resulting
//! RGBA framebuffer directly out of WASM linear memory for HTML5 Canvas rendering.

use goom_core::{GoomEngine, SceneMode};
use wasm_bindgen::prelude::*;

/// WebAssembly wrapper around [`GoomEngine`] exported via `wasm-bindgen`.
#[wasm_bindgen]
pub struct GoomWeb {
    /// Underlying Goom visualization engine instance.
    engine: GoomEngine,
}

#[wasm_bindgen]
impl GoomWeb {
    /// Creates a new [`GoomWeb`] visualizer with the given dimensions and audio sample rate.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, sample_rate: f32) -> Self {
        Self {
            engine: GoomEngine::new(width as usize, height as usize, sample_rate),
        }
    }

    /// Resizes the internal framebuffer and scene state to `width` x `height` pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.engine.resize(width as usize, height as usize);
    }

    /// Renders incoming `Float32Array` PCM audio and returns a raw pointer
    /// to the WebAssembly linear memory where the RGBA framebuffer resides.
    ///
    /// This enables zero-copy transfer into an HTML5 Canvas `ImageData` via
    /// `new Uint8ClampedArray(wasm.memory.buffer, ptr, len)`.
    /// Note that calling [`GoomWeb::resize`] or mutating the engine later may
    /// reallocate the underlying buffer and invalidate previously returned pointers.
    pub fn render_frame(&mut self, samples: &[f32], channels: usize) -> *const u8 {
        let fb = self.engine.render_frame_f32(samples, channels);
        fb.as_raw_bytes().as_ptr()
    }

    /// Direct pointer to the RGBA framebuffer in WASM linear memory.
    pub fn buffer_ptr(&self) -> *const u8 {
        self.engine.framebuffer().as_raw_bytes().as_ptr()
    }

    /// Size of the RGBA framebuffer in bytes (`width * height * 4`).
    pub fn buffer_len(&self) -> usize {
        self.engine.framebuffer().as_raw_bytes().len()
    }

    /// Switches the active visualization scene by numeric ID:
    /// `0` = `NeonHighway`, `1` = `CyberTentacles`, `2` = `MysticIFS`, `_` = `Hyperspace`.
    pub fn set_scene(&mut self, scene_id: u8) {
        let scene = match scene_id {
            0 => SceneMode::NeonHighway,
            1 => SceneMode::CyberTentacles,
            2 => SceneMode::MysticIFS,
            _ => SceneMode::Hyperspace,
        };
        self.engine.set_scene(scene);
    }

    /// Enables or disables automatic beat-driven scene cycling.
    pub fn set_auto_cycle(&mut self, enabled: bool) {
        self.engine.set_auto_cycle(enabled);
    }

    /// Toggles the bottom spectrum analyzer bars overlay and returns the new visibility state.
    pub fn toggle_spectrum_bars(&mut self) -> bool {
        self.engine.show_spectrum_bars = !self.engine.show_spectrum_bars;
        self.engine.show_spectrum_bars
    }

    /// Returns the most recent normalized audio volume metric from the engine.
    pub fn volume(&self) -> f32 {
        self.engine.metrics().volume
    }

    /// Returns `true` if the most recent frame triggered a Goom beat/impact event.
    pub fn is_goom(&self) -> bool {
        self.engine.metrics().is_goom
    }
}
