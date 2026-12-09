use goom_core::{GoomEngine, SceneMode};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct GoomWeb {
    engine: GoomEngine,
}

#[wasm_bindgen]
impl GoomWeb {
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, sample_rate: f32) -> Self {
        Self {
            engine: GoomEngine::new(width as usize, height as usize, sample_rate),
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.engine.resize(width as usize, height as usize);
    }

    /// Renders incoming Float32Array PCM audio and returns a raw pointer
    /// to the WebAssembly memory where the RGBA framebuffer resides.
    /// This enables zero-copy transfer into an HTML5 Canvas `ImageData`.
    pub fn render_frame(&mut self, samples: &[f32], channels: usize) -> *const u8 {
        let fb = self.engine.render_frame_f32(samples, channels);
        fb.as_raw_bytes().as_ptr()
    }

    /// Direct pointer to RGBA framebuffer in WASM linear memory.
    pub fn buffer_ptr(&self) -> *const u8 {
        self.engine.framebuffer().as_raw_bytes().as_ptr()
    }

    /// Size of RGBA framebuffer in bytes (width * height * 4).
    pub fn buffer_len(&self) -> usize {
        self.engine.framebuffer().as_raw_bytes().len()
    }

    pub fn set_scene(&mut self, scene_id: u8) {
        let scene = match scene_id {
            0 => SceneMode::NeonHighway,
            1 => SceneMode::CyberTentacles,
            2 => SceneMode::MysticIFS,
            _ => SceneMode::Hyperspace,
        };
        self.engine.set_scene(scene);
    }

    pub fn set_auto_cycle(&mut self, enabled: bool) {
        self.engine.set_auto_cycle(enabled);
    }

    pub fn toggle_spectrum_bars(&mut self) -> bool {
        self.engine.show_spectrum_bars = !self.engine.show_spectrum_bars;
        self.engine.show_spectrum_bars
    }

    pub fn volume(&self) -> f32 {
        self.engine.metrics().volume
    }

    pub fn is_goom(&self) -> bool {
        self.engine.metrics().is_goom
    }
}
