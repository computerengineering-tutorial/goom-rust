use goom_core::{GoomEngine, SceneMode};
use std::slice;

/// Creates a new GoomEngine instance. Caller owns the returned pointer and must call `goom_android_destroy`.
#[no_mangle]
pub unsafe extern "C" fn goom_android_create(
    width: u32,
    height: u32,
    sample_rate: f32,
) -> *mut GoomEngine {
    let engine = Box::new(GoomEngine::new(
        width as usize,
        height as usize,
        sample_rate,
    ));
    Box::into_raw(engine)
}

/// Destroys a GoomEngine instance allocated with `goom_android_create`.
#[no_mangle]
pub unsafe extern "C" fn goom_android_destroy(engine: *mut GoomEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Resizes the engine internal framebuffer and visual systems.
#[no_mangle]
pub unsafe extern "C" fn goom_android_resize(engine: *mut GoomEngine, width: u32, height: u32) {
    if let Some(engine) = engine.as_mut() {
        engine.resize(width as usize, height as usize);
    }
}

/// Feeds normalized float PCM audio samples and copies RGBA pixels into `out_pixels`.
#[no_mangle]
pub unsafe extern "C" fn goom_android_render_f32(
    engine: *mut GoomEngine,
    samples: *const f32,
    sample_count: usize,
    channels: usize,
    out_pixels: *mut u8,
) {
    if let (Some(engine), false) = (engine.as_mut(), samples.is_null()) {
        let input_slice = slice::from_raw_parts(samples, sample_count);
        let fb = engine.render_frame_f32(input_slice, channels);

        if !out_pixels.is_null() {
            let fb_bytes = fb.as_raw_bytes();
            let dest_slice = slice::from_raw_parts_mut(out_pixels, fb_bytes.len());
            dest_slice.copy_from_slice(fb_bytes);
        }
    }
}

/// Returns a direct pointer to the engine's internal RGBA framebuffer.
#[no_mangle]
pub unsafe extern "C" fn goom_android_get_buffer_ptr(engine: *mut GoomEngine) -> *const u8 {
    if let Some(engine) = engine.as_ref() {
        engine.framebuffer().as_raw_bytes().as_ptr()
    } else {
        std::ptr::null()
    }
}

/// Switch active scene (0: NeonHighway, 1: CyberTentacles, 2: MysticIFS, 3: Hyperspace).
#[no_mangle]
pub unsafe extern "C" fn goom_android_set_scene(engine: *mut GoomEngine, scene_id: u8) {
    if let Some(engine) = engine.as_mut() {
        let scene = match scene_id {
            0 => SceneMode::NeonHighway,
            1 => SceneMode::CyberTentacles,
            2 => SceneMode::MysticIFS,
            _ => SceneMode::Hyperspace,
        };
        engine.set_scene(scene);
    }
}
