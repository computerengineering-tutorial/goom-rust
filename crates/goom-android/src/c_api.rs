//! C-compatible FFI layer for Android NDK and other native C/C++ consumers.
//!
//! Provides opaque-pointer lifecycle management, resizing, PCM `f32` rendering,
//! direct framebuffer access, and scene selection over an `extern "C"` ABI.

use goom_core::{GoomEngine, SceneMode};
use std::slice;

/// Creates a new [`GoomEngine`] instance on the heap and returns an opaque pointer.
///
/// Caller owns the returned pointer and must eventually free it with
/// [`goom_android_destroy`].
///
/// # Safety
///
/// The returned pointer must not be aliased or freed with any allocator other
/// than [`goom_android_destroy`].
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

/// Destroys a [`GoomEngine`] instance previously allocated with [`goom_android_create`].
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
///
/// `engine` must either be null or a valid, non-freed pointer returned by
/// [`goom_android_create`], and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn goom_android_destroy(engine: *mut GoomEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Resizes the engine's internal framebuffer and visual systems.
///
/// Passing a null `engine` pointer is a no-op.
///
/// # Safety
///
/// If non-null, `engine` must be a valid pointer to a live [`GoomEngine`]
/// with exclusive mutable access for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn goom_android_resize(engine: *mut GoomEngine, width: u32, height: u32) {
    if let Some(engine) = engine.as_mut() {
        engine.resize(width as usize, height as usize);
    }
}

/// Feeds normalized float PCM audio samples and copies RGBA pixels into `out_pixels`.
///
/// If `out_pixels` is null, the frame is still rendered internally (and can be
/// read via [`goom_android_get_buffer_ptr`]). If either `engine` or `samples`
/// is null, this function is a no-op.
///
/// # Safety
///
/// - `engine` must be null or a valid, exclusively-borrowed [`GoomEngine`] pointer.
/// - `samples` must be null or point to at least `sample_count` contiguous,
///   properly aligned `f32` elements.
/// - `out_pixels`, if non-null, must point to a writable buffer of at least
///   `width * height * 4` bytes matching the engine's current framebuffer size.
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

/// Returns a direct pointer to the engine's internal RGBA framebuffer, or null if `engine` is null.
///
/// # Safety
///
/// - If non-null, `engine` must point to a valid [`GoomEngine`].
/// - The returned pointer is only valid until the next mutating call on `engine`
///   (such as [`goom_android_resize`] or [`goom_android_destroy`]).
#[no_mangle]
pub unsafe extern "C" fn goom_android_get_buffer_ptr(engine: *mut GoomEngine) -> *const u8 {
    if let Some(engine) = engine.as_ref() {
        engine.framebuffer().as_raw_bytes().as_ptr()
    } else {
        std::ptr::null()
    }
}

/// Returns the byte length of the engine's internal RGBA framebuffer (`width * height * 4`),
/// or `0` if `engine` is null.
///
/// # Safety
///
/// If non-null, `engine` must point to a valid [`GoomEngine`].
#[no_mangle]
pub unsafe extern "C" fn goom_android_get_buffer_len(engine: *mut GoomEngine) -> usize {
    if let Some(engine) = engine.as_ref() {
        engine.framebuffer().as_raw_bytes().len()
    } else {
        0
    }
}

/// Switches the active scene (`0`: `NeonHighway`, `1`: `CyberTentacles`, `2`: `MysticIFS`, `_`: `Hyperspace`).
///
/// Passing a null `engine` pointer is a no-op.
///
/// # Safety
///
/// If non-null, `engine` must be a valid pointer to a live [`GoomEngine`]
/// with exclusive mutable access for the duration of this call.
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
