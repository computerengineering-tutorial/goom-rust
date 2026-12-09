//! JNI bindings for Android/JVM consumers (`org.goom.GoomEngine`).
//!
//! Exposes native methods using an opaque `jlong` handle and zero-copy
//! `java.nio.ByteBuffer` direct buffers for audio input and RGBA pixel output.

use goom_core::{GoomEngine, SceneMode};
use jni::objects::{JByteBuffer, JClass};
use jni::sys::{jint, jlong};
use jni::JNIEnv;

/// Allocates a new [`GoomEngine`] instance and returns its raw pointer as a `jlong` handle.
///
/// # Safety
///
/// - `width` and `height` must be non-negative; negative values wrap when cast to `usize`.
/// - The caller must eventually release the returned handle via
///   [`Java_org_goom_GoomEngine_nativeDestroy`].
#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeCreate(
    _env: JNIEnv,
    _class: JClass,
    width: jint,
    height: jint,
    sample_rate: f32,
) -> jlong {
    if width <= 0 || height <= 0 {
        return 0;
    }
    let engine = Box::new(GoomEngine::new(
        width as usize,
        height as usize,
        sample_rate,
    ));
    Box::into_raw(engine) as jlong
}

/// Destroys a [`GoomEngine`] instance identified by `handle`.
///
/// Passing `0` is a safe no-op.
///
/// # Safety
///
/// `handle` must be `0` or a valid, non-freed handle returned by
/// [`Java_org_goom_GoomEngine_nativeCreate`], and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeDestroy(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle != 0 {
        drop(Box::from_raw(handle as *mut GoomEngine));
    }
}

/// Resizes the [`GoomEngine`] framebuffer and visual state for `handle`.
///
/// Passing `0` for `handle` is a no-op.
///
/// # Safety
///
/// - `handle` must be `0` or a valid, exclusively-borrowed [`GoomEngine`] handle.
/// - `width` and `height` must be non-negative.
#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeResize(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    width: jint,
    height: jint,
) {
    if width <= 0 || height <= 0 {
        return;
    }
    if let Some(engine) = (handle as *mut GoomEngine).as_mut() {
        engine.resize(width as usize, height as usize);
    }
}

/// Renders one frame from a direct `ByteBuffer` of `f32` PCM samples into a direct RGBA `ByteBuffer`.
///
/// Reads `audio_direct_buffer` capacity in bytes, interprets it as `&[f32]`, runs
/// [`GoomEngine::render_frame_f32`], and copies up to `pixel_direct_buffer` capacity bytes
/// of RGBA output.
///
/// # Safety
///
/// - `handle` must be `0` or a valid, exclusively-borrowed [`GoomEngine`] handle.
/// - `audio_direct_buffer` and `pixel_direct_buffer` must be valid JNI direct `ByteBuffer`
///   references; `audio_direct_buffer`'s backing address must be 4-byte aligned for `f32`
///   and readable for its reported capacity.
/// - `channels` must be positive.
#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeRenderDirect(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    audio_direct_buffer: JByteBuffer,
    channels: jint,
    pixel_direct_buffer: JByteBuffer,
) {
    if channels <= 0 {
        return;
    }
    if let Some(engine) = (handle as *mut GoomEngine).as_mut() {
        let audio_ptr = env.get_direct_buffer_address(&audio_direct_buffer);
        let audio_capacity = env.get_direct_buffer_capacity(&audio_direct_buffer);
        let pixel_ptr = env.get_direct_buffer_address(&pixel_direct_buffer);
        let pixel_capacity = env.get_direct_buffer_capacity(&pixel_direct_buffer);

        if let (Ok(audio_p), Ok(audio_cap), Ok(pix_p), Ok(pix_cap)) =
            (audio_ptr, audio_capacity, pixel_ptr, pixel_capacity)
        {
            // Direct ByteBuffer capacity is in bytes; handle both aligned and unaligned bases safely.
            let sample_count = audio_cap / std::mem::size_of::<f32>();
            let fb = if (audio_p as usize) % std::mem::align_of::<f32>() == 0 {
                let samples = std::slice::from_raw_parts(audio_p as *const f32, sample_count);
                engine.render_frame_f32(samples, channels as usize)
            } else {
                let raw_bytes = std::slice::from_raw_parts(audio_p, sample_count * 4);
                let aligned: Vec<f32> = raw_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                engine.render_frame_f32(&aligned, channels as usize)
            };
            let fb_bytes = fb.as_raw_bytes();

            // Clamp copy length to destination buffer capacity to avoid out-of-bounds writes.
            let copy_len = fb_bytes.len().min(pix_cap);
            let dest = std::slice::from_raw_parts_mut(pix_p, copy_len);
            dest.copy_from_slice(&fb_bytes[..copy_len]);
        }
    }
}

/// Switches the active visualization scene for `handle`:
/// `0` = `NeonHighway`, `1` = `CyberTentacles`, `2` = `MysticIFS`, `_` = `Hyperspace`.
///
/// # Safety
///
/// `handle` must be `0` or a valid, exclusively-borrowed [`GoomEngine`] handle.
#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeSetScene(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    scene_id: jint,
) {
    if let Some(engine) = (handle as *mut GoomEngine).as_mut() {
        let scene = match scene_id {
            0 => SceneMode::NeonHighway,
            1 => SceneMode::CyberTentacles,
            2 => SceneMode::MysticIFS,
            _ => SceneMode::Hyperspace,
        };
        engine.set_scene(scene);
    }
}
