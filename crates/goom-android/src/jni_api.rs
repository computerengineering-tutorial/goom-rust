use goom_core::{GoomEngine, SceneMode};
use jni::objects::{JByteBuffer, JClass};
use jni::sys::{jint, jlong};
use jni::JNIEnv;

#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeCreate(
    _env: JNIEnv,
    _class: JClass,
    width: jint,
    height: jint,
    sample_rate: f32,
) -> jlong {
    let engine = Box::new(GoomEngine::new(
        width as usize,
        height as usize,
        sample_rate,
    ));
    Box::into_raw(engine) as jlong
}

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

#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeResize(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    width: jint,
    height: jint,
) {
    if let Some(engine) = (handle as *mut GoomEngine).as_mut() {
        engine.resize(width as usize, height as usize);
    }
}

#[no_mangle]
pub unsafe extern "C" fn Java_org_goom_GoomEngine_nativeRenderDirect(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    audio_direct_buffer: JByteBuffer,
    channels: jint,
    pixel_direct_buffer: JByteBuffer,
) {
    if let Some(engine) = (handle as *mut GoomEngine).as_mut() {
        let audio_ptr = env.get_direct_buffer_address(&audio_direct_buffer);
        let audio_capacity = env.get_direct_buffer_capacity(&audio_direct_buffer);
        let pixel_ptr = env.get_direct_buffer_address(&pixel_direct_buffer);
        let pixel_capacity = env.get_direct_buffer_capacity(&pixel_direct_buffer);

        if let (Ok(audio_p), Ok(audio_cap), Ok(pix_p), Ok(pix_cap)) =
            (audio_ptr, audio_capacity, pixel_ptr, pixel_capacity)
        {
            let sample_count = audio_cap / std::mem::size_of::<f32>();
            let samples = std::slice::from_raw_parts(audio_p as *const f32, sample_count);

            let fb = engine.render_frame_f32(samples, channels as usize);
            let fb_bytes = fb.as_raw_bytes();

            let copy_len = fb_bytes.len().min(pix_cap);
            let dest = std::slice::from_raw_parts_mut(pix_p, copy_len);
            dest.copy_from_slice(&fb_bytes[..copy_len]);
        }
    }
}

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
