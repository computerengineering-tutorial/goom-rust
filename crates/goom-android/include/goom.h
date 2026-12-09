#ifndef GOOM_H
#define GOOM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GoomEngine GoomEngine;

/**
 * Creates a new GoomEngine instance.
 * @param width Virtual framebuffer width (e.g. 640).
 * @param height Virtual framebuffer height (e.g. 360).
 * @param sample_rate Audio sample rate (e.g. 44100.0f).
 */
GoomEngine* goom_android_create(uint32_t width, uint32_t height, float sample_rate);

/**
 * Frees a GoomEngine instance.
 */
void goom_android_destroy(GoomEngine* engine);

/**
 * Resizes the internal framebuffer and visual systems.
 */
void goom_android_resize(GoomEngine* engine, uint32_t width, uint32_t height);

/**
 * Renders one frame from float PCM audio (normalized -1.0f to 1.0f).
 * Copies width * height * 4 RGBA bytes into out_pixels.
 */
void goom_android_render_f32(
    GoomEngine* engine,
    const float* samples,
    size_t sample_count,
    size_t channels,
    uint8_t* out_pixels
);

/**
 * Returns a direct read-only pointer to the internal RGBA framebuffer.
 */
const uint8_t* goom_android_get_buffer_ptr(const GoomEngine* engine);

/**
 * Manually sets the active scene:
 * 0 = NeonHighway, 1 = CyberTentacles, 2 = MysticIFS, 3 = Hyperspace
 */
void goom_android_set_scene(GoomEngine* engine, uint8_t scene_id);

#ifdef __cplusplus
}
#endif

#endif // GOOM_H

