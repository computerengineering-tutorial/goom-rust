package org.goom;

import java.nio.ByteBuffer;

/**
 * Lightweight JNI wrapper around {@code libgoom_android.so}.
 */
public final class GoomEngine implements AutoCloseable {
    static {
        System.loadLibrary("goom_android");
    }

    public static final int SCENE_NEON_HIGHWAY = 0;
    public static final int SCENE_CYBER_TENTACLES = 1;
    public static final int SCENE_MYSTIC_IFS = 2;
    public static final int SCENE_HYPERSPACE = 3;

    private long handle;

    public GoomEngine(int width, int height, float sampleRate) {
        if (width <= 0 || height <= 0) {
            throw new IllegalArgumentException("width and height must be positive");
        }
        this.handle = nativeCreate(width, height, sampleRate);
        if (this.handle == 0L) {
            throw new IllegalStateException("nativeCreate failed");
        }
    }

    public void resize(int width, int height) {
        if (handle != 0L && width > 0 && height > 0) {
            nativeResize(handle, width, height);
        }
    }

    public void renderDirect(ByteBuffer audioDirectBuffer, int channels, ByteBuffer pixelDirectBuffer) {
        if (handle != 0L) {
            nativeRenderDirect(handle, audioDirectBuffer, channels, pixelDirectBuffer);
        }
    }

    public void setScene(int sceneId) {
        if (handle != 0L) {
            nativeSetScene(handle, sceneId);
        }
    }

    @Override
    public void close() {
        if (handle != 0L) {
            nativeDestroy(handle);
            handle = 0L;
        }
    }

    private static native long nativeCreate(int width, int height, float sampleRate);
    private static native void nativeDestroy(long handle);
    private static native void nativeResize(long handle, int width, int height);
    private static native void nativeRenderDirect(
            long handle,
            ByteBuffer audioDirectBuffer,
            int channels,
            ByteBuffer pixelDirectBuffer);
    private static native void nativeSetScene(long handle, int sceneId);
}
