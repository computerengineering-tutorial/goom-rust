package org.goom.example;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Rect;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.view.MotionEvent;
import android.view.SurfaceHolder;
import android.view.SurfaceView;

import org.goom.GoomEngine;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/**
 * Minimal Android Activity rendering GoomEngine onto a SurfaceView.
 * Uses microphone PCM if RECORD_AUDIO is granted, otherwise synthetic beat PCM.
 * Tap anywhere on the screen to cycle visualization scenes.
 */
public final class MainActivity extends Activity implements SurfaceHolder.Callback {
    private static final int VIS_WIDTH = 480;
    private static final int VIS_HEIGHT = 270;
    private static final int SAMPLE_RATE = 44100;
    private static final int SAMPLES_PER_CH = 512;

    private SurfaceView surfaceView;
    private volatile boolean running = false;
    private Thread renderThread;
    private volatile int sceneIndex = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        surfaceView = new SurfaceView(this);
        surfaceView.getHolder().addCallback(this);
        surfaceView.setOnTouchListener((v, event) -> {
            if (event.getAction() == MotionEvent.ACTION_DOWN) {
                sceneIndex = (sceneIndex + 1) % 4;
                return true;
            }
            return false;
        });
        setContentView(surfaceView);
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        running = true;
        renderThread = new Thread(() -> runVisualizer(holder), "GoomRenderThread");
        renderThread.start();
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        // Scaled in Canvas.drawBitmap
    }

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        running = false;
        if (renderThread != null) {
            try {
                renderThread.join(1000);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            renderThread = null;
        }
    }

    private void runVisualizer(SurfaceHolder holder) {
        ByteBuffer audioBytes = ByteBuffer
                .allocateDirect(SAMPLES_PER_CH * 2 * 4)
                .order(ByteOrder.nativeOrder());
        FloatBuffer audioFloats = audioBytes.asFloatBuffer();

        ByteBuffer pixelBytes = ByteBuffer
                .allocateDirect(VIS_WIDTH * VIS_HEIGHT * 4)
                .order(ByteOrder.nativeOrder());
        Bitmap bitmap = Bitmap.createBitmap(VIS_WIDTH, VIS_HEIGHT, Bitmap.Config.ARGB_8888);
        Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);

        AudioRecord recorder = tryCreateAudioRecord();
        short[] micTmp = recorder != null ? new short[SAMPLES_PER_CH] : null;
        if (recorder != null) {
            recorder.startRecording();
        }

        int lastScene = -1;
        long phase = 0;

        try (GoomEngine engine = new GoomEngine(VIS_WIDTH, VIS_HEIGHT, SAMPLE_RATE)) {
            while (running) {
                int currentScene = sceneIndex;
                if (currentScene != lastScene) {
                    engine.setScene(currentScene);
                    lastScene = currentScene;
                }

                if (recorder != null && micTmp != null) {
                    int read = recorder.read(micTmp, 0, micTmp.length);
                    audioFloats.rewind();
                    for (int i = 0; i < SAMPLES_PER_CH; i++) {
                        float v = i < read ? (micTmp[i] / 32768.0f) : 0.0f;
                        audioFloats.put(v);
                        audioFloats.put(v);
                    }
                } else {
                    double beatEnv = Math.pow(Math.max(0.0, Math.sin(phase * 0.04)), 8.0);
                    audioFloats.rewind();
                    for (int i = 0; i < SAMPLES_PER_CH; i++) {
                        double t = phase + i;
                        float l = (float) (Math.sin(t * 0.015) * (0.25 + 0.7 * beatEnv));
                        float r = (float) (Math.sin(t * 0.055) * (0.20 + 0.6 * beatEnv));
                        audioFloats.put(l);
                        audioFloats.put(r);
                    }
                    phase += SAMPLES_PER_CH;
                }

                engine.renderDirect(audioBytes, 2, pixelBytes);
                pixelBytes.rewind();
                bitmap.copyPixelsFromBuffer(pixelBytes);

                Canvas canvas = holder.lockCanvas();
                if (canvas != null) {
                    try {
                        Rect dst = new Rect(0, 0, canvas.getWidth(), canvas.getHeight());
                        canvas.drawBitmap(bitmap, null, dst, paint);
                    } finally {
                        holder.unlockCanvasAndPost(canvas);
                    }
                }
            }
        } finally {
            if (recorder != null) {
                try {
                    recorder.stop();
                } catch (IllegalStateException ignored) {
                }
                recorder.release();
            }
            bitmap.recycle();
        }
    }

    private AudioRecord tryCreateAudioRecord() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return null;
        }
        int minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT);
        if (minBuf <= 0) {
            return null;
        }
        AudioRecord rec = new AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                Math.max(minBuf, SAMPLES_PER_CH * 4));
        if (rec.getState() != AudioRecord.STATE_INITIALIZED) {
            rec.release();
            return null;
        }
        return rec;
    }
}
