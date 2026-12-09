//! Live audio input capture (`cpal`) and pure-Rust synthetic beat generation.
//!
//! Provides [`AudioReceiver`], which either streams microphone/system audio
//! over a bounded `crossbeam_channel` (when the `live-audio` feature is enabled)
//! or synthesizes a 128 BPM dance track as a zero-dependency demo fallback.

#[cfg(feature = "live-audio")]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
#[cfg(feature = "live-audio")]
use crossbeam_channel::{bounded, Receiver, Sender};
use std::f32::consts::PI;

/// Receives interleaved stereo `f32` PCM samples from either a live `cpal`
/// audio input stream or the built-in synthetic beat generator.
pub struct AudioReceiver {
    /// Bounded channel receiving audio buffers from the `cpal` input callback.
    #[cfg(feature = "live-audio")]
    receiver: Receiver<Vec<f32>>,
    /// Accumulated playback clock (in seconds) for synthetic waveform generation.
    synthetic_time: f32,
    /// When `true`, `read_samples` synthesizes demo audio instead of polling `receiver`.
    demo_mode: bool,
}

impl AudioReceiver {
    /// Initializes audio capture. If live audio is disabled, unavailable, or `force_demo`
    /// is `true`, falls back to the pure-Rust synthetic music generator.
    ///
    /// When live capture succeeds, the returned `Option<cpal::Stream>` must be kept
    /// alive by the caller for as long as audio capture should remain active.
    #[cfg(feature = "live-audio")]
    pub fn new(force_demo: bool) -> (Self, Option<cpal::Stream>) {
        if force_demo {
            println!("🎵 Starting in Demo Mode (Synthetic Beat Generator)");
            return (
                Self {
                    receiver: bounded(1).1,
                    synthetic_time: 0.0,
                    demo_mode: true,
                },
                None,
            );
        }

        match Self::setup_cpal_input() {
            Ok((rx, stream)) => {
                println!("🎤 Live Microphone / System Audio capture started successfully!");
                (
                    Self {
                        receiver: rx,
                        synthetic_time: 0.0,
                        demo_mode: false,
                    },
                    Some(stream),
                )
            }
            Err(e) => {
                println!(
                    "⚠️  Could not initialize audio input device ({}). Falling back to Demo Mode.",
                    e
                );
                (
                    Self {
                        receiver: bounded(1).1,
                        synthetic_time: 0.0,
                        demo_mode: true,
                    },
                    None,
                )
            }
        }
    }

    /// Initializes [`AudioReceiver`] in synthetic demo mode when the `live-audio`
    /// feature is disabled at compile time.
    #[cfg(not(feature = "live-audio"))]
    pub fn new(_force_demo: bool) -> (Self, Option<()>) {
        println!("🎵 Starting in High-Energy Synthetic Beat Generator Mode (Zero C-dependencies)");
        (
            Self {
                synthetic_time: 0.0,
                demo_mode: true,
            },
            None,
        )
    }

    /// Opens the default `cpal` input device and spawns a non-blocking audio callback
    /// that forwards `f32` or normalized `i16` sample buffers into a bounded channel.
    #[cfg(feature = "live-audio")]
    fn setup_cpal_input() -> Result<(Receiver<Vec<f32>>, cpal::Stream), String> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| "No default audio input device found".to_string())?;

        let config = device
            .default_input_config()
            .map_err(|e| format!("Failed to get default input config: {}", e))?;

        let (tx, rx): (Sender<Vec<f32>>, Receiver<Vec<f32>>) = bounded(32);

        let err_fn = |err| eprintln!("Audio stream error: {}", err);

        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => device
                .build_input_stream(
                    &config.into(),
                    move |data: &[f32], _| {
                        let _ = tx.try_send(data.to_vec());
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| e.to_string())?,
            cpal::SampleFormat::I16 => device
                .build_input_stream(
                    &config.into(),
                    move |data: &[i16], _| {
                        let float_data: Vec<f32> =
                            data.iter().map(|&s| s as f32 / 32768.0).collect();
                        let _ = tx.try_send(float_data);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| e.to_string())?,
            _ => return Err("Unsupported sample format".to_string()),
        };

        stream.play().map_err(|e| e.to_string())?;
        Ok((rx, stream))
    }

    /// Reads the latest audio samples into `out` (stereo interleaved: 512 frames = 1024 floats).
    ///
    /// In live mode, drains queued buffers to keep only the most recent chunk (avoiding
    /// latency buildup) and smoothly decays `out` if no new samples arrived.
    pub fn read_samples(&mut self, out: &mut [f32; 1024]) {
        if self.demo_mode {
            self.generate_synthetic_music(out);
        } else {
            #[cfg(feature = "live-audio")]
            {
                let mut latest = None;
                while let Ok(data) = self.receiver.try_recv() {
                    latest = Some(data);
                }

                if let Some(data) = latest {
                    let count = data.len().min(out.len());
                    out[..count].copy_from_slice(&data[..count]);
                    if count < out.len() {
                        out[count..].fill(0.0);
                    }
                } else {
                    for val in out.iter_mut() {
                        *val *= 0.8;
                    }
                }
            }
        }
    }

    /// Generates high-energy 128 BPM synthetic dance beats with kick drops,
    /// cycling sub-bass notes, and off-beat hi-hats.
    fn generate_synthetic_music(&mut self, out: &mut [f32; 1024]) {
        let sample_rate = 44100.0f32;
        let dt = 1.0 / sample_rate;

        // 128 BPM = ~2.13 beats per second
        let beat_period = 60.0 / 128.0;

        for i in 0..512 {
            let t = self.synthetic_time;
            self.synthetic_time += dt;

            let beat_phase = (t % beat_period) / beat_period;

            // Kick drum: rapid pitch drop from ~155Hz to 45Hz with exponential decay
            let kick_env = (-beat_phase * 12.0).exp();
            let kick_freq = 45.0 + 110.0 * kick_env;
            let kick = (2.0 * PI * kick_freq * t).sin() * kick_env * 0.95;

            // Bassline (4-bar cycling sub-bass: A1, C2, D2, G1)
            let bass_freq = match ((t / (beat_period * 4.0)) as usize) % 4 {
                0 => 55.0, // A1
                1 => 65.4, // C2
                2 => 73.4, // D2
                _ => 49.0, // G1
            };
            let bass = (2.0 * PI * bass_freq * t).sin() * 0.45;

            // Hi-hats: high-frequency modulated bursts on off-beats
            let offbeat_phase = ((t + beat_period * 0.5) % beat_period) / beat_period;
            let hihat_env = (-offbeat_phase * 30.0).exp();
            let hihat = ((t * 88200.0).sin() * (t * 44100.0).cos()) * hihat_env * 0.25;

            let sample = (kick + bass + hihat).clamp(-1.0, 1.0);

            // Stereo interleaved (slight right-channel attenuation for stereo width)
            out[i * 2] = sample;
            out[i * 2 + 1] = sample * 0.95;
        }
    }
}
