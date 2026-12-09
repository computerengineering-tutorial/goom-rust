//! In-memory audio file decoder and playback controller for `goom-desktop`.
//!
//! Uses `symphonia` to decode common audio formats (MP3, WAV, FLAC, OGG, AAC, M4A)
//! into interleaved stereo `f32` PCM samples, advances the visualizer window in
//! real time, and optionally spawns an external system audio player (`pw-play`,
//! `paplay`, `ffplay`, or `aplay`) for audible playback.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Decoded audio file player with wall-clock-synchronized sample windowing
/// and optional external speaker output.
pub struct AudioFilePlayer {
    /// Interleaved stereo `f32` samples: `[L, R, L, R, ...]`.
    samples: Vec<f32>,
    /// Decoded track sample rate in Hz (defaults to 44100 if unspecified by container).
    sample_rate: u32,
    /// Filesystem path of the loaded audio file (passed to external player processes).
    file_path: PathBuf,
    /// Display filename extracted from `file_path`.
    file_name: String,
    /// Total track duration in seconds.
    duration_secs: f32,

    /// Current stereo frame index (`0 .. samples.len() / 2`).
    current_frame: usize,
    /// Whether playback is currently paused.
    is_paused: bool,
    /// Whether playback automatically loops when reaching the end of the track.
    is_looping: bool,
    /// Timestamp of the last `read_samples`, `seek_relative`, `restart`, or unpause call.
    last_update: Instant,

    /// Optional external audio output child process (`pw-play` / `paplay` / `ffplay` / `aplay`).
    playback_proc: Option<Child>,
}

impl AudioFilePlayer {
    /// Loads and decodes an audio file (MP3, WAV, FLAC, OGG, AAC, etc.) into memory
    /// and starts background system audio playback if a supported player is available.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "Unknown".to_string());

        let mss = MediaSourceStream::new(Box::new(file), Default::default());

        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }

        let format_opts = FormatOptions::default();
        let metadata_opts = MetadataOptions::default();
        let probed = symphonia::default::get_probe().format(&hint, mss, &format_opts, &metadata_opts)?;
        let mut format = probed.format;

        let track = format
            .default_track()
            .ok_or_else(|| "No default audio track found in file".to_string())?;

        let track_id = track.id;
        let sample_rate = track.codec_params.sample_rate.unwrap_or(44100);

        let decoder_opts = DecoderOptions::default();
        let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &decoder_opts)?;

        let mut interleaved_stereo = Vec::new();
        let mut sample_buf: Option<SampleBuffer<f32>> = None;

        while let Ok(packet) = format.next_packet() {
            if packet.track_id() != track_id {
                continue;
            }

            match decoder.decode(&packet) {
                Ok(decoded) => {
                    let spec = *decoded.spec();
                    let num_channels = spec.channels.count();

                    if sample_buf.is_none() {
                        sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
                    }

                    if let Some(ref mut buf) = sample_buf {
                        buf.copy_interleaved_ref(decoded);
                        let samples = buf.samples();

                        if num_channels == 1 {
                            // Mono -> Stereo
                            for &s in samples {
                                interleaved_stereo.push(s);
                                interleaved_stereo.push(s);
                            }
                        } else if num_channels == 2 {
                            // Stereo
                            interleaved_stereo.extend_from_slice(samples);
                        } else {
                            // Downmix multi-channel to stereo (take first two channels)
                            for chunk in samples.chunks(num_channels) {
                                let l = chunk[0];
                                let r = if chunk.len() > 1 { chunk[1] } else { chunk[0] };
                                interleaved_stereo.push(l);
                                interleaved_stereo.push(r);
                            }
                        }
                    }
                }
                Err(symphonia::core::errors::Error::DecodeError(_)) => {
                    // Skip corrupt frames and continue
                    continue;
                }
                Err(e) => {
                    // Fatal error or end of stream
                    eprintln!("Audio decode completed or stopped: {}", e);
                    break;
                }
            }
        }

        if interleaved_stereo.is_empty() {
            return Err("Decoded audio file produced 0 samples".into());
        }

        let total_frames = interleaved_stereo.len() / 2;
        let duration_secs = total_frames as f32 / sample_rate as f32;

        let mut player = Self {
            samples: interleaved_stereo,
            sample_rate,
            file_path: path.to_path_buf(),
            file_name,
            duration_secs,
            current_frame: 0,
            is_paused: false,
            is_looping: true,
            last_update: Instant::now(),
            playback_proc: None,
        };

        player.start_audio_output();

        Ok(player)
    }

    /// Tries to spawn a background system audio player (`pw-play`, `paplay`, `ffplay`,
    /// or `aplay` for `.wav`) so the user can hear the track while visualizing.
    fn start_audio_output(&mut self) {
        self.start_audio_output_at(0.0);
    }

    /// Spawns a best-effort external audio playback process starting at `start_secs`.
    ///
    /// When `start_secs > 0.05`, prefers `ffplay -ss` so unpausing and seeking stay
    /// synchronized with the decoded PCM cursor.
    fn start_audio_output_at(&mut self, start_secs: f32) {
        self.stop_audio_output();

        if start_secs > 0.05 {
            if let Ok(child) = Command::new("ffplay")
                .args([
                    "-nodisp",
                    "-autoexit",
                    "-loglevel",
                    "quiet",
                    "-ss",
                    &format!("{:.3}", start_secs),
                ])
                .arg(&self.file_path)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                self.playback_proc = Some(child);
                return;
            }
        }

        // Priority 1: pw-play (PipeWire)
        if let Ok(child) = Command::new("pw-play")
            .arg(&self.file_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            self.playback_proc = Some(child);
            return;
        }

        // Priority 2: paplay (PulseAudio)
        if let Ok(child) = Command::new("paplay")
            .arg(&self.file_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            self.playback_proc = Some(child);
            return;
        }

        // Priority 3: ffplay
        if let Ok(child) = Command::new("ffplay")
            .args(["-nodisp", "-autoexit", "-loglevel", "quiet"])
            .arg(&self.file_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            self.playback_proc = Some(child);
            return;
        }

        // Priority 4: aplay (for wav files)
        if let Some(ext) = self.file_path.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("wav") {
                if let Ok(child) = Command::new("aplay")
                    .arg("-q")
                    .arg(&self.file_path)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    self.playback_proc = Some(child);
                }
            }
        }
    }

    /// Terminates and reaps any active external audio playback child process.
    fn stop_audio_output(&mut self) {
        if let Some(mut child) = self.playback_proc.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Toggles between paused and playing states, stopping or resuming external audio output.
    pub fn toggle_pause(&mut self) {
        self.is_paused = !self.is_paused;
        if self.is_paused {
            self.stop_audio_output();
        } else {
            self.last_update = Instant::now();
            self.start_audio_output_at(self.current_time_secs());
        }
    }

    /// Returns `true` if playback is currently paused.
    pub fn is_paused(&self) -> bool {
        self.is_paused
    }

    /// Toggles track looping and returns the new loop state.
    pub fn toggle_loop(&mut self) -> bool {
        self.is_looping = !self.is_looping;
        self.is_looping
    }

    /// Returns `true` if track looping is enabled.
    pub fn is_looping(&self) -> bool {
        self.is_looping
    }

    /// Resets playback position to frame `0` and restarts external audio output if unpaused.
    pub fn restart(&mut self) {
        self.current_frame = 0;
        self.last_update = Instant::now();
        if !self.is_paused {
            self.start_audio_output();
        }
    }

    /// Seeks relative to the current position by `delta_secs` seconds (clamped to track bounds).
    pub fn seek_relative(&mut self, delta_secs: f32) {
        let delta_frames = (delta_secs * self.sample_rate as f32) as i64;
        let total_frames = (self.samples.len() / 2) as i64;
        let new_frame = (self.current_frame as i64 + delta_frames).clamp(0, total_frames.saturating_sub(1));
        self.current_frame = new_frame as usize;
        self.last_update = Instant::now();
        if !self.is_paused {
            self.start_audio_output_at(self.current_time_secs());
        }
    }

    /// Returns the display filename of the loaded track.
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Returns the total track duration in seconds.
    pub fn duration_secs(&self) -> f32 {
        self.duration_secs
    }

    /// Returns the current playback position in seconds.
    pub fn current_time_secs(&self) -> f32 {
        self.current_frame as f32 / self.sample_rate as f32
    }

    /// Returns the decoded audio sample rate in Hz.
    #[allow(dead_code)]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Reads the next 1024 interleaved stereo samples (512 stereo frames) for the visualizer.
    ///
    /// Advances `current_frame` according to wall-clock time elapsed since the previous call,
    /// handles looping or end-of-track pause, and fades `out` smoothly when paused.
    pub fn read_samples(&mut self, out: &mut [f32; 1024]) {
        let total_frames = self.samples.len() / 2;

        if self.is_paused || total_frames == 0 {
            for val in out.iter_mut() {
                *val *= 0.85; // smooth fade out
            }
            return;
        }

        // Calculate time elapsed since last read to advance frame accurately
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_update).as_secs_f32();
        self.last_update = now;

        // Advance frames based on actual elapsed time (e.g. ~60 FPS = ~16.6ms -> ~735 frames @ 44.1kHz)
        let frames_to_advance = (elapsed * self.sample_rate as f32) as usize;
        self.current_frame += frames_to_advance;

        if self.current_frame >= total_frames {
            if self.is_looping {
                self.current_frame %= total_frames;
                self.start_audio_output();
            } else {
                self.current_frame = total_frames;
                self.is_paused = true;
                self.stop_audio_output();
                out.fill(0.0);
                return;
            }
        }

        let start_sample = self.current_frame * 2;
        let needed_samples = out.len();

        for i in 0..needed_samples {
            let idx = start_sample + i;
            if idx < self.samples.len() {
                out[i] = self.samples[idx];
            } else if self.is_looping && !self.samples.is_empty() {
                out[i] = self.samples[idx % self.samples.len()];
            } else {
                out[i] = 0.0;
            }
        }
    }
}

impl Drop for AudioFilePlayer {
    /// Ensures any spawned external audio player process is terminated when dropped.
    fn drop(&mut self) {
        self.stop_audio_output();
    }
}

/// Unit tests for WAV decoding, playback state, pause/seek, and looping.
#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies WAV loading, sample energy, pause, seek, and restart when `test_beat.wav` exists.
    #[test]
    fn test_load_and_read_wav() {
        // Look in current dir or repo root
        let candidates = ["test_beat.wav", "../../test_beat.wav"];
        let test_path = candidates.iter().map(Path::new).find(|p| p.exists());

        if let Some(path) = test_path {
            let mut player = AudioFilePlayer::load(path).expect("Failed to load test wav");
            assert!(player.duration_secs() >= 4.9);
            assert_eq!(player.sample_rate(), 44100);
            assert!(!player.is_paused());

            let mut buf = [0.0f32; 1024];
            player.read_samples(&mut buf);

            let energy: f32 = buf.iter().map(|s| s * s).sum();
            assert!(energy > 0.0, "Audio energy should be non-zero");

            // Test pause
            player.toggle_pause();
            assert!(player.is_paused());

            // Test seek
            player.seek_relative(2.0);
            assert!(player.current_time_secs() >= 1.9);

            // Test restart
            player.restart();
            assert_eq!(player.current_time_secs(), 0.0);
        }
    }
}

