//! Desktop visualizer application for `goom-core`.
//!
//! Creates a `winit` window backed by a `pixels` GPU surface texture and drives
//! [`GoomEngine`] from either live/synthetic audio ([`audio_capture::AudioReceiver`])
//! or decoded local audio files ([`audio_file::AudioFilePlayer`]).

/// Live CPAL microphone capture and synthetic beat generator.
mod audio_capture;
/// Symphonia-based audio file decoder and external playback wrapper.
mod audio_file;

use audio_capture::AudioReceiver;
use audio_file::AudioFilePlayer;
use goom_core::{GoomEngine, SceneMode};
use pixels::{Pixels, SurfaceTexture};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, Event, KeyEvent, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::WindowBuilder;

/// Internal virtual framebuffer width rendered by [`GoomEngine`] (16:9).
const VIRTUAL_WIDTH: u32 = 640;
/// Internal virtual framebuffer height rendered by [`GoomEngine`] (16:9).
const VIRTUAL_HEIGHT: u32 = 360;

/// Active audio input source feeding PCM samples to the visualizer.
enum AudioSource {
    /// Live CPAL capture or pure-Rust synthetic 128 BPM beat generator, plus optional
    /// type-erased `cpal::Stream` kept alive for the duration of live capture.
    Synthetic(
        AudioReceiver,
        #[allow(dead_code)] Option<Box<dyn std::any::Any>>,
    ),
    /// Decoded audio file player with seek/pause/loop controls.
    File(AudioFilePlayer),
}

/// Opens a native file dialog (via `rfd`, falling back to `zenity` on Linux)
/// to let the user pick an audio file.
fn pick_audio_file() -> Option<PathBuf> {
    // Try RFD first
    if let Some(path) = rfd::FileDialog::new()
        .set_title("Select Audio File for Goom Visualizer")
        .add_filter(
            "Audio Files (*.mp3, *.wav, *.ogg, *.flac, *.m4a, *.aac)",
            &["mp3", "wav", "ogg", "flac", "m4a", "aac", "opus"],
        )
        .pick_file()
    {
        return Some(path);
    }

    // Fallback to Zenity if available on Linux
    if let Ok(output) = std::process::Command::new("zenity")
        .arg("--file-selection")
        .arg("--title=Select Audio File for Goom Visualizer")
        .arg("--file-filter=Audio Files | *.mp3 *.wav *.ogg *.flac *.m4a *.aac *.opus")
        .output()
    {
        if output.status.success() {
            let path_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path_str.is_empty() {
                return Some(PathBuf::from(path_str));
            }
        }
    }

    None
}

/// Formats a non-negative duration in seconds as `MM:SS` for the window title bar.
fn format_time(seconds: f32) -> String {
    if seconds.is_nan() || seconds < 0.0 {
        return "00:00".to_string();
    }
    let s = seconds as u64;
    let m = s / 60;
    let rem_s = s % 60;
    format!("{:02}:{:02}", m, rem_s)
}

/// Application entry point: parses CLI flags, initializes the window, audio source,
/// [`GoomEngine`], and `pixels` surface, then runs the `winit` render/event loop.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let force_demo = args.iter().any(|arg| arg == "--demo" || arg == "-d");

    // Look for explicit --file argument or positional audio file argument
    let mut initial_file: Option<PathBuf> = None;
    for (i, arg) in args.iter().enumerate().skip(1) {
        if arg == "--file" || arg == "-f" {
            if let Some(next) = args.get(i + 1) {
                initial_file = Some(PathBuf::from(next));
                break;
            }
        } else if !arg.starts_with('-') && Path::new(arg).exists() {
            initial_file = Some(PathBuf::from(arg));
            break;
        }
    }

    let event_loop = EventLoop::new()?;
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("Goom Visualizer (Rust Modernized)")
            .with_inner_size(LogicalSize::new(960.0, 540.0))
            .with_min_inner_size(LogicalSize::new(320.0, 180.0))
            .build(&event_loop)?,
    );

    let mut audio_source: AudioSource = if let Some(ref path) = initial_file {
        match AudioFilePlayer::load(path) {
            Ok(player) => {
                println!("📂 Loaded initial audio file: {}", player.file_name());
                AudioSource::File(player)
            }
            Err(e) => {
                eprintln!("⚠️  Could not load audio file '{}': {}. Falling back to Demo mode.", path.display(), e);
                let (receiver, stream) = AudioReceiver::new(true);
                AudioSource::Synthetic(
                    receiver,
                    stream.map(|s| Box::new(s) as Box<dyn std::any::Any>),
                )
            }
        }
    } else {
        let (receiver, stream) = AudioReceiver::new(force_demo);
        AudioSource::Synthetic(
            receiver,
            stream.map(|s| Box::new(s) as Box<dyn std::any::Any>),
        )
    };

    let mut engine = GoomEngine::new(VIRTUAL_WIDTH as usize, VIRTUAL_HEIGHT as usize, 44100.0);

    let mut pixels = {
        let window_size = window.inner_size();
        let surface_texture =
            SurfaceTexture::new(window_size.width, window_size.height, window.clone());
        Pixels::new(VIRTUAL_WIDTH, VIRTUAL_HEIGHT, surface_texture)?
    };

    println!("\n╔════════════════════════════════════════════════════════════╗");
    println!("║             GOOM RUST DESKTOP VISUALIZER                   ║");
    println!("╠════════════════════════════════════════════════════════════╣");
    println!("║  [O]         : Open / Upload Audio File (File Picker)       ║");
    println!("║  [Drag&Drop] : Drop any Audio File directly into window     ║");
    println!("║  [P]         : Play / Pause File Playback                   ║");
    println!("║  [R]         : Restart Song from Beginning                  ║");
    println!("║  [L]         : Toggle Loop (On / Off)                       ║");
    println!("║  [← / →]     : Seek -5s / +5s                               ║");
    println!("║  [D]         : Switch to Demo / Synthetic Beat Mode         ║");
    println!("║  [Space]     : Cycle through Scene Archetypes               ║");
    println!("║  [Tab]       : Toggle Bottom Spectrum Bars                  ║");
    println!("║  [Esc / Q]   : Quit                                         ║");
    println!("╚════════════════════════════════════════════════════════════╝\n");

    let mut audio_buffer = [0.0f32; 1024];
    let mut last_title_update = Instant::now();
    let mut frame_count = 0;

    event_loop.run(move |event, elwt| {
        elwt.set_control_flow(ControlFlow::Poll);

        match event {
            Event::WindowEvent { event, .. } => match event {
                WindowEvent::CloseRequested => elwt.exit(),

                WindowEvent::Resized(size) => {
                    if size.width > 0 && size.height > 0 {
                        if let Err(err) = pixels.resize_surface(size.width, size.height) {
                            eprintln!("pixels.resize_surface error: {}", err);
                            elwt.exit();
                        }
                    }
                }

                // Drag and Drop Audio File uploading support
                WindowEvent::DroppedFile(path) => {
                    println!("📂 File dropped into window: {}", path.display());
                    match AudioFilePlayer::load(&path) {
                        Ok(player) => {
                            println!("🎶 Successfully loaded and playing: {}", player.file_name());
                            audio_source = AudioSource::File(player);
                        }
                        Err(e) => {
                            eprintln!("❌ Failed to decode dropped audio file: {}", e);
                        }
                    }
                }

                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            logical_key,
                            state: ElementState::Pressed,
                            ..
                        },
                    ..
                } => match logical_key {
                    Key::Named(NamedKey::Escape) => elwt.exit(),
                    Key::Character(ref ch) if ch == "q" || ch == "Q" => elwt.exit(),

                    // Open / Upload Audio File Picker
                    Key::Character(ref ch) if ch == "o" || ch == "O" => {
                        println!("📂 Opening file chooser dialog...");
                        if let Some(path) = pick_audio_file() {
                            match AudioFilePlayer::load(&path) {
                                Ok(player) => {
                                    println!("🎶 Loaded file: {}", player.file_name());
                                    audio_source = AudioSource::File(player);
                                }
                                Err(e) => {
                                    eprintln!("❌ Error loading file '{}': {}", path.display(), e);
                                }
                            }
                        }
                    }

                    // Play / Pause
                    Key::Character(ref ch) if ch == "p" || ch == "P" => {
                        if let AudioSource::File(ref mut player) = audio_source {
                            player.toggle_pause();
                            let state = if player.is_paused() { "Paused" } else { "Playing" };
                            println!("Audio Playback: {}", state);
                        }
                    }

                    // Restart
                    Key::Character(ref ch) if ch == "r" || ch == "R" => {
                        if let AudioSource::File(ref mut player) = audio_source {
                            player.restart();
                            println!("Restarted track: {}", player.file_name());
                        }
                    }

                    // Loop Toggle
                    Key::Character(ref ch) if ch == "l" || ch == "L" => {
                        if let AudioSource::File(ref mut player) = audio_source {
                            let looping = player.toggle_loop();
                            println!("Looping: {}", if looping { "ON" } else { "OFF" });
                        }
                    }

                    // Seek Backward 5s
                    Key::Named(NamedKey::ArrowLeft) => {
                        if let AudioSource::File(ref mut player) = audio_source {
                            player.seek_relative(-5.0);
                            println!("Seek: {}", format_time(player.current_time_secs()));
                        }
                    }

                    // Seek Forward 5s
                    Key::Named(NamedKey::ArrowRight) => {
                        if let AudioSource::File(ref mut player) = audio_source {
                            player.seek_relative(5.0);
                            println!("Seek: {}", format_time(player.current_time_secs()));
                        }
                    }

                    // Switch back to Demo / Synthetic Mode
                    Key::Character(ref ch) if ch == "d" || ch == "D" => {
                        println!("🎵 Switching to Demo Mode (Synthetic Beat Generator)");
                        let (receiver, stream) = AudioReceiver::new(true);
                        audio_source = AudioSource::Synthetic(
                            receiver,
                            stream.map(|s| Box::new(s) as Box<dyn std::any::Any>),
                        );
                    }

                    // Scene Archetype Cycle
                    Key::Named(NamedKey::Space) => {
                        let next_scene = match engine.current_scene() {
                            SceneMode::NeonHighway => SceneMode::CyberTentacles,
                            SceneMode::CyberTentacles => SceneMode::MysticIFS,
                            SceneMode::MysticIFS => SceneMode::Hyperspace,
                            SceneMode::Hyperspace => SceneMode::NeonHighway,
                        };
                        println!("Switching Scene: {:?}", next_scene);
                        engine.set_scene(next_scene);
                    }

                    // Spectrum Bars Toggle
                    Key::Named(NamedKey::Tab) => {
                        engine.show_spectrum_bars = !engine.show_spectrum_bars;
                        println!("Spectrum Bars: {}", engine.show_spectrum_bars);
                    }

                    _ => {}
                },

                WindowEvent::RedrawRequested => {
                    // 1. Fetch latest audio samples from active audio source
                    match audio_source {
                        AudioSource::Synthetic(ref mut receiver, _) => {
                            receiver.read_samples(&mut audio_buffer);
                        }
                        AudioSource::File(ref mut player) => {
                            player.read_samples(&mut audio_buffer);
                        }
                    }

                    // 2. Render Goom Frame
                    let fb = engine.render_frame_f32(&audio_buffer, 2);

                    // 3. Upload to Pixel Surface
                    pixels.frame_mut().copy_from_slice(fb.as_raw_bytes());

                    if let Err(err) = pixels.render() {
                        eprintln!("pixels.render error: {}", err);
                        elwt.exit();
                        return;
                    }

                    frame_count += 1;
                    if last_title_update.elapsed().as_secs() >= 1 {
                        let scene = engine.current_scene();
                        let vol = (engine.metrics().volume * 100.0) as u32;

                        let title = match audio_source {
                            AudioSource::Synthetic(_, _) => format!(
                                "Goom Visualizer - [{:?}] [Synthetic Beat] Vol: {}% ({} FPS)",
                                scene, vol, frame_count
                            ),
                            AudioSource::File(ref player) => {
                                let status_icon = if player.is_paused() { "⏸" } else { "▶" };
                                let loop_tag = if player.is_looping() { " 🔁" } else { "" };
                                format!(
                                    "Goom Visualizer - [{:?}] {} [{}] {}/{}{} Vol: {}% ({} FPS)",
                                    scene,
                                    status_icon,
                                    player.file_name(),
                                    format_time(player.current_time_secs()),
                                    format_time(player.duration_secs()),
                                    loop_tag,
                                    vol,
                                    frame_count
                                )
                            }
                        };

                        window.set_title(&title);
                        frame_count = 0;
                        last_title_update = Instant::now();
                    }

                    window.request_redraw();
                }
                _ => {}
            },
            Event::AboutToWait => {
                window.request_redraw();
            }
            _ => {}
        }
    })?;

    Ok(())
}
