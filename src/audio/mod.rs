pub mod microphone;
#[cfg(target_os = "macos")]
pub mod loopback_macos;
#[cfg(target_os = "windows")]
pub mod loopback_windows;

use crossbeam_channel::Receiver;

/// Audio samples are always f32 mono at 16kHz.
pub const SAMPLE_RATE: u32 = 16000;
pub const CHUNK_DURATION: f32 = 0.5;

/// A source of audio chunks (f32 mono 16kHz).
pub trait AudioSource: Send {
    /// Start capturing and return a receiver of audio chunks.
    fn start(&mut self) -> Result<Receiver<Vec<f32>>, crate::error::AppError>;

    /// Stop capturing audio.
    fn stop(&mut self);

    /// Sample rate of the source.
    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }
}

/// Create an audio source for the given mode.
pub fn create_audio_source(
    mode: &str,
    device: Option<&str>,
) -> Result<Box<dyn AudioSource>, crate::error::AppError> {
    match mode {
        "mic" => {
            let source = microphone::MicrophoneSource::new(device)?;
            Ok(Box::new(source))
        }
        "system" => create_system_source(),
        _ => Err(crate::error::AppError::Config(format!(
            "Unknown audio mode: {mode}"
        ))),
    }
}

/// Create a system audio source (platform-specific).
fn create_system_source() -> Result<Box<dyn AudioSource>, crate::error::AppError> {
    #[cfg(target_os = "macos")]
    {
        let source = loopback_macos::MacOSLoopbackSource::new()?;
        Ok(Box::new(source))
    }
    #[cfg(target_os = "windows")]
    {
        let source = loopback_windows::WindowsLoopbackSource::new()?;
        Ok(Box::new(source))
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Err(crate::error::AppError::Config(
            "System audio capture is not supported on this platform".into(),
        ))
    }
}

/// Create dual sources for "both" mode (mic + system).
pub fn create_dual_sources(
    device: Option<&str>,
) -> Result<(Box<dyn AudioSource>, Box<dyn AudioSource>), crate::error::AppError> {
    let mic = microphone::MicrophoneSource::new(device)?;
    let system = create_system_source()?;
    Ok((Box::new(mic), system))
}
