use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crossbeam_channel::{bounded, Receiver, Sender};

use super::SAMPLE_RATE;
use crate::error::AppError;

/// Path to the Swift helper binary (built by build.rs or manually).
fn swift_binary_path() -> PathBuf {
    // Check next to our own binary first (for distributed builds)
    if let Ok(exe) = std::env::current_exe() {
        let sibling = exe.parent().unwrap().join("AudioCapture");
        if sibling.exists() {
            return sibling;
        }
    }
    // Fall back to the swift_helper build directory
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    Path::new(manifest_dir)
        .parent()
        .unwrap()
        .join("swift_helper")
        .join(".build")
        .join("release")
        .join("AudioCapture")
}

fn build_swift_helper() -> Result<PathBuf, AppError> {
    let swift_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("swift_helper");

    let binary = swift_dir.join(".build").join("release").join("AudioCapture");
    if binary.exists() {
        return Ok(binary);
    }

    log::info!("Building Swift audio helper...");
    let status = Command::new("swift")
        .args(["build", "-c", "release"])
        .current_dir(&swift_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .map_err(|e| AppError::Audio(format!("Failed to run swift build: {e}")))?;

    if !status.success() {
        return Err(AppError::Audio(
            "Swift helper build failed. Ensure Xcode CLI tools are installed.".into(),
        ));
    }

    Ok(binary)
}

pub struct MacOSLoopbackSource {
    process: Option<Child>,
    stop_tx: Option<Sender<()>>,
}

impl MacOSLoopbackSource {
    pub fn new() -> Result<Self, AppError> {
        Ok(Self {
            process: None,
            stop_tx: None,
        })
    }
}

impl super::AudioSource for MacOSLoopbackSource {
    fn start(&mut self) -> Result<Receiver<Vec<f32>>, AppError> {
        let binary = swift_binary_path();
        let binary = if binary.exists() {
            binary
        } else {
            build_swift_helper()?
        };

        let mut child = Command::new(&binary)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| AppError::Audio(format!("Failed to start AudioCapture: {e}")))?;

        let stdout = child.stdout.take().unwrap();

        let chunk_samples = (SAMPLE_RATE as f32 * super::CHUNK_DURATION) as usize;
        let bytes_per_chunk = chunk_samples * 4; // f32 = 4 bytes

        let (audio_tx, audio_rx) = bounded::<Vec<f32>>(64);
        let (stop_tx, stop_rx) = bounded::<()>(1);

        std::thread::Builder::new()
            .name("system-audio-reader".into())
            .spawn(move || {
                let mut reader = std::io::BufReader::new(stdout);
                let mut buf = vec![0u8; bytes_per_chunk];

                loop {
                    if stop_rx.try_recv().is_ok() {
                        break;
                    }

                    match reader.read_exact(&mut buf) {
                        Ok(()) => {
                            let samples: Vec<f32> = buf
                                .chunks_exact(4)
                                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                .collect();
                            if audio_tx.send(samples).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            if e.kind() != std::io::ErrorKind::UnexpectedEof {
                                log::error!("System audio read error: {e}");
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| AppError::Audio(e.to_string()))?;

        self.process = Some(child);
        self.stop_tx = Some(stop_tx);

        Ok(audio_rx)
    }

    fn stop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(mut proc) = self.process.take() {
            let _ = proc.kill();
            let _ = proc.wait();
        }
    }
}
