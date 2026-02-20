use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use crossbeam_channel::{bounded, Receiver, Sender};
use rubato::{FftFixedInOut, Resampler};

use super::SAMPLE_RATE;
use crate::error::AppError;

/// Wrapper to make cpal::Stream sendable.
/// Safety: We only access the stream from the thread that created it (via stop()),
/// or drop it. The audio callback runs on cpal's own thread.
struct SendStream(#[allow(dead_code)] Stream);
unsafe impl Send for SendStream {}

pub struct MicrophoneSource {
    device: cpal::Device,
    stream: Option<SendStream>,
    stop_tx: Option<Sender<()>>,
}

impl MicrophoneSource {
    pub fn new(device_hint: Option<&str>) -> Result<Self, AppError> {
        let host = cpal::default_host();

        let device = if let Some(hint) = device_hint {
            // Try as index first, then name substring match
            if let Ok(idx) = hint.parse::<usize>() {
                host.input_devices()
                    .map_err(|e| AppError::Audio(e.to_string()))?
                    .nth(idx)
                    .ok_or_else(|| AppError::Audio(format!("No device at index {idx}")))?
            } else {
                host.input_devices()
                    .map_err(|e| AppError::Audio(e.to_string()))?
                    .find(|d| {
                        d.name()
                            .map(|n| n.to_lowercase().contains(&hint.to_lowercase()))
                            .unwrap_or(false)
                    })
                    .ok_or_else(|| AppError::Audio(format!("No device matching '{hint}'")))?
            }
        } else {
            host.default_input_device()
                .ok_or_else(|| AppError::Audio("No default input device".into()))?
        };

        log::info!("Using input device: {}", device.name().unwrap_or_default());

        Ok(Self {
            device,
            stream: None,
            stop_tx: None,
        })
    }
}

impl super::AudioSource for MicrophoneSource {
    fn start(&mut self) -> Result<Receiver<Vec<f32>>, AppError> {
        let config = self
            .device
            .default_input_config()
            .map_err(|e| AppError::Audio(e.to_string()))?;

        let native_sr = config.sample_rate().0;
        let channels = config.channels() as usize;
        let sample_format = config.sample_format();

        log::info!(
            "Mic config: {}Hz, {} ch, {:?}",
            native_sr,
            channels,
            sample_format
        );

        let chunk_samples = (SAMPLE_RATE as f32 * super::CHUNK_DURATION) as usize;
        let (audio_tx, audio_rx) = bounded::<Vec<f32>>(64);
        let (stop_tx, stop_rx) = bounded::<()>(1);

        // Accumulate raw samples from cpal callback, then resample + send chunks
        let (raw_tx, raw_rx) = bounded::<Vec<f32>>(256);

        // Spawn resampling thread
        let needs_resample = native_sr != SAMPLE_RATE;
        std::thread::Builder::new()
            .name("mic-resample".into())
            .spawn(move || {
                let mut resampler = if needs_resample {
                    let chunk_size_in = (native_sr as f32 * super::CHUNK_DURATION) as usize;
                    Some(
                        FftFixedInOut::<f32>::new(
                            native_sr as usize,
                            SAMPLE_RATE as usize,
                            chunk_size_in,
                            1,
                        )
                        .expect("Failed to create resampler"),
                    )
                } else {
                    None
                };

                let mut accumulator: Vec<f32> = Vec::new();

                loop {
                    if stop_rx.try_recv().is_ok() {
                        break;
                    }

                    match raw_rx.recv_timeout(std::time::Duration::from_millis(100)) {
                        Ok(samples) => {
                            accumulator.extend_from_slice(&samples);

                            if let Some(ref mut rs) = resampler {
                                let input_frames_needed = rs.input_frames_next();
                                while accumulator.len() >= input_frames_needed {
                                    let input_chunk: Vec<f32> =
                                        accumulator.drain(..input_frames_needed).collect();
                                    match rs.process(&[input_chunk], None) {
                                        Ok(output) => {
                                            if !output[0].is_empty() {
                                                let _ = audio_tx.send(output[0].clone());
                                            }
                                        }
                                        Err(e) => {
                                            log::error!("Resample error: {e}");
                                        }
                                    }
                                }
                            } else {
                                // No resampling needed, just chunk at target size
                                while accumulator.len() >= chunk_samples {
                                    let chunk: Vec<f32> =
                                        accumulator.drain(..chunk_samples).collect();
                                    let _ = audio_tx.send(chunk);
                                }
                            }
                        }
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .map_err(|e| AppError::Audio(e.to_string()))?;

        // Build cpal stream
        let err_fn = |err: cpal::StreamError| {
            log::error!("Audio stream error: {err}");
        };

        let stream = match sample_format {
            SampleFormat::F32 => self.device.build_input_stream(
                &config.into(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let mono: Vec<f32> = if channels > 1 {
                        data.chunks(channels)
                            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
                            .collect()
                    } else {
                        data.to_vec()
                    };
                    let _ = raw_tx.try_send(mono);
                },
                err_fn,
                None,
            ),
            SampleFormat::I16 => self.device.build_input_stream(
                &config.into(),
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let mono: Vec<f32> = if channels > 1 {
                        data.chunks(channels)
                            .map(|frame| {
                                frame.iter().map(|&s| s as f32 / 32768.0).sum::<f32>()
                                    / channels as f32
                            })
                            .collect()
                    } else {
                        data.iter().map(|&s| s as f32 / 32768.0).collect()
                    };
                    let _ = raw_tx.try_send(mono);
                },
                err_fn,
                None,
            ),
            _ => {
                return Err(AppError::Audio(format!(
                    "Unsupported sample format: {sample_format:?}"
                )));
            }
        }
        .map_err(|e| AppError::Audio(e.to_string()))?;

        stream
            .play()
            .map_err(|e| AppError::Audio(e.to_string()))?;

        self.stream = Some(SendStream(stream));
        self.stop_tx = Some(stop_tx);

        Ok(audio_rx)
    }

    fn stop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        self.stream = None;
    }
}
