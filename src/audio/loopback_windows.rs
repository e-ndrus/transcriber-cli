use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use crossbeam_channel::{bounded, Receiver, Sender};
use rubato::{FftFixedInOut, Resampler};

use super::SAMPLE_RATE;
use crate::error::AppError;

/// WASAPI loopback capture for Windows system audio.
pub struct WindowsLoopbackSource {
    stream: Option<Stream>,
    stop_tx: Option<Sender<()>>,
}

impl WindowsLoopbackSource {
    pub fn new() -> Result<Self, AppError> {
        Ok(Self {
            stream: None,
            stop_tx: None,
        })
    }
}

impl super::AudioSource for WindowsLoopbackSource {
    fn start(&mut self) -> Result<Receiver<Vec<f32>>, AppError> {
        let host = cpal::default_host();

        // On Windows, the default output device can be used for loopback
        let device = host
            .default_output_device()
            .ok_or_else(|| AppError::Audio("No default output device for loopback".into()))?;

        log::info!(
            "Loopback device: {}",
            device.name().unwrap_or_default()
        );

        let config = device
            .default_output_config()
            .map_err(|e| AppError::Audio(e.to_string()))?;

        let native_sr = config.sample_rate().0;
        let channels = config.channels() as usize;
        let sample_format = config.sample_format();

        let chunk_samples = (SAMPLE_RATE as f32 * super::CHUNK_DURATION) as usize;
        let (audio_tx, audio_rx) = bounded::<Vec<f32>>(64);
        let (stop_tx, stop_rx) = bounded::<()>(1);
        let (raw_tx, raw_rx) = bounded::<Vec<f32>>(256);

        let needs_resample = native_sr != SAMPLE_RATE;
        std::thread::Builder::new()
            .name("loopback-resample".into())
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

        let err_fn = |err: cpal::StreamError| {
            log::error!("Loopback stream error: {err}");
        };

        let stream = match sample_format {
            SampleFormat::F32 => device.build_input_stream(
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
            SampleFormat::I16 => device.build_input_stream(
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

        stream.play().map_err(|e| AppError::Audio(e.to_string()))?;

        self.stream = Some(stream);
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
