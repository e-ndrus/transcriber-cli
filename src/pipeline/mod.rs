pub mod audio_enhancement;
pub mod hallucination;
pub mod postprocess;
pub mod transcription;
pub mod vad;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::audio::AudioSource;
use crate::error::AppError;
use crate::output::OutputSink;
use transcription::{TranscriptionBackend, TranscriptionResult};
use vad::VoiceActivityDetector;

/// Configuration for a single audio channel.
pub struct ChannelConfig {
    pub source: Box<dyn AudioSource>,
    pub vad: VoiceActivityDetector,
    pub label: Option<String>,
    pub noise_reduce: bool,
}

/// The main pipeline orchestrator.
pub struct StreamProcessor {
    sinks: Vec<Box<dyn OutputSink>>,
    channels: Vec<ChannelConfig>,
    engines: Vec<TranscriptionBackend>,
    running: Arc<AtomicBool>,
}

impl StreamProcessor {
    pub fn new(
        sinks: Vec<Box<dyn OutputSink>>,
        channels: Vec<ChannelConfig>,
        engines: Vec<TranscriptionBackend>,
    ) -> Self {
        Self {
            sinks,
            channels,
            engines,
            running: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Get a handle to signal stop.
    pub fn running_flag(&self) -> Arc<AtomicBool> {
        self.running.clone()
    }

    /// Run the pipeline until stopped or sources exhausted.
    pub fn run(&mut self) -> Result<(), AppError> {
        self.running.store(true, Ordering::SeqCst);

        for sink in &mut self.sinks {
            sink.start();
        }

        // Load all engines
        for engine in &mut self.engines {
            engine.load()?;
        }

        let result = if self.channels.len() == 1 {
            self.run_single()
        } else {
            self.run_multi()
        };

        self.running.store(false, Ordering::SeqCst);
        for sink in &mut self.sinks {
            sink.close();
        }

        result
    }

    /// Stop the pipeline (used via running_flag AtomicBool).
    #[allow(dead_code)]
    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
    }

    /// Single-channel mode: inline, no extra threads.
    fn run_single(&mut self) -> Result<(), AppError> {
        let start_time = Instant::now();

        // Take references to avoid borrow conflicts
        let audio_rx = self.channels[0].source.start()?;

        loop {
            if !self.running.load(Ordering::SeqCst) {
                break;
            }

            match audio_rx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(mut chunk) => {
                    // Phase 1: lightweight preprocessing
                    let sr = self.channels[0].source.sample_rate();
                    audio_enhancement::preprocess_chunk(&mut chunk, sr);

                    // Phase 2: VAD
                    let segments = self.channels[0].vad.process_chunk(&chunk)?;

                    if !segments.is_empty() {
                        log::info!("VAD detected {} speech segment(s)", segments.len());
                    }

                    for segment in segments {
                        if !self.running.load(Ordering::SeqCst) {
                            break;
                        }

                        let noise_reduce = self.channels[0].noise_reduce;
                        let label = self.channels[0].label.clone();
                        let samples =
                            audio_enhancement::denoise_segment(&segment, noise_reduce);

                        let seg_duration = samples.len() as f32 / 16000.0;
                        log::info!("Transcribing segment: {:.2}s ({} samples)", seg_duration, samples.len());

                        let elapsed = start_time.elapsed().as_secs_f32();
                        let stream_offset = elapsed - seg_duration;

                        if let Some(mut result) =
                            self.engines[0].transcribe(samples, stream_offset)?
                        {
                            log::info!("Transcribed: {:?}", result.text);
                            if hallucination::is_hallucination(&result.text) {
                                log::info!("Filtered as hallucination");
                                continue;
                            }
                            result.source_label = label;

                            for sink in &mut self.sinks {
                                sink.write(&result);
                            }
                        } else {
                            log::info!("Transcription returned None (empty text)");
                        }
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }

        // Flush VAD
        if let Some(segment) = self.channels[0].vad.flush() {
            let noise_reduce = self.channels[0].noise_reduce;
            let label = self.channels[0].label.clone();
            let samples = audio_enhancement::denoise_segment(&segment, noise_reduce);

            let elapsed = start_time.elapsed().as_secs_f32();
            let duration = samples.len() as f32 / 16000.0;
            let stream_offset = elapsed - duration;

            if let Some(mut result) = self.engines[0].transcribe(samples, stream_offset)? {
                if !hallucination::is_hallucination(&result.text) {
                    result.source_label = label;
                    for sink in &mut self.sinks {
                        sink.write(&result);
                    }
                }
            }
        }

        self.channels[0].source.stop();
        Ok(())
    }

    /// Multi-channel mode: each channel in its own thread, results merged.
    fn run_multi(&mut self) -> Result<(), AppError> {
        let start_time = Instant::now();
        let running = self.running.clone();
        let (result_tx, result_rx) = crossbeam_channel::bounded::<Option<TranscriptionResult>>(64);

        let num_channels = self.channels.len();

        // Take ownership of channels and engines for threads
        let channels = std::mem::take(&mut self.channels);
        let engines = std::mem::take(&mut self.engines);

        let mut handles = Vec::new();

        for (mut channel, mut engine) in channels.into_iter().zip(engines.into_iter()) {
            let tx = result_tx.clone();
            let running = running.clone();

            let handle = std::thread::Builder::new()
                .name(format!(
                    "channel-{}",
                    channel.label.as_deref().unwrap_or("unknown")
                ))
                .spawn(move || -> Result<(), AppError> {
                    let audio_rx = channel.source.start()?;

                    loop {
                        if !running.load(Ordering::SeqCst) {
                            break;
                        }

                        match audio_rx.recv_timeout(std::time::Duration::from_millis(100)) {
                            Ok(mut chunk) => {
                                audio_enhancement::preprocess_chunk(
                                    &mut chunk,
                                    channel.source.sample_rate(),
                                );

                                let segments = channel.vad.process_chunk(&chunk)?;

                                for segment in segments {
                                    if !running.load(Ordering::SeqCst) {
                                        break;
                                    }

                                    let samples = audio_enhancement::denoise_segment(
                                        &segment,
                                        channel.noise_reduce,
                                    );

                                    let elapsed = start_time.elapsed().as_secs_f32();
                                    let duration = samples.len() as f32 / 16000.0;
                                    let stream_offset = elapsed - duration;

                                    if let Some(mut result) =
                                        engine.transcribe(samples, stream_offset)?
                                    {
                                        if hallucination::is_hallucination(&result.text) {
                                            continue;
                                        }
                                        result.source_label =
                                            channel.label.as_ref().map(|s| s.to_string());
                                        let _ = tx.send(Some(result));
                                    }
                                }
                            }
                            Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                        }
                    }

                    // Flush VAD
                    if let Some(segment) = channel.vad.flush() {
                        let samples =
                            audio_enhancement::denoise_segment(&segment, channel.noise_reduce);
                        let elapsed = start_time.elapsed().as_secs_f32();
                        let duration = samples.len() as f32 / 16000.0;
                        let stream_offset = elapsed - duration;

                        if let Some(mut result) = engine.transcribe(samples, stream_offset)? {
                            if !hallucination::is_hallucination(&result.text) {
                                result.source_label =
                                    channel.label.as_ref().map(|s| s.to_string());
                                let _ = tx.send(Some(result));
                            }
                        }
                    }

                    channel.source.stop();
                    let _ = tx.send(None); // Signal thread done
                    Ok(())
                })
                .map_err(|e| AppError::Audio(e.to_string()))?;

            handles.push(handle);
        }

        drop(result_tx);

        // Dispatch results to sinks
        let mut finished = 0;
        while finished < num_channels {
            match result_rx.recv_timeout(std::time::Duration::from_millis(500)) {
                Ok(Some(result)) => {
                    for sink in &mut self.sinks {
                        sink.write(&result);
                    }
                }
                Ok(None) => {
                    finished += 1;
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    if !running.load(Ordering::SeqCst) {
                        break;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }

        for handle in handles {
            if let Err(e) = handle.join().unwrap() {
                log::error!("Channel thread error: {e}");
            }
        }

        Ok(())
    }
}
