use ndarray::{Array0, Array2, Array3, ArrayD};
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;

use crate::error::AppError;

/// Silero VAD window size: 512 new samples per call at 16kHz.
const SILERO_WINDOW: usize = 512;

/// Silero v5 context size: 64 samples at 16kHz (32 at 8kHz).
const CONTEXT_SIZE: usize = 64;

/// Voice Activity Detector using Silero VAD v5 (ONNX).
///
/// Model inputs:  input [1, 576] (64 context + 512 new), state [2, 1, 128], sr (scalar i64)
/// Model outputs: output [1, 1], stateN [2, 1, 128]
pub struct VoiceActivityDetector {
    session: Session,
    /// Combined hidden state [2, 1, 128]
    state: ArrayD<f32>,
    /// Context from previous window (last 64 samples)
    context: Vec<f32>,
    sample_rate: u32,
    threshold: f32,
    min_speech_samples: usize,
    min_silence_samples: usize,
    #[allow(dead_code)]
    speech_pad_samples: usize,
    max_speech_samples: usize,
    is_speaking: bool,
    speech_buffer: Vec<Vec<f32>>,
    silence_counter: usize,
    remainder: Vec<f32>,
    debug_count: usize,
}

impl VoiceActivityDetector {
    pub fn new(
        model_path: &std::path::Path,
        sample_rate: u32,
        threshold: f32,
        min_speech_duration: f32,
        min_silence_duration: f32,
        speech_pad_duration: f32,
        max_speech_duration: f32,
    ) -> Result<Self, AppError> {
        let session = Session::builder()
            .map_err(|e| AppError::Vad(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| AppError::Vad(e.to_string()))?
            .commit_from_file(model_path)
            .map_err(|e| AppError::Vad(format!("Failed to load VAD model: {e}")))?;

        Ok(Self {
            session,
            state: Array3::<f32>::zeros((2, 1, 128)).into_dyn(),
            context: vec![0.0; CONTEXT_SIZE],
            sample_rate,
            threshold,
            min_speech_samples: (min_speech_duration * sample_rate as f32) as usize,
            min_silence_samples: (min_silence_duration * sample_rate as f32) as usize,
            speech_pad_samples: (speech_pad_duration * sample_rate as f32) as usize,
            max_speech_samples: (max_speech_duration * sample_rate as f32) as usize,
            is_speaking: false,
            speech_buffer: Vec::new(),
            silence_counter: 0,
            remainder: Vec::new(),
            debug_count: 0,
        })
    }

    /// Get speech probability for exactly SILERO_WINDOW (512) new samples.
    /// Prepends the 64-sample context from the previous window, creating a 576-sample input.
    fn get_probability(&mut self, window: &[f32]) -> Result<f32, AppError> {
        // Build input: [context (64)] + [window (512)] = 576 samples
        let mut input_data = Vec::with_capacity(CONTEXT_SIZE + SILERO_WINDOW);
        input_data.extend_from_slice(&self.context);
        input_data.extend_from_slice(window);

        let input = Array2::from_shape_vec((1, CONTEXT_SIZE + SILERO_WINDOW), input_data)
            .map_err(|e| AppError::Vad(e.to_string()))?
            .into_dyn();
        // sr is a scalar (shape [])
        let sr = Array0::from_elem((), self.sample_rate as i64).into_dyn();

        let run_inputs = inputs![
            "input" => TensorRef::from_array_view(&input).map_err(|e| AppError::Vad(e.to_string()))?,
            "state" => TensorRef::from_array_view(&self.state).map_err(|e| AppError::Vad(e.to_string()))?,
            "sr" => TensorRef::from_array_view(&sr).map_err(|e| AppError::Vad(e.to_string()))?,
        ];

        let outputs = self
            .session
            .run(run_inputs)
            .map_err(|e| AppError::Vad(e.to_string()))?;

        // Extract probability
        let output = outputs["output"]
            .try_extract_array::<f32>()
            .map_err(|e| AppError::Vad(e.to_string()))?;
        let prob = output.as_slice().unwrap()[0];

        // Update state
        let new_state = outputs["stateN"]
            .try_extract_array::<f32>()
            .map_err(|e| AppError::Vad(e.to_string()))?;
        self.state = new_state.to_owned();

        // Update context: last 64 samples of the full input (context + window)
        self.context.copy_from_slice(&window[SILERO_WINDOW - CONTEXT_SIZE..]);

        self.debug_count += 1;
        if prob >= self.threshold || (self.is_speaking && self.debug_count % 50 == 0) {
            log::debug!("vad #{}: prob={:.3} speaking={}", self.debug_count, prob, self.is_speaking);
        }

        Ok(prob)
    }

    /// Process a chunk of audio and return any completed speech segments.
    pub fn process_chunk(&mut self, chunk: &[f32]) -> Result<Vec<Vec<f32>>, AppError> {
        let mut segments = Vec::new();

        // Prepend remainder from previous chunk
        let data = if !self.remainder.is_empty() {
            let mut combined = std::mem::take(&mut self.remainder);
            combined.extend_from_slice(chunk);
            combined
        } else {
            chunk.to_vec()
        };

        let mut offset = 0;
        while offset + SILERO_WINDOW <= data.len() {
            let window = &data[offset..offset + SILERO_WINDOW];
            let prob = self.get_probability(window)?;
            offset += SILERO_WINDOW;

            if prob >= self.threshold {
                if !self.is_speaking {
                    self.is_speaking = true;
                }
                self.speech_buffer.push(window.to_vec());
                self.silence_counter = 0;
            } else if self.is_speaking {
                self.silence_counter += SILERO_WINDOW;
                self.speech_buffer.push(window.to_vec());

                if self.silence_counter >= self.min_silence_samples {
                    let segment = self.collect_segment();
                    if segment.len() >= self.min_speech_samples {
                        segments.push(segment);
                    }
                    self.speech_buffer.clear();
                    self.silence_counter = 0;
                    self.is_speaking = false;
                    continue;
                }
            }

            // Force-emit if accumulated speech exceeds max duration
            if self.is_speaking && !self.speech_buffer.is_empty() {
                let buffered: usize = self.speech_buffer.iter().map(|b| b.len()).sum();
                if buffered >= self.max_speech_samples {
                    let segment = self.collect_segment();
                    if segment.len() >= self.min_speech_samples {
                        segments.push(segment);
                    }
                    self.speech_buffer.clear();
                    self.silence_counter = 0;
                    self.is_speaking = false;
                }
            }
        }

        // Save remainder
        if offset < data.len() {
            self.remainder = data[offset..].to_vec();
        }

        Ok(segments)
    }

    /// Flush any remaining buffered speech.
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if !self.speech_buffer.is_empty() {
            let segment = self.collect_segment();
            self.speech_buffer.clear();
            self.is_speaking = false;
            if segment.len() >= self.min_speech_samples {
                return Some(segment);
            }
        }
        None
    }

    fn collect_segment(&self) -> Vec<f32> {
        self.speech_buffer.iter().flatten().copied().collect()
    }
}
