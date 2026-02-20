use std::path::PathBuf;

use crate::error::AppError;

/// Result of a transcription.
#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub text: String,
    pub start: f32,
    pub end: f32,
    pub language: Option<String>,
    pub source_label: Option<String>,
}

/// Supported transcription engine types.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EngineType {
    Whisper,
    Parakeet,
}

/// Wrapper around transcribe-rs engines.
pub struct TranscriptionBackend {
    engine_type: EngineType,
    model_path: PathBuf,
    language: Option<String>,
    use_gpu: bool,
    #[cfg(feature = "whisper")]
    whisper: Option<transcribe_rs::engines::whisper::WhisperEngine>,
    #[cfg(feature = "parakeet")]
    parakeet: Option<transcribe_rs::engines::parakeet::ParakeetEngine>,
}

impl TranscriptionBackend {
    pub fn new(
        engine_type: EngineType,
        model_path: PathBuf,
        language: Option<String>,
        use_gpu: bool,
    ) -> Self {
        Self {
            engine_type,
            model_path,
            language,
            use_gpu,
            #[cfg(feature = "whisper")]
            whisper: None,
            #[cfg(feature = "parakeet")]
            parakeet: None,
        }
    }

    /// Load the model. Must be called before transcribe().
    pub fn load(&mut self) -> Result<(), AppError> {
        match self.engine_type {
            EngineType::Whisper => {
                #[cfg(feature = "whisper")]
                {
                    use transcribe_rs::TranscriptionEngine;
                    use transcribe_rs::engines::whisper::{WhisperEngine, WhisperModelParams};

                    let mut engine = WhisperEngine::new();
                    let params = WhisperModelParams {
                        use_gpu: self.use_gpu,
                    };
                    engine
                        .load_model_with_params(&self.model_path, params)
                        .map_err(|e| AppError::Transcription(e.to_string()))?;
                    self.whisper = Some(engine);
                    Ok(())
                }
                #[cfg(not(feature = "whisper"))]
                {
                    Err(AppError::Config(
                        "Whisper feature not enabled. Rebuild with --features whisper".into(),
                    ))
                }
            }
            EngineType::Parakeet => {
                #[cfg(feature = "parakeet")]
                {
                    use transcribe_rs::TranscriptionEngine;
                    use transcribe_rs::engines::parakeet::{ParakeetEngine, ParakeetModelParams};

                    let mut engine = ParakeetEngine::new();
                    let params = ParakeetModelParams::int8();
                    engine
                        .load_model_with_params(&self.model_path, params)
                        .map_err(|e| AppError::Transcription(e.to_string()))?;
                    self.parakeet = Some(engine);
                    Ok(())
                }
                #[cfg(not(feature = "parakeet"))]
                {
                    Err(AppError::Config(
                        "Parakeet feature not enabled. Rebuild with --features parakeet".into(),
                    ))
                }
            }
        }
    }

    /// Transcribe audio samples and return a result.
    pub fn transcribe(
        &mut self,
        samples: Vec<f32>,
        stream_offset: f32,
    ) -> Result<Option<TranscriptionResult>, AppError> {
        let duration = samples.len() as f32 / 16000.0;

        match self.engine_type {
            EngineType::Whisper => {
                #[cfg(feature = "whisper")]
                {
                    use transcribe_rs::TranscriptionEngine;
                    use transcribe_rs::engines::whisper::WhisperInferenceParams;

                    let engine = self.whisper.as_mut().ok_or_else(|| {
                        AppError::Transcription("Whisper engine not loaded".into())
                    })?;

                    let params = WhisperInferenceParams {
                        language: self.language.clone(),
                        suppress_blank: true,
                        suppress_non_speech_tokens: true,
                        no_speech_thold: 0.5,
                        ..Default::default()
                    };

                    let result = engine
                        .transcribe_samples(samples, Some(params))
                        .map_err(|e| AppError::Transcription(e.to_string()))?;

                    let text = result.text.trim().to_string();
                    if text.is_empty() {
                        return Ok(None);
                    }

                    Ok(Some(TranscriptionResult {
                        text,
                        start: stream_offset,
                        end: stream_offset + duration,
                        language: self.language.clone(),
                        source_label: None,
                    }))
                }
                #[cfg(not(feature = "whisper"))]
                {
                    let _ = (samples, stream_offset);
                    Err(AppError::Config("Whisper feature not enabled".into()))
                }
            }
            EngineType::Parakeet => {
                #[cfg(feature = "parakeet")]
                {
                    use transcribe_rs::TranscriptionEngine;

                    let engine = self.parakeet.as_mut().ok_or_else(|| {
                        AppError::Transcription("Parakeet engine not loaded".into())
                    })?;

                    let result = engine
                        .transcribe_samples(samples, None)
                        .map_err(|e| AppError::Transcription(e.to_string()))?;

                    let text = result.text.trim().to_string();
                    if text.is_empty() {
                        return Ok(None);
                    }

                    Ok(Some(TranscriptionResult {
                        text,
                        start: stream_offset,
                        end: stream_offset + duration,
                        language: None,
                        source_label: None,
                    }))
                }
                #[cfg(not(feature = "parakeet"))]
                {
                    let _ = (samples, stream_offset);
                    Err(AppError::Config("Parakeet feature not enabled".into()))
                }
            }
        }
    }
}
