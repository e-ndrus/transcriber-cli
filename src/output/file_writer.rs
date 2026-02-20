use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

use super::OutputSink;
use crate::error::AppError;
use crate::pipeline::transcription::TranscriptionResult;

// ---- TXT ----

pub struct TextFileSink {
    path: PathBuf,
    file: Option<File>,
}

impl TextFileSink {
    pub fn new(path: &str) -> Self {
        Self {
            path: PathBuf::from(path),
            file: None,
        }
    }
}

impl OutputSink for TextFileSink {
    fn start(&mut self) {
        match File::create(&self.path) {
            Ok(f) => self.file = Some(f),
            Err(e) => log::error!("Failed to create {}: {e}", self.path.display()),
        }
    }

    fn write(&mut self, result: &TranscriptionResult) {
        if let Some(ref mut f) = self.file {
            let line = if let Some(ref label) = result.source_label {
                format!("{label}: {}\n", result.text)
            } else {
                format!("{}\n", result.text)
            };
            let _ = f.write_all(line.as_bytes());
        }
    }

    fn close(&mut self) {
        self.file = None;
    }
}

// ---- SRT ----

pub struct SrtFileSink {
    path: PathBuf,
    file: Option<File>,
    index: u32,
}

impl SrtFileSink {
    pub fn new(path: &str) -> Self {
        Self {
            path: PathBuf::from(path),
            file: None,
            index: 0,
        }
    }

    fn format_srt_time(seconds: f32) -> String {
        let total_ms = (seconds * 1000.0) as u32;
        let h = total_ms / 3_600_000;
        let m = (total_ms % 3_600_000) / 60_000;
        let s = (total_ms % 60_000) / 1_000;
        let ms = total_ms % 1_000;
        format!("{h:02}:{m:02}:{s:02},{ms:03}")
    }
}

impl OutputSink for SrtFileSink {
    fn start(&mut self) {
        match File::create(&self.path) {
            Ok(f) => self.file = Some(f),
            Err(e) => log::error!("Failed to create {}: {e}", self.path.display()),
        }
    }

    fn write(&mut self, result: &TranscriptionResult) {
        if let Some(ref mut f) = self.file {
            self.index += 1;
            let start = Self::format_srt_time(result.start);
            let end = Self::format_srt_time(result.end);
            let text = if let Some(ref label) = result.source_label {
                format!("{label}: {}", result.text)
            } else {
                result.text.clone()
            };
            let _ = write!(f, "{}\n{start} --> {end}\n{text}\n\n", self.index);
        }
    }

    fn close(&mut self) {
        self.file = None;
    }
}

// ---- JSON lines ----

pub struct JsonFileSink {
    path: PathBuf,
    file: Option<File>,
}

impl JsonFileSink {
    pub fn new(path: &str) -> Self {
        Self {
            path: PathBuf::from(path),
            file: None,
        }
    }
}

impl OutputSink for JsonFileSink {
    fn start(&mut self) {
        match File::create(&self.path) {
            Ok(f) => self.file = Some(f),
            Err(e) => log::error!("Failed to create {}: {e}", self.path.display()),
        }
    }

    fn write(&mut self, result: &TranscriptionResult) {
        if let Some(ref mut f) = self.file {
            let mut obj = serde_json::json!({
                "start": (result.start * 1000.0).round() / 1000.0,
                "end": (result.end * 1000.0).round() / 1000.0,
                "text": result.text,
            });
            if let Some(ref source) = result.source_label {
                obj["source"] = serde_json::json!(source);
            }
            if let Some(ref lang) = result.language {
                obj["language"] = serde_json::json!(lang);
            }
            let _ = writeln!(f, "{}", obj);
        }
    }

    fn close(&mut self) {
        self.file = None;
    }
}

/// Create a file sink for the given format.
pub fn create_file_sink(path: &str, fmt: &str) -> Result<Box<dyn OutputSink>, AppError> {
    match fmt {
        "txt" => Ok(Box::new(TextFileSink::new(path))),
        "srt" => Ok(Box::new(SrtFileSink::new(path))),
        "json" => Ok(Box::new(JsonFileSink::new(path))),
        _ => Err(AppError::Config(format!("Unknown output format: {fmt}"))),
    }
}
