use colored::Colorize;

use super::OutputSink;
use crate::pipeline::transcription::TranscriptionResult;

const PARAGRAPH_GAP: f32 = 5.0;

pub struct ConsoleSink {
    current_label: Option<String>,
    paragraph_end: f32,
}

impl ConsoleSink {
    pub fn new() -> Self {
        Self {
            current_label: None,
            paragraph_end: 0.0,
        }
    }

    fn format_time(seconds: f32) -> String {
        let total = seconds as u32;
        let h = total / 3600;
        let m = (total % 3600) / 60;
        let s = total % 60;
        format!("{h:02}:{m:02}:{s:02}")
    }

    fn start_paragraph(&mut self, result: &TranscriptionResult) {
        let ts = Self::format_time(result.start);
        if let Some(ref label) = result.source_label {
            let colored_label = match label.as_str() {
                "Caller" => label.cyan().to_string(),
                "Agent" => label.magenta().to_string(),
                _ => label.to_string(),
            };
            eprint!(
                "\n{} {}: ",
                format!("[{ts}]").dimmed(),
                colored_label,
            );
        } else {
            eprint!("\n{} ", format!("[{ts}]").dimmed());
        }
        self.current_label = result.source_label.clone();
        self.paragraph_end = result.end;
    }
}

impl OutputSink for ConsoleSink {
    fn start(&mut self) {
        eprintln!(
            "{}",
            "Transcription started. Press Ctrl+C to stop.".green().bold()
        );
    }

    fn write(&mut self, result: &TranscriptionResult) {
        let gap = result.start - self.paragraph_end;
        let label_changed = result.source_label != self.current_label;

        if label_changed || gap > PARAGRAPH_GAP || self.paragraph_end == 0.0 {
            self.start_paragraph(result);
        }

        eprint!("{} ", result.text.trim());
        self.paragraph_end = result.end;
    }

    fn close(&mut self) {
        eprintln!(
            "\n\n{}",
            "Transcription stopped.".green().bold()
        );
    }
}
