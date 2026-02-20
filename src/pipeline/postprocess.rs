use crate::output::OutputSink;
use crate::pipeline::transcription::TranscriptionResult;

/// Wraps an OutputSink to deduplicate and merge adjacent segments.
pub struct PostProcessingSink {
    inner: Box<dyn OutputSink>,
    merge_gap: f32,
    max_merge_duration: f32,
    pending: Option<TranscriptionResult>,
}

impl PostProcessingSink {
    pub fn new(inner: Box<dyn OutputSink>, merge_gap: f32, max_merge_duration: f32) -> Self {
        Self {
            inner,
            merge_gap,
            max_merge_duration,
            pending: None,
        }
    }

    fn flush_pending(&mut self) {
        if let Some(result) = self.pending.take() {
            self.inner.write(&result);
        }
    }

    fn should_merge(&self, prev: &TranscriptionResult, next: &TranscriptionResult) -> bool {
        // Must be same source
        if prev.source_label != next.source_label {
            return false;
        }
        // Must be within merge gap
        let gap = next.start - prev.end;
        if gap > self.merge_gap {
            return false;
        }
        // Combined duration must not exceed max
        let combined_duration = next.end - prev.start;
        if combined_duration > self.max_merge_duration {
            return false;
        }
        true
    }
}

impl OutputSink for PostProcessingSink {
    fn start(&mut self) {
        self.inner.start();
    }

    fn write(&mut self, result: &TranscriptionResult) {
        let Some(ref prev) = self.pending else {
            self.pending = Some(result.clone());
            return;
        };

        let prev_text = prev.text.trim().to_lowercase();
        let new_text = result.text.trim().to_lowercase();

        // Dedup: if previous text is a substring of new text, replace with new
        if !prev_text.is_empty() && new_text.contains(&prev_text) {
            self.pending = Some(result.clone());
            return;
        }

        // Dedup: if new text is a substring of previous text, drop new
        if !new_text.is_empty() && prev_text.contains(&new_text) {
            return;
        }

        if self.should_merge(prev, result) {
            // Merge
            let merged = TranscriptionResult {
                text: format!("{} {}", prev.text.trim(), result.text.trim()),
                start: prev.start,
                end: result.end,
                language: result.language.clone().or(prev.language.clone()),
                source_label: prev.source_label.clone(),
            };
            self.pending = Some(merged);
        } else {
            // Flush previous and set new as pending
            let prev = self.pending.take().unwrap();
            self.inner.write(&prev);
            self.pending = Some(result.clone());
        }
    }

    fn close(&mut self) {
        self.flush_pending();
        self.inner.close();
    }
}
