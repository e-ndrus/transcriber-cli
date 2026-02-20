pub mod console;
pub mod file_writer;
#[cfg(feature = "relay")]
pub mod relay;

use crate::pipeline::transcription::TranscriptionResult;

/// A destination for transcription results.
pub trait OutputSink: Send {
    /// Called when the pipeline starts.
    fn start(&mut self) {}

    /// Handle a transcription result.
    fn write(&mut self, result: &TranscriptionResult);

    /// Called when the pipeline stops.
    fn close(&mut self) {}
}
