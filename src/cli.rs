use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "transcriber",
    about = "Real-time local audio transcription using Whisper or Parakeet.",
    version
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Start real-time transcription
    Transcribe(TranscribeArgs),
    /// List available audio devices
    Devices,
    /// List available transcription models
    Models,
}

#[derive(Parser)]
pub struct TranscribeArgs {
    /// Audio source: 'mic', 'system', or 'both'
    #[arg(long, default_value = "mic")]
    pub mode: String,

    /// Engine: 'whisper' or 'parakeet'
    #[arg(long, default_value = "whisper")]
    pub engine: String,

    /// Whisper model size (ignored for parakeet)
    #[arg(long, default_value = "turbo")]
    pub model: String,

    /// Language code (e.g. 'en')
    #[arg(long)]
    pub language: Option<String>,

    /// Audio device index or name
    #[arg(long)]
    pub device: Option<String>,

    /// Compute device: auto/cpu/cuda
    #[arg(long, default_value = "auto")]
    pub compute_device: String,

    /// Compute type: int8/float16/float32
    #[arg(long, default_value = "int8")]
    pub compute_type: String,

    /// Output file path
    #[arg(short = 'o', long)]
    pub output: Option<String>,

    /// Output format: txt/srt/json
    #[arg(short = 'f', long = "format", default_value = "txt")]
    pub fmt: String,

    /// VAD speech probability threshold
    #[arg(long, default_value_t = 0.5)]
    pub vad_threshold: f32,

    /// Enable noise reduction (RNNoise)
    #[arg(long)]
    pub noise_reduce: bool,

    /// Use enhanced noise suppression (same as --noise-reduce in Rust)
    #[arg(long)]
    pub enhance: bool,

    /// Max speech segment duration in seconds before force-emit
    #[arg(long, default_value_t = 3.0)]
    pub max_segment: f32,

    /// WebSocket relay URL (e.g. ws://localhost:3001/ws)
    #[arg(long)]
    pub relay: Option<String>,

    /// Relay session code to join as producer
    #[arg(long)]
    pub session: Option<String>,
}
