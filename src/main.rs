mod audio;
mod cli;
mod error;
mod output;
mod pipeline;

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use clap::Parser;
use colored::Colorize;
use cpal::traits::{DeviceTrait, HostTrait};

use cli::{Cli, Commands, TranscribeArgs};
use error::AppError;
use output::OutputSink;
use pipeline::postprocess::PostProcessingSink;
use pipeline::transcription::{EngineType, TranscriptionBackend};
use pipeline::{ChannelConfig, StreamProcessor};

fn main() -> Result<(), AppError> {
    env_logger::init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Transcribe(args) => cmd_transcribe(args),
        Commands::Devices => cmd_devices(),
        Commands::Models => cmd_models(),
    }
}

fn cmd_transcribe(args: TranscribeArgs) -> Result<(), AppError> {
    // Validate relay requires session
    if args.relay.is_some() && args.session.is_none() {
        return Err(AppError::Config(
            "--session is required when --relay is set".into(),
        ));
    }

    let engine_type = match args.engine.as_str() {
        "whisper" => EngineType::Whisper,
        "parakeet" => EngineType::Parakeet,
        _ => return Err(AppError::Config(format!("Unknown engine: {}", args.engine))),
    };

    let use_gpu = args.compute_device != "cpu";
    let use_noise_reduce = args.noise_reduce || args.enhance;

    // Use engine-appropriate default model if user didn't specify
    let model_name = if args.model == "turbo" && engine_type == EngineType::Parakeet {
        "parakeet-tdt-0.6b".to_string()
    } else {
        args.model.clone()
    };

    // Print config
    eprintln!("{} {}", "Mode:".bold(), args.mode);
    eprintln!("{} {}", "Engine:".bold(), args.engine);
    eprintln!("{} {}", "Model:".bold(), model_name);
    if let Some(ref lang) = args.language {
        eprintln!("{} {lang}", "Language:".bold());
    }
    let noise_status = if use_noise_reduce {
        "RNNoise"
    } else {
        "off"
    };
    eprintln!("{} {noise_status}", "Noise reduction:".bold());
    eprintln!();

    // Resolve model path
    let model_path = resolve_model_path(engine_type, &model_name)?;

    // VAD model path
    let vad_model_path = resolve_vad_model_path()?;

    // Build sinks
    let mut raw_sinks: Vec<Box<dyn OutputSink>> = vec![Box::new(output::console::ConsoleSink::new())];
    if let Some(ref path) = args.output {
        raw_sinks.push(output::file_writer::create_file_sink(path, &args.fmt)?);
    }
    #[cfg(feature = "relay")]
    if let (Some(ref relay_url), Some(ref session)) = (&args.relay, &args.session) {
        raw_sinks.push(Box::new(output::relay::RelaySink::new(relay_url, session)));
    }

    let sinks: Vec<Box<dyn OutputSink>> = raw_sinks
        .into_iter()
        .map(|s| -> Box<dyn OutputSink> {
            Box::new(PostProcessingSink::new(s, 0.5, 4.0))
        })
        .collect();

    // Build channels and engines
    let (channels, engines) = if args.mode == "both" {
        let (mic_source, system_source) =
            audio::create_dual_sources(args.device.as_deref())?;

        let mic_vad = pipeline::vad::VoiceActivityDetector::new(
            &vad_model_path,
            audio::SAMPLE_RATE,
            0.45,
            0.15,
            0.3,
            0.4,
            args.max_segment,
        )?;
        let system_vad = pipeline::vad::VoiceActivityDetector::new(
            &vad_model_path,
            audio::SAMPLE_RATE,
            0.55,
            0.20,
            0.4,
            0.25,
            args.max_segment,
        )?;

        let channels = vec![
            ChannelConfig {
                source: mic_source,
                vad: mic_vad,
                label: Some("Agent".into()),
                noise_reduce: use_noise_reduce,
            },
            ChannelConfig {
                source: system_source,
                vad: system_vad,
                label: Some("Caller".into()),
                noise_reduce: use_noise_reduce,
            },
        ];

        let engines = vec![
            TranscriptionBackend::new(
                engine_type,
                model_path.clone(),
                args.language.clone(),
                use_gpu,
            ),
            TranscriptionBackend::new(engine_type, model_path, args.language.clone(), use_gpu),
        ];

        (channels, engines)
    } else {
        let source = audio::create_audio_source(&args.mode, args.device.as_deref())?;

        let vad = pipeline::vad::VoiceActivityDetector::new(
            &vad_model_path,
            audio::SAMPLE_RATE,
            args.vad_threshold,
            0.25,
            0.4,
            0.3,
            args.max_segment,
        )?;

        let channels = vec![ChannelConfig {
            source,
            vad,
            label: None,
            noise_reduce: use_noise_reduce,
        }];

        let engines = vec![TranscriptionBackend::new(
            engine_type,
            model_path,
            args.language,
            use_gpu,
        )];

        (channels, engines)
    };

    let mut processor = StreamProcessor::new(sinks, channels, engines);
    let running = processor.running_flag();

    // Handle Ctrl+C
    let running_ctrlc = running.clone();
    ctrlc::set_handler(move || {
        eprintln!("\n{}", "Stopping...".yellow());
        running_ctrlc.store(false, Ordering::SeqCst);
    })
    .map_err(|e| AppError::Other(anyhow::anyhow!("Failed to set Ctrl+C handler: {e}")))?;

    processor.run()?;

    Ok(())
}

fn cmd_devices() -> Result<(), AppError> {
    let host = cpal::default_host();

    eprintln!("{}\n", "Available audio devices:".bold());

    let default_input = host.default_input_device().and_then(|d| d.name().ok());
    let default_output = host.default_output_device().and_then(|d| d.name().ok());

    let devices = host
        .devices()
        .map_err(|e| AppError::Audio(e.to_string()))?;

    for (i, device) in devices.enumerate() {
        let name = device.name().unwrap_or_else(|_| "Unknown".to_string());
        let mut kinds = Vec::new();

        if device.default_input_config().is_ok() {
            kinds.push("in");
        }
        if device.default_output_config().is_ok() {
            kinds.push("out");
        }

        let kind_str = kinds.join("/");
        let mut marker = String::new();

        if Some(&name) == default_input.as_ref() {
            marker.push_str(&" (default input)".green().to_string());
        }
        if Some(&name) == default_output.as_ref() {
            marker.push_str(&" (default output)".blue().to_string());
        }

        eprintln!("  {i:>3}: {name} [{kind_str}]{marker}");
    }

    Ok(())
}

fn cmd_models() -> Result<(), AppError> {
    eprintln!("{}\n", "Whisper models (--engine whisper):".bold());

    let whisper_models = [
        ("tiny", "~39 MB", "Fastest, lower accuracy"),
        ("base", "~74 MB", "Fast, basic accuracy"),
        ("small", "~244 MB", "Good accuracy/speed balance"),
        (
            "turbo",
            "~1.6 GB",
            "Default -- near large-v3 quality, 6x faster",
        ),
        ("medium", "~769 MB", "High accuracy, needs more RAM"),
        (
            "distil-large-v3",
            "~1.5 GB",
            "Fast, English only, near large-v3 quality",
        ),
        ("large-v3", "~3.1 GB", "Best accuracy, slow on CPU"),
    ];

    for (name, size, desc) in &whisper_models {
        eprintln!(
            "  {} {:<10} {desc}",
            format!("{name:<18}").cyan(),
            size,
        );
    }

    eprintln!("\n{}\n", "Parakeet (--engine parakeet):".bold());
    eprintln!(
        "  {} {:<10} Best accuracy (6.05% WER), English only",
        format!("{:<18}", "parakeet-tdt-0.6b").cyan(),
        "~2.5 GB",
    );

    Ok(())
}

/// Map user-friendly model names to GGML filenames.
fn whisper_ggml_filename(model_name: &str) -> Vec<String> {
    // "turbo" is actually "large-v3-turbo" in the GGML repo
    let aliases: &[(&str, &[&str])] = &[
        ("turbo", &["ggml-large-v3-turbo.bin", "ggml-large-v3-turbo-q5_0.bin"]),
        ("distil-large-v3", &["ggml-distil-large-v3.bin"]),
    ];

    for (alias, filenames) in aliases {
        if model_name == *alias {
            return filenames.iter().map(|s| s.to_string()).collect();
        }
    }

    // Default: ggml-{name}.bin and quantized variant
    vec![
        format!("ggml-{model_name}.bin"),
        format!("ggml-{model_name}-q5_0.bin"),
    ]
}

/// Resolve the model path based on engine type and model name.
fn resolve_model_path(engine_type: EngineType, model_name: &str) -> Result<PathBuf, AppError> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let model_dir = format!("{home}/.cache/transcriber/models");

    // If it's already an existing path, use it directly
    let direct = PathBuf::from(model_name);
    if direct.exists() {
        return Ok(direct);
    }

    // For whisper, look for GGML .bin files
    if engine_type == EngineType::Whisper {
        let filenames = whisper_ggml_filename(model_name);
        let search_dirs = [
            model_dir.clone(),
            format!("{home}/.cache/whisper"),
        ];

        for dir in &search_dirs {
            for filename in &filenames {
                let path = PathBuf::from(dir).join(filename);
                if path.exists() {
                    return Ok(path);
                }
            }
        }

        // Not found — offer to download
        let filename = &filenames[0];
        let url = format!(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{filename}"
        );
        let dest = PathBuf::from(&model_dir).join(filename);

        eprintln!(
            "{} Model '{}' not found locally.",
            "Note:".yellow().bold(),
            model_name
        );
        eprintln!("Downloading {filename} to {dest}...", dest = dest.display());

        std::fs::create_dir_all(&model_dir)?;

        let status = std::process::Command::new("curl")
            .args(["-L", "--progress-bar", "-o"])
            .arg(&dest)
            .arg(&url)
            .status()
            .map_err(|e| AppError::Config(format!("Failed to run curl: {e}")))?;

        if !status.success() {
            // Clean up partial download
            let _ = std::fs::remove_file(&dest);
            return Err(AppError::Config(format!(
                "Download failed. You can manually download from:\n  {url}\n  \
                 and place it at: {dest}",
                dest = dest.display()
            )));
        }

        return Ok(dest);
    }

    // Parakeet: look for model directory
    let mut candidates = vec![
        PathBuf::from(format!("{model_dir}/{model_name}")),
        PathBuf::from(format!("{home}/.cache/whisper/{model_name}")),
    ];

    // Also search HuggingFace hub cache for parakeet models
    let hf_hub_dir = format!("{home}/.cache/huggingface/hub");
    if let Ok(entries) = std::fs::read_dir(&hf_hub_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.contains("parakeet") && name.contains(model_name.replace("parakeet-", "").trim_start_matches("tdt-")) {
                // Look for the latest snapshot
                let snapshots_dir = entry.path().join("snapshots");
                if let Ok(snaps) = std::fs::read_dir(&snapshots_dir) {
                    for snap in snaps.flatten() {
                        let snap_path = snap.path();
                        if snap_path.join("encoder-model.onnx").exists() {
                            candidates.push(snap_path);
                        }
                    }
                }
            }
        }
    }

    for path in &candidates {
        if path.exists() && path.is_dir() {
            return Ok(path.clone());
        }
    }

    Err(AppError::Config(format!(
        "Model '{model_name}' not found. Looked in ~/.cache/transcriber/models/, ~/.cache/whisper/, \
         and ~/.cache/huggingface/hub/. Provide a full path with --model /path/to/model"
    )))
}

/// Resolve the Silero VAD ONNX model path.
fn resolve_vad_model_path() -> Result<PathBuf, AppError> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let candidates = vec![
        PathBuf::from(format!(
            "{home}/.cache/transcriber/models/silero_vad.onnx"
        )),
        PathBuf::from(format!("{home}/.cache/silero-vad/silero_vad.onnx")),
        // Next to binary
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("silero_vad.onnx")))
            .unwrap_or_default(),
    ];

    for path in &candidates {
        if path.exists() {
            return Ok(path.clone());
        }
    }

    // Auto-download
    let model_dir = format!("{home}/.cache/transcriber/models");
    let dest = PathBuf::from(&model_dir).join("silero_vad.onnx");
    let url = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx";

    eprintln!(
        "{} VAD model not found locally. Downloading...",
        "Note:".yellow().bold(),
    );

    std::fs::create_dir_all(&model_dir)?;

    let status = std::process::Command::new("curl")
        .args(["-L", "--progress-bar", "-o"])
        .arg(&dest)
        .arg(url)
        .status()
        .map_err(|e| AppError::Config(format!("Failed to run curl: {e}")))?;

    if !status.success() {
        let _ = std::fs::remove_file(&dest);
        return Err(AppError::Config(format!(
            "Download failed. Manually download from:\n  {url}\n  to: {dest}",
            dest = dest.display()
        )));
    }

    Ok(dest)
}
