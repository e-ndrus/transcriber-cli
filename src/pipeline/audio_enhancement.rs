use biquad::{Biquad, Coefficients, DirectForm1, Hertz, Q_BUTTERWORTH_F32, Type};
use nnnoiseless::DenoiseState;

/// Apply a 2nd-order Butterworth high-pass filter at 80Hz (16kHz sample rate).
/// Using biquad crate for a single biquad section (2nd order).
pub fn highpass_filter(audio: &mut [f32], sample_rate: u32) {
    if audio.is_empty() {
        return;
    }

    let fs = Hertz::<f32>::from_hz(sample_rate as f32).unwrap();
    let f0 = Hertz::<f32>::from_hz(80.0).unwrap();

    let coeffs = Coefficients::<f32>::from_params(Type::HighPass, fs, f0, Q_BUTTERWORTH_F32)
        .expect("Invalid filter coefficients");

    let mut filter = DirectForm1::<f32>::new(coeffs);

    for sample in audio.iter_mut() {
        *sample = filter.run(*sample);
    }
}

/// Peak-normalize audio so the loudest sample reaches target_peak.
pub fn normalize_audio(audio: &mut [f32], target_peak: f32) {
    if audio.is_empty() {
        return;
    }

    let peak = audio
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, |a, b| a.max(b));

    if peak < 1e-6 {
        return;
    }

    let gain = target_peak / peak;
    for sample in audio.iter_mut() {
        *sample *= gain;
    }
}

/// Lightweight per-chunk preprocessing: highpass + normalize.
/// Runs on every chunk before VAD.
pub fn preprocess_chunk(audio: &mut [f32], sample_rate: u32) {
    highpass_filter(audio, sample_rate);
    normalize_audio(audio, 0.9);
}

/// Apply RNNoise denoising to a speech segment.
pub fn denoise_segment(audio: &[f32], noise_reduce: bool) -> Vec<f32> {
    if !noise_reduce || audio.is_empty() {
        return audio.to_vec();
    }

    let mut denoiser = DenoiseState::new();
    let frame_size = DenoiseState::FRAME_SIZE; // 480

    // RNNoise expects 48kHz, so we need to temporarily resample 16kHz -> 48kHz -> denoise -> 48kHz -> 16kHz
    // Simple 3x upsample for 16k->48k
    let upsampled: Vec<f32> = audio
        .iter()
        .flat_map(|&s| [s, s, s])
        .collect();

    let mut output = Vec::with_capacity(upsampled.len());
    let mut pos = 0;

    while pos + frame_size <= upsampled.len() {
        let mut out_frame = [0.0f32; 480];
        denoiser.process_frame(&mut out_frame, &upsampled[pos..pos + frame_size]);
        output.extend_from_slice(&out_frame);
        pos += frame_size;
    }

    // Handle remaining samples
    if pos < upsampled.len() {
        let mut frame = [0.0f32; 480];
        let remaining = &upsampled[pos..];
        frame[..remaining.len()].copy_from_slice(remaining);
        let mut out_frame = [0.0f32; 480];
        denoiser.process_frame(&mut out_frame, &frame);
        output.extend_from_slice(&out_frame[..remaining.len()]);
    }

    // Downsample 48kHz -> 16kHz (take every 3rd sample)
    let mut result: Vec<f32> = output.iter().step_by(3).copied().collect();

    // Re-normalize after denoising
    normalize_audio(&mut result, 0.9);

    result
}
