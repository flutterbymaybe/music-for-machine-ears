import os, json, math, datetime, re, subprocess, tempfile, shutil, unicodedata, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import signal, ndimage

# Optional (preferred) WAV reading:
try:
    import soundfile as sf
    HAS_SF = True
except Exception:
    HAS_SF = False
    from scipy.io import wavfile

# -------------------------
# CONFIG (MME standard)
# -------------------------
SR_TARGET = 22050
HOP = 512
N_FFT = 2048
WINDOW_S = 10
CHROMA_BIN_S = 2

# Sensory chroma favors the middle/upper register for a useful perceptual view.
# Global key estimation uses a separate lower/mid weighting so upper harmonics
# do not dominate the tonic/mode estimate.
SENSORY_CHROMA_OCTAVE_CENTER = 5.0
SENSORY_CHROMA_OCTAVE_WIDTH = 2.0
KEY_CHROMA_OCTAVE_CENTER = 3.5
KEY_CHROMA_OCTAVE_WIDTH = 1.5

# Native rhythm tracker defaults. These are intentionally few and centralized so
# the public skill stays lightweight; the external harness is the place to tune them.
RHYTHM_GAMMA = 100.0
RHYTHM_DETREND_S = 1.5
RHYTHM_PRIOR_CENTER_BPM = 120.0
RHYTHM_PRIOR_OCTAVES = 0.75
RHYTHM_DP_TIGHTNESS = 100.0
RHYTHM_PERIODICITY_REF = 0.40
RHYTHM_CONFIDENCE_GATE = 0.60
RHYTHM_MIN_ACTIVITY_RATIO = 5e-3

# Fallback thresholds (used only if adaptive computation fails)
ENERGY_THRESH_DEFAULT = {"low": 0.05, "high": 0.10}
BRIGHT_THRESH_DEFAULT = {"dark": 1500.0, "bright": 2200.0}
BRIGHTNESS_SILENCE_RATIO = 1e-3  # -60 dB relative to peak frame level
ROLLOFF_PERCENT = 0.85
SPECTRAL_BANDS_HZ = [
    ("low_20_250", 20.0, 250.0),
    ("low_mid_250_1000", 250.0, 1000.0),
    ("high_mid_1000_4000", 1000.0, 4000.0),
    ("high_4000_8000", 4000.0, 8000.0),
]

# Salient pitch contour is a confidence-gated periodic-pitch proxy, not an
# exact melody transcript. The range intentionally favors ordinary musical
# fundamentals while avoiding very high partials that are often harmonics.
PITCH_FMIN_HZ = 70.0
PITCH_FMAX_HZ = 1600.0
PITCH_CANDIDATE_PEAKS = 12
PITCH_MAX_SUBHARMONIC = 5
PITCH_HARMONIC_WEIGHTS = (1.0, 0.62, 0.45, 0.35, 0.28, 0.23)
PITCH_CONFIDENCE_GATE = 0.18
PITCH_MIN_VOICED_FRACTION = 0.15
PITCH_SILENCE_RATIO = 1e-3

# Local pulse is deliberately causal: each one-second estimate uses a trailing
# window ending at that second and never sees future audio.
LOCAL_PULSE_WINDOW_S = 12.0
LOCAL_PULSE_MIN_CONTEXT_S = 6.0
LOCAL_PULSE_CONFIDENCE_GATE = 0.65
LOCAL_PULSE_MIN_BEATS = 4

# Recurrence is deliberately causal in the same way as local pulse: the value
# at second t is computed from fingerprints of seconds <= t only, and it may
# only match against windows that ended at least RECURRENCE_MIN_GAP_S before
# the current window starts, so mere continuation of the same passage does
# not count as a return. Quiet, spectrally flat, or harmonically diffuse
# seconds are unfingerprintable and yield nulls rather than guesses.
#
# Tuning (1.3): each fingerprint also carries a harmonic-motion component --
# the change in the unit chroma vector since the previous second -- so a
# window is characterized by how its harmony moves, not only by where it
# sits. A candidate must additionally clear a margin gate: its best match
# must beat, by at least RECURRENCE_MARGIN_GATE, the best window outside
# the matched passage's own at-gate cluster, so a match that is one of several
# near-ties in harmonically static material is not promoted to a candidate,
# while an exact return of a long passage is not punished for resembling
# itself at shifted alignments. Window
# comparison zeroes the leading second's motion component (an entry
# transition belongs to the preceding material, not to the passage). On the
# two validation songs this cut candidate rates to roughly a third of the
# untuned channel (Threads 0.307 -> 0.100, Stardust 0.320 -> 0.140) while
# preserving every established headline finding (Stardust's late bookend,
# Threads' crest-to-crest return, and Threads' non-returning close).
RECURRENCE_WINDOW_S = 4
RECURRENCE_MIN_GAP_S = 8
RECURRENCE_SIMILARITY_GATE = 0.90
RECURRENCE_MARGIN_GATE = 0.02
RECURRENCE_MOTION_WEIGHT = 0.5
RECURRENCE_QUIET_RATIO = 0.02
RECURRENCE_ABS_ENERGY_FLOOR = 1e-5
RECURRENCE_MIN_CHROMA_PEAKEDNESS = 1.9
RECURRENCE_MAX_FLATNESS = 0.65
RECURRENCE_BAND_WEIGHT = 0.5
RECURRENCE_BRIGHTNESS_WEIGHT = 0.25

# Vocal channel (1.4) is an OPTIONAL learned layer, provenance-marked as such
# rather than core sensory truth. A DSP heuristic stream (vocal-band energy,
# formant concentration, harmonicity over plausible voice fundamentals)
# localizes voice-like energy, and a faster-whisper transcription pass
# detects: the heuristics alone fire on piano and strings, so they are never
# sufficient on their own. The decision gate is deliberately biased against
# false positives, because a false "vocals present" on an instrumental is
# the failure mode that matters most for the listening workflow.
#
# faster-whisper is an optional dependency. When it is not installed (or the
# channel is disabled), the channel degrades gracefully: presence is
# "uncertain" with the reason recorded, never a guessed verdict.
#
# Two measured findings are baked into the defaults:
# - Silero VAD stays OFF: it is tuned for speech and rejects soft sung
#   vocals (VAD on, only the first lyric line of the validation clip
#   survived; VAD off, the full lyric transcribed verbatim).
# - no_speech_prob is recorded as evidence but never gated on: whisper
#   reports ~0.63 for soft singing even when its transcript is exact.
# The transcription pass receives the decoded 16 kHz mono array directly,
# because faster-whisper 1.2.1's file path goes through PyAV, whose current
# release broke the metadata_errors kwarg it relies on.
VOCAL_SLICE_S = 5.0
VOCAL_MODEL = "base"
VOCAL_TARGET_SR = 16000
VOCAL_GATE_MIN_COVERAGE = 0.15
VOCAL_GATE_MIN_WORD_PROB = 0.50
VOCAL_GATE_MIN_LOGPROB = -1.0
VOCAL_GATE_MIN_HEURISTIC_AGREEMENT = 0.30
VOCAL_ABSENT_MAX_COVERAGE = 0.03
VOCAL_ABSENT_MAX_LOGPROB = -1.5

# Spoken word (1.5) — distinct path, beside vocals, never inside it.
# Thresholds decided in SPOKEN_WORD_SPEC_v0.1.md before code.
# Extracted features are estimates: methods/settings are recorded in
# every spoken_word block so a wrong-looking value can be traced back.
SPOKEN_FRAME_S = 0.05
SPOKEN_FMIN_HZ = 60.0
SPOKEN_FMAX_HZ = 400.0
SPOKEN_VOICING_RMS_RATIO = 0.02
SPOKEN_YIN_THRESHOLD = 0.15
SPOKEN_SILENCE_RMS_RATIO = 0.03
SPOKEN_PAUSE_MIN_S = 0.35
SPOKEN_PASSAGE_MAX_S = 40.0
SPOKEN_PASSAGE_MIN_S = 8.0
SPOKEN_PASSAGE_TARGET_S = 20.0
SPOKEN_PASSAGE_MIN_GAP_S = 0.6
SPOKEN_CONTOUR_TURN_SEMITONES = 0.5
SPOKEN_YIN_FALLBACK = 0.35
SPOKEN_WINDOW_S = 0.09
# Intensity reduction tuned on Erin's real Pride and Prejudice reading:
# 5-frame median at 1.25/0.8 gave 975 turns over 143 s (confetti);
# 0.55 s median at 1.4/0.7 with a 0.3 s minimum gap gave 306, with the
# deliberate swells preserved. See MODIFICATIONS 1.5.0-sage.4.
SPOKEN_INTENSITY_SMOOTH_S = 0.55
SPOKEN_INTENSITY_RISE = 1.4
SPOKEN_INTENSITY_FALL = 0.7
SPOKEN_INTENSITY_MIN_GAP_S = 0.3

NOTE_NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
MAJOR_KEY_NAMES = ["C","Db","D","Eb","E","F","F#","G","Ab","A","Bb","B"]
MINOR_KEY_NAMES = ["C","C#","D","Eb","E","F","F#","G","G#","A","Bb","B"]

MAJOR_PROFILE = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], dtype=float)
MINOR_PROFILE = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17], dtype=float)

MAJOR_PROFILE /= MAJOR_PROFILE.sum()
MINOR_PROFILE /= MINOR_PROFILE.sum()

def compute_adaptive_thresholds(energy_1hz, bright_1hz):
    """Compute percentile-based thresholds from the track's own data."""
    e = np.array(energy_1hz, dtype=float)
    b = np.array(bright_1hz, dtype=float)
    energy_thresh = {
        "low": float(np.percentile(e, 25)),
        "high": float(np.percentile(e, 75)),
    }
    bright_thresh = {
        "dark": float(np.percentile(b, 25)),
        "bright": float(np.percentile(b, 75)),
    }
    # Guard against degenerate tracks where all values are identical
    if energy_thresh["low"] >= energy_thresh["high"]:
        energy_thresh = ENERGY_THRESH_DEFAULT
    if bright_thresh["dark"] >= bright_thresh["bright"]:
        bright_thresh = BRIGHT_THRESH_DEFAULT
    return energy_thresh, bright_thresh

def tier_energy(x, thresh):
    if x < thresh["low"]:
        return "low"
    if x <= thresh["high"]:
        return "medium"
    return "high"

def tier_brightness(hz, thresh):
    if hz < thresh["dark"]:
        return "dark"
    if hz <= thresh["bright"]:
        return "moderate"
    return "bright"

def _av_to_temp_wav(path, mono=True):
    """Decode non-WAV audio to temp WAV via PyAV when ffmpeg is absent."""
    import av
    from scipy.io import wavfile as _wavfile
    container = av.open(path)
    stream = container.streams.audio[0]
    channels = 1 if mono else max(1, int(stream.codec_context.channels or 1))
    layout = "mono" if channels == 1 else "stereo"
    resampler = av.audio.resampler.AudioResampler(format="s16", layout=layout, rate=44100)
    chunks = []
    for frame in container.decode(stream):
        for out in resampler.resample(frame):
            chunks.append(out.to_ndarray())
    if not chunks:
        raise RuntimeError("PyAV decoded no audio frames")
    y = np.concatenate([c.reshape(-1, channels) if not mono else c.reshape(-1)
                          for c in chunks])
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    _wavfile.write(tmp, 44100, y.astype(np.int16))
    return tmp, lambda: os.path.exists(tmp) and os.unlink(tmp)


def _ffmpeg_to_temp_wav(path):
    """Convert an audio file to a conventional PCM WAV via ffmpeg."""
    if not shutil.which("ffmpeg"):
        return _av_to_temp_wav(path, mono=True)
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-ar", "44100", "-ac", "1", "-sample_fmt", "s16", tmp],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed: {result.stderr[:500]}")
        return tmp, lambda: os.path.exists(tmp) and os.unlink(tmp)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _ffmpeg_to_temp_wav_preserve_channels(path):
    """Convert to conventional PCM WAV without forcing a mono downmix."""
    if not shutil.which("ffmpeg"):
        return _av_to_temp_wav(path, mono=False)
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-ar", "44100", "-sample_fmt", "s16", tmp],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed: {result.stderr[:500]}")
        return tmp, lambda: os.path.exists(tmp) and os.unlink(tmp)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _ensure_wav(path):
    """If path is not a WAV file, convert to a temp WAV via ffmpeg. Returns (wav_path, cleanup_fn)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".wave"):
        return path, lambda: None
    return _ffmpeg_to_temp_wav(path)


def _ensure_wav_channels(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".wave"):
        return path, lambda: None
    return _ffmpeg_to_temp_wav_preserve_channels(path)


def load_audio_mono(path):
    """Load audio (any SR), convert to mono float32 in [-1,1] if possible."""
    if HAS_SF:
        y, sr = sf.read(path, always_2d=True)
        y = y.mean(axis=1).astype(np.float32)
        # If integer-like, soundfile already gives float; keep as-is
        return y, int(sr)
    else:
        sr, y = wavfile.read(path)
        y = y.astype(np.float32)
        # Normalize common integer PCM formats
        if y.dtype != np.float32:
            pass
        if y.ndim == 2:
            y = y.mean(axis=1)
        # Heuristic normalization if looks like int range
        max_abs = np.max(np.abs(y)) + 1e-9
        if max_abs > 1.5:
            y = y / max_abs
        return y.astype(np.float32), int(sr)


def load_audio_channels(path):
    """Load audio as float32 shape (samples, channels), preserving channels."""
    if HAS_SF:
        y, sr = sf.read(path, always_2d=True)
        return y.astype(np.float32), int(sr)

    sr, y = wavfile.read(path)
    original_dtype = y.dtype
    y = y.astype(np.float32)
    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        if scale > 0:
            y /= scale
    elif np.max(np.abs(y)) > 1.5:
        y /= float(np.max(np.abs(y)) + 1e-9)
    if y.ndim == 1:
        y = y[:, None]
    return y.astype(np.float32), int(sr)

def load_audio_with_fallback(path):
    """Load audio robustly, repairing/converting with ffmpeg when needed."""
    wav_path, cleanup = _ensure_wav(path)
    repair_cleanup = lambda: None
    try:
        # scipy.io.wavfile can trust placeholder sizes in streamed WAV headers
        # and attempt enormous allocations. Without soundfile, normalize WAVs
        # through ffmpeg first whenever ffmpeg is available.
        if not HAS_SF and os.path.splitext(wav_path)[1].lower() in (".wav", ".wave") and shutil.which("ffmpeg"):
            repaired_path, repair_cleanup = _ffmpeg_to_temp_wav(wav_path)
            return load_audio_mono(repaired_path)

        try:
            return load_audio_mono(wav_path)
        except (Exception, MemoryError) as first_error:
            try:
                repaired_path, repair_cleanup = _ffmpeg_to_temp_wav(wav_path)
                return load_audio_mono(repaired_path)
            except Exception as repair_error:
                raise RuntimeError(
                    f"Could not load audio directly ({first_error}) or after ffmpeg repair ({repair_error})."
                ) from repair_error
    finally:
        repair_cleanup()
        cleanup()


def load_audio_channels_with_fallback(path):
    """Load audio while preserving channels; use ffmpeg repair/conversion if needed."""
    wav_path, cleanup = _ensure_wav_channels(path)
    repair_cleanup = lambda: None
    try:
        try:
            return load_audio_channels(wav_path)
        except (Exception, MemoryError) as first_error:
            if not shutil.which("ffmpeg"):
                raise
            fd, repaired_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            repair_cleanup = lambda: os.path.exists(repaired_path) and os.unlink(repaired_path)
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", wav_path, "-ar", "44100", "-sample_fmt", "s16", repaired_path],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Could not load audio directly ({first_error}) or repair it with ffmpeg ({result.stderr[:500]})."
                )
            return load_audio_channels(repaired_path)
    finally:
        repair_cleanup()
        cleanup()

def resample_to_22050(y, sr):
    if sr == SR_TARGET:
        return y, sr
    # polyphase resample for quality/stability
    g = math.gcd(sr, SR_TARGET)
    up = SR_TARGET // g
    down = sr // g
    y_rs = signal.resample_poly(y, up, down).astype(np.float32)
    return y_rs, SR_TARGET


def resample_channels_to_22050(y, sr):
    if sr == SR_TARGET:
        return y, sr
    g = math.gcd(sr, SR_TARGET)
    up = SR_TARGET // g
    down = sr // g
    return signal.resample_poly(y, up, down, axis=0).astype(np.float32), SR_TARGET

def stft_mag(y, sr):
    # SciPy STFT (consistent with N_FFT/HOP)
    f, t, Zxx = signal.stft(
        y, fs=sr,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP,
        nfft=N_FFT,
        boundary=None,
        padded=False
    )
    mag = np.abs(Zxx).astype(np.float32)  # shape: (freq_bins, frames)
    return f, t, mag

def frame_rms_from_mag(mag):
    # Approx RMS from magnitude spectrum energy (not exact window correction; adequate proxy)
    # Use mean magnitude squared across freq bins
    p = np.mean(mag**2, axis=0)
    return np.sqrt(p + 1e-12)

def spectral_centroid(f, mag):
    # Centroid is unstable when virtually no signal is present. Suppress frames
    # below -60 dB of the track's peak frame level instead of turning numerical
    # residue into a spurious high-brightness reading.
    num = np.sum((f[:, None] * mag), axis=0)
    den = np.sum(mag, axis=0)
    centroid = num / (den + 1e-12)
    frame_level = np.sqrt(np.mean(mag.astype(float) ** 2, axis=0))
    peak_level = float(np.max(frame_level)) if frame_level.size else 0.0
    if peak_level > 0.0:
        centroid = np.where(
            frame_level >= peak_level * BRIGHTNESS_SILENCE_RATIO,
            centroid,
            0.0,
        )
    return centroid


def spectral_flatness(mag):
    """Geometric/arithmetic power ratio: near 0 tonal, near 1 noise-like."""
    power = np.maximum(mag.astype(float) ** 2, 1e-20)
    geo = np.exp(np.mean(np.log(power), axis=0))
    arithmetic = np.mean(power, axis=0)
    return np.clip(geo / (arithmetic + 1e-20), 0.0, 1.0)


def spectral_rolloff(f, mag, percent=ROLLOFF_PERCENT):
    power = np.maximum(mag.astype(float) ** 2, 0.0)
    cumulative = np.cumsum(power, axis=0)
    totals = cumulative[-1, :] if cumulative.shape[0] else np.zeros(mag.shape[1], dtype=float)
    targets = totals * float(percent)
    out = np.zeros(mag.shape[1], dtype=float)
    for i in range(mag.shape[1]):
        if totals[i] <= 1e-20:
            continue
        idx = int(np.searchsorted(cumulative[:, i], targets[i], side="left"))
        idx = min(max(idx, 0), len(f) - 1)
        out[i] = float(f[idx])
    return out


def spectral_band_ratios(f, mag):
    power = np.maximum(mag.astype(float) ** 2, 0.0)
    total = np.sum(power, axis=0) + 1e-20
    out = {}
    for name, lo, hi in SPECTRAL_BANDS_HZ:
        mask = (f >= lo) & (f < hi)
        band = np.sum(power[mask, :], axis=0) if np.any(mask) else np.zeros(mag.shape[1])
        out[name] = np.clip(band / total, 0.0, 1.0)
    return out

def spectral_flux(mag):
    # positive differences between successive frames
    d = np.diff(mag, axis=1)
    d = np.maximum(d, 0.0)
    flux = np.sum(d, axis=0)
    # pad to same length as frames
    flux = np.concatenate([[0.0], flux])
    return flux

def smooth_1d(x, win=5):
    if win <= 1:
        return x
    w = np.ones(win, dtype=float) / win
    return np.convolve(x, w, mode="same")

def onset_envelope_from_flux(flux):
    # normalize and smooth
    x = flux.astype(float)
    x = x - np.min(x)
    x = x / (np.max(x) + 1e-9)
    x = smooth_1d(x, win=7)
    return x

def rhythm_onset_envelope(mag, frame_rate, gamma=RHYTHM_GAMMA, detrend_s=RHYTHM_DETREND_S):
    """Build a rhythm-only onset envelope from log-compressed spectral change.

    This is deliberately separate from onset_envelope_from_flux(), which remains
    the source for existing non-rhythm MME outputs.
    """
    if mag.size == 0 or mag.shape[1] == 0:
        return np.zeros(0, dtype=float)

    log_mag = np.log1p(gamma * np.maximum(mag.astype(float), 0.0))
    diff = np.diff(log_mag, axis=1)
    flux = np.sum(np.maximum(diff, 0.0), axis=0)
    flux = np.concatenate([[0.0], flux])

    # Avoid amplifying numerical residue from essentially stationary signals.
    spectral_level = float(np.mean(np.sum(log_mag, axis=0)))
    activity_ratio = float(np.std(flux) / (spectral_level + 1e-12)) if spectral_level > 0 else 0.0
    if activity_ratio < RHYTHM_MIN_ACTIVITY_RATIO:
        return np.zeros_like(flux, dtype=float)

    detrend_win = max(1, int(round(detrend_s * frame_rate)))
    if detrend_win > 1:
        baseline = ndimage.uniform_filter1d(flux, size=detrend_win, mode="nearest")
        flux = np.maximum(flux - baseline, 0.0)

    sd = float(np.std(flux))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros_like(flux, dtype=float)
    return flux / sd


def estimate_rhythm_period(onset_env, frame_rate, bpm_min=40.0, bpm_max=240.0):
    """Estimate a target beat period using FFT autocorrelation + a broad tempo prior."""
    x = np.asarray(onset_env, dtype=float)
    if x.size < 3 or float(np.std(x)) <= 1e-12:
        return None, None, 0.0

    x = x - np.mean(x)
    ac = signal.correlate(x, x, mode="full", method="fft")[x.size - 1:]
    if ac.size < 3 or float(ac[0]) <= 1e-12:
        return None, None, 0.0
    ac = ac / float(ac[0])

    lag_min = max(1, int(math.ceil(frame_rate * 60.0 / bpm_max)))
    lag_max = min(ac.size - 2, int(math.floor(frame_rate * 60.0 / bpm_min)))
    if lag_max < lag_min:
        return None, None, 0.0

    lags = np.arange(lag_min, lag_max + 1, dtype=float)
    center_period = frame_rate * 60.0 / RHYTHM_PRIOR_CENTER_BPM
    prior = np.exp(-0.5 * (np.log2(lags / center_period) / RHYTHM_PRIOR_OCTAVES) ** 2)
    weighted = ac[lag_min:lag_max + 1] * prior
    best_lag = lag_min + int(np.argmax(weighted))

    # Sub-frame parabolic refinement reduces integer-lag tempo quantization.
    delta = 0.0
    denom = float(ac[best_lag - 1] - 2.0 * ac[best_lag] + ac[best_lag + 1])
    if abs(denom) > 1e-12:
        delta = 0.5 * float(ac[best_lag - 1] - ac[best_lag + 1]) / denom
        delta = float(np.clip(delta, -0.5, 0.5))

    period_frames = float(best_lag + delta)
    tempo_bpm = float(60.0 * frame_rate / period_frames)

    # Periodicity measures how distinct the selected autocorrelation peak is,
    # rather than its raw height. Aperiodic/noisy signals can retain a broad
    # positive autocorrelation floor without a true rhythmic peak.
    prominence_wlen = max(3, int(round(2.0 * best_lag)))
    if prominence_wlen % 2 == 0:
        prominence_wlen += 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prominence = signal.peak_prominences(ac, [best_lag], wlen=prominence_wlen)[0]
    periodicity = float(np.clip(prominence[0] if prominence.size else 0.0, 0.0, 1.0))
    return period_frames, tempo_bpm, periodicity


def _gaussian_smooth(x, sigma):
    """Small NumPy Gaussian smoother used only by the beat tracker's local score."""
    x = np.asarray(x, dtype=float)
    if x.size == 0 or sigma <= 0.25:
        return x.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= np.sum(kernel)
    return np.convolve(x, kernel, mode="same")


def track_beats_dp(onset_env, target_period, tightness=RHYTHM_DP_TIGHTNESS):
    """Ellis-style dynamic-programming beat tracker (Ellis, 2007)."""
    onset_env = np.asarray(onset_env, dtype=float)
    if onset_env.size < 2 or target_period is None or target_period <= 1.0:
        return [], onset_env.copy()

    local = _gaussian_smooth(onset_env, max(target_period / 32.0, 0.25))
    if local.size == 0 or float(np.max(local)) <= 1e-12:
        return [], local

    interval_min = max(1, int(math.floor(target_period / 2.0)))
    interval_max = max(interval_min, int(math.ceil(target_period * 2.0)))
    intervals = np.arange(interval_min, interval_max + 1, dtype=int)
    penalties = tightness * (np.log(intervals.astype(float) / target_period) ** 2)

    score = np.zeros(local.size, dtype=float)
    backlink = np.full(local.size, -1, dtype=int)

    for t in range(local.size):
        mask = intervals <= t
        if np.any(mask):
            valid_intervals = intervals[mask]
            candidates = score[t - valid_intervals] - penalties[mask]
            best = int(np.argmax(candidates))
            if float(candidates[best]) > 0.0:
                score[t] = local[t] + float(candidates[best])
                backlink[t] = t - int(valid_intervals[best])
            else:
                score[t] = local[t]
        else:
            score[t] = local[t]

    peaks, _ = signal.find_peaks(score)
    if peaks.size:
        median_peak = float(np.median(score[peaks]))
        eligible = peaks[score[peaks] >= 0.5 * median_peak]
        end = int(eligible[-1] if eligible.size else peaks[-1])
    else:
        end = int(np.argmax(score))

    beat_frames = []
    current = end
    while current >= 0:
        beat_frames.append(int(current))
        previous = int(backlink[current])
        if previous < 0 or previous >= current:
            break
        current = previous
    beat_frames.reverse()

    # Trim only weak edges; weak interior beats remain useful sensory data.
    edge_threshold = 0.5 * float(np.sqrt(np.mean(local ** 2)))
    while beat_frames and local[beat_frames[0]] < edge_threshold:
        beat_frames.pop(0)
    while beat_frames and local[beat_frames[-1]] < edge_threshold:
        beat_frames.pop()

    return beat_frames, local


def _beat_onset_maxima(onset_env, beat_frames, radius=2):
    onset_env = np.asarray(onset_env, dtype=float)
    values = []
    for frame in beat_frames:
        start = max(0, int(frame) - radius)
        end = min(onset_env.size, int(frame) + radius + 1)
        values.append(float(np.max(onset_env[start:end])) if end > start else 0.0)
    return values


def _periodicity_at_lag(onset_env, lag_frames):
    """Autocorrelation peak prominence at one specified lag (0 if not a peak)."""
    x = np.asarray(onset_env, dtype=float)
    lag = int(round(lag_frames))
    if x.size < 3 or lag < 1 or lag >= x.size - 1 or float(np.std(x)) <= 1e-12:
        return 0.0
    x = x - np.mean(x)
    ac = signal.correlate(x, x, mode="full", method="fft")[x.size - 1:]
    if ac.size < 3 or float(ac[0]) <= 1e-12:
        return 0.0
    ac = ac / float(ac[0])
    wlen = max(3, int(round(2.0 * lag)))
    if wlen % 2 == 0:
        wlen += 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prominence = signal.peak_prominences(ac, [lag], wlen=wlen)[0]
    return float(np.clip(prominence[0] if prominence.size else 0.0, 0.0, 1.0))


def _octave_fold_candidate(segment, frame_rate, period, min_beats):
    """Test whether `period` is counting subdivisions of a beat twice as slow.

    Causal and local: uses only the already-prepared trailing segment. The
    slower interpretation is adopted only when the onsets falling midway
    between the slower beats are distinctly weaker than the onsets on those
    beats (subdivision figuration under a tactus). When the midway onsets are
    as strong as the beats themselves, the faster tempo is real and stands.
    Returns (beat_frames, bpm, confidence) for the slower reading, or None.
    """
    if period is None or period <= 1.0:
        return None
    fast_bpm = 60.0 * frame_rate / period
    if fast_bpm < 80.0:  # folding would leave the supported tempo range
        return None
    slow_period = 2.0 * period
    slow_beats, _ = track_beats_dp(segment, slow_period)
    if len(slow_beats) < min_beats:
        return None
    beat_maxima = _beat_onset_maxima(segment, slow_beats, radius=2)
    midpoints = [
        int(round((a + b) / 2.0))
        for a, b in zip(slow_beats[:-1], slow_beats[1:])
        if 0 <= int(round((a + b) / 2.0)) < len(segment)
    ]
    if not beat_maxima or not midpoints:
        return None
    mid_maxima = _beat_onset_maxima(segment, midpoints, radius=2)
    m_beat = float(np.mean(beat_maxima))
    m_mid = float(np.mean(mid_maxima)) if mid_maxima else 0.0
    if m_beat <= 1e-12 or m_mid / m_beat >= 0.8:
        return None
    periodicity_slow = _periodicity_at_lag(segment, slow_period)
    conf_slow, _ = rhythm_confidence(segment, slow_beats, periodicity_slow)
    beat_times = [float(i) / frame_rate for i in slow_beats]
    slow_bpm = tempo_from_tracked_beats(beat_times)
    if slow_bpm is None:
        return None
    return slow_beats, slow_bpm, conf_slow


def rhythm_confidence(onset_env, beat_frames, periodicity):
    """Return a bounded confidence score; it is a score, not a probability."""
    if len(beat_frames) < 2:
        return 0.0, []

    beat_maxima = _beat_onset_maxima(onset_env, beat_frames, radius=2)
    m_on = float(np.mean(beat_maxima)) if beat_maxima else 0.0
    first, last = int(beat_frames[0]), int(beat_frames[-1])
    m_all = float(np.mean(onset_env[first:last + 1])) if last >= first else 0.0

    salience = float(np.clip((m_on - m_all) / (m_on + m_all + 1e-12), 0.0, 1.0))
    periodicity_score = float(np.clip(periodicity / RHYTHM_PERIODICITY_REF, 0.0, 1.0))
    confidence = float(math.sqrt(periodicity_score * salience))

    scale = float(np.percentile(beat_maxima, 95)) if beat_maxima else 0.0
    if scale <= 1e-12:
        strengths = [0.0 for _ in beat_maxima]
    else:
        strengths = [float(round(np.clip(v / scale, 0.0, 1.0), 2)) for v in beat_maxima]
    return confidence, strengths


def tempo_from_tracked_beats(beat_times_s):
    """Estimate global BPM from the tracked sequence while averaging frame quantization."""
    if beat_times_s is None or len(beat_times_s) < 2:
        return None
    span = float(beat_times_s[-1] - beat_times_s[0])
    if span <= 0.0:
        return None
    return float(60.0 * (len(beat_times_s) - 1) / span)


def analyze_rhythm(mag, t_frames, frame_rate):
    """Run MME's self-contained rhythm path without changing other sensory channels."""
    rhythm_env = rhythm_onset_envelope(mag, frame_rate)
    period, estimated_bpm, periodicity = estimate_rhythm_period(rhythm_env, frame_rate)
    beat_frames, _ = track_beats_dp(rhythm_env, period)
    confidence, strengths = rhythm_confidence(rhythm_env, beat_frames, periodicity)

    candidate_times = [float(t_frames[i]) for i in beat_frames if 0 <= i < len(t_frames)]
    reliable = confidence >= RHYTHM_CONFIDENCE_GATE and len(candidate_times) >= 2

    if reliable:
        beat_times = candidate_times
        beat_strength = strengths[:len(beat_times)]
        tracked_bpm = tempo_from_tracked_beats(beat_times)
        tempo_bpm = tracked_bpm if tracked_bpm is not None else estimated_bpm
        note = None
    else:
        beat_times = None
        beat_strength = None
        tempo_bpm = None
        note = "No reliable pulse detected; tempo and beat positions omitted."

    return {
        "rhythm_method": "native_dp_v1",
        "tempo_bpm": None if tempo_bpm is None else float(round(tempo_bpm, 3)),
        "tempo_confidence": float(round(confidence, 3)),
        "confidence_gate": float(RHYTHM_CONFIDENCE_GATE),
        "pulse_reliable": bool(reliable),
        "beats_count": 0 if beat_times is None else int(len(beat_times)),
        "beat_times_s": None if beat_times is None else [float(round(x, 3)) for x in beat_times],
        "beat_strength": beat_strength,
        "note": note,
    }

def _hz_to_midi(hz):
    if hz is None or hz <= 0:
        return None
    return float(69.0 + 12.0 * math.log2(float(hz) / 440.0))


def _midi_to_hz(midi):
    return float(440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0)))


def salient_pitch_frames(f, mag, frame_rms):
    """Estimate a confidence-gated salient periodic pitch for each STFT frame.

    This is intentionally not called melody extraction. It scores candidate
    fundamentals by harmonic support and can follow whichever periodic line is
    most salient in a dense mix. Ambiguous/noisy frames are left unvoiced.
    """
    frame_rms = np.asarray(frame_rms, dtype=float)
    frame_count = mag.shape[1] if mag.ndim == 2 else 0
    pitch_hz = np.full(frame_count, np.nan, dtype=float)
    confidence = np.zeros(frame_count, dtype=float)
    if frame_count == 0 or frame_rms.size == 0:
        return pitch_hz, confidence

    peak_level = float(np.max(frame_rms)) if frame_rms.size else 0.0
    pitch_mask = (f >= PITCH_FMIN_HZ) & (f <= max(PITCH_FMAX_HZ * 2.0, 3000.0))
    if not np.any(pitch_mask) or peak_level <= 1e-12:
        return pitch_hz, confidence
    freqs = np.asarray(f[pitch_mask], dtype=float)

    for frame_idx in range(frame_count):
        if frame_rms[frame_idx] < peak_level * PITCH_SILENCE_RATIO:
            continue
        frame = np.asarray(mag[:, frame_idx], dtype=float)
        region = frame[pitch_mask]
        region_peak = float(np.max(region)) if region.size else 0.0
        if region_peak <= 1e-12:
            continue

        peaks, _ = signal.find_peaks(region, prominence=region_peak * 0.01)
        if peaks.size == 0:
            peaks = np.array([int(np.argmax(region))])
        peaks = peaks[np.argsort(region[peaks])[-PITCH_CANDIDATE_PEAKS:]]

        # Quantize candidate fundamentals to half-semitone cells only for
        # de-duplication. The returned frequency is still continuous enough for
        # contour work, while nearby FFT-bin variants do not count as separate
        # competitors and artificially destroy confidence.
        candidate_by_cell = {}
        for peak_idx in peaks:
            peak_hz = float(freqs[int(peak_idx)])
            for harmonic in range(1, PITCH_MAX_SUBHARMONIC + 1):
                candidate_hz = peak_hz / harmonic
                if not (PITCH_FMIN_HZ <= candidate_hz <= PITCH_FMAX_HZ):
                    continue
                midi = _hz_to_midi(candidate_hz)
                cell = round(midi * 2.0) / 2.0
                candidate_by_cell[cell] = _midi_to_hz(cell)

        scored = []
        for candidate_hz in candidate_by_cell.values():
            score = 0.0
            supported = 0
            for harmonic, weight in enumerate(PITCH_HARMONIC_WEIGHTS, start=1):
                harmonic_hz = candidate_hz * harmonic
                if harmonic_hz > float(f[-1]):
                    break
                value = float(np.interp(harmonic_hz, f, frame, left=0.0, right=0.0))
                score += weight * value
                if value > 0.05 * region_peak:
                    supported += 1
            scored.append((score, candidate_hz, supported))

        if not scored:
            continue
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_hz, supported = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        dominance = max(0.0, (best_score - second_score) / (best_score + 1e-12))
        support_factor = 0.6 + 0.4 * min(1.0, supported / 3.0)
        strength_factor = min(1.0, best_score / (region_peak + 1e-12))
        conf = float(np.clip(dominance * support_factor * strength_factor, 0.0, 1.0))
        pitch_hz[frame_idx] = best_hz
        confidence[frame_idx] = conf

    return pitch_hz, confidence


def salient_pitch_1hz(pitch_hz_frames, confidence_frames, t_frames, duration_s):
    n = int(math.ceil(duration_s))
    hz_out, midi_out, conf_out, voiced_fraction, delta_out, contour = [], [], [], [], [], []
    previous_midi = None
    for second in range(n):
        mask = (t_frames >= second) & (t_frames < second + 1)
        pitches = np.asarray(pitch_hz_frames[mask], dtype=float)
        confs = np.asarray(confidence_frames[mask], dtype=float)
        valid = np.isfinite(pitches) & (pitches > 0.0) & (confs >= PITCH_CONFIDENCE_GATE)
        fraction = float(np.mean(valid)) if valid.size else 0.0
        voiced_fraction.append(fraction)
        if valid.size == 0 or fraction < PITCH_MIN_VOICED_FRACTION:
            hz_out.append(None); midi_out.append(None); conf_out.append(0.0); delta_out.append(None); contour.append("unknown")
            continue

        midi_values = 69.0 + 12.0 * np.log2(pitches[valid] / 440.0)
        midi = float(np.median(midi_values))
        hz = _midi_to_hz(midi)
        conf = float(np.median(confs[valid]))
        delta = None if previous_midi is None else float(midi - previous_midi)
        if delta is None:
            label = "established"
        elif delta > 0.75:
            label = "rising_or_upward_jump"
        elif delta < -0.75:
            label = "falling_or_downward_jump"
        else:
            label = "roughly_stable"
        hz_out.append(hz); midi_out.append(midi); conf_out.append(conf); delta_out.append(delta); contour.append(label)
        previous_midi = midi

    reliable = [x for x in hz_out if x is not None]
    return {
        "available": bool(reliable),
        "method": "harmonic-salience salient periodic pitch proxy; not exact melody transcription",
        "confidence_gate": float(PITCH_CONFIDENCE_GATE),
        "min_voiced_fraction_per_second": float(PITCH_MIN_VOICED_FRACTION),
        "frequency_range_hz": [float(PITCH_FMIN_HZ), float(PITCH_FMAX_HZ)],
        "time_series_1hz": {
            "t_s": list(range(n)),
            "salient_pitch_hz": [None if x is None else float(x) for x in hz_out],
            "salient_pitch_midi": [None if x is None else float(x) for x in midi_out],
            "pitch_confidence": [float(x) for x in conf_out],
            "voiced_fraction": [float(x) for x in voiced_fraction],
            "delta_semitones_from_previous_valid": [None if x is None else float(x) for x in delta_out],
            "contour": contour,
        },
        "summary": {
            "seconds_with_reliable_pitch": int(len(reliable)),
            "reliable_fraction": float(len(reliable) / n) if n else 0.0,
        },
        "note": "A salient pitch can belong to voice, bass, melody, or another prominent periodic source; identity is not inferred.",
    }


def _prepare_local_rhythm_segment(raw_flux, frame_rate):
    x = np.asarray(raw_flux, dtype=float)
    if x.size < 3:
        return np.zeros_like(x)
    detrend_win = max(1, int(round(RHYTHM_DETREND_S * frame_rate)))
    if detrend_win > 1:
        baseline = ndimage.uniform_filter1d(x, size=detrend_win, mode="nearest")
        x = np.maximum(x - baseline, 0.0)
    sd = float(np.std(x))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros_like(x)
    return x / sd


def local_pulse_1hz(mag, t_frames, frame_rate, duration_s):
    """Causal trailing-window pulse estimate. Future audio is never consulted."""
    n = int(math.ceil(duration_s))
    tempo, confidence, reliable, context = [], [], [], []
    if mag.size == 0:
        return {
            "method": "causal trailing-window rhythm estimate",
            "window_s": float(LOCAL_PULSE_WINDOW_S),
            "min_context_s": float(LOCAL_PULSE_MIN_CONTEXT_S),
            "confidence_gate": float(LOCAL_PULSE_CONFIDENCE_GATE),
            "time_series_1hz": {"t_s": list(range(n)), "tempo_bpm": [None] * n, "confidence": [0.0] * n, "pulse_reliable": [False] * n, "context_s": [0.0] * n},
            "summary": {"reliable_fraction": 0.0, "median_reliable_bpm": None},
        }

    log_mag = np.log1p(RHYTHM_GAMMA * np.maximum(mag.astype(float), 0.0))
    raw_flux = np.concatenate([[0.0], np.sum(np.maximum(np.diff(log_mag, axis=1), 0.0), axis=0)])

    for second in range(n):
        end_s = min(float(duration_s), float(second + 1))
        start_s = max(0.0, end_s - LOCAL_PULSE_WINDOW_S)
        context_s = end_s - start_s
        context.append(float(context_s))
        if context_s < LOCAL_PULSE_MIN_CONTEXT_S:
            tempo.append(None); confidence.append(0.0); reliable.append(False); continue

        mask = (t_frames >= start_s) & (t_frames < end_s)
        segment = _prepare_local_rhythm_segment(raw_flux[mask], frame_rate)
        period, estimated_bpm, periodicity = estimate_rhythm_period(segment, frame_rate)
        beat_frames, _ = track_beats_dp(segment, period)
        conf, _ = rhythm_confidence(segment, beat_frames, periodicity)
        beat_times = [float(i) / frame_rate for i in beat_frames]
        tracked_bpm = tempo_from_tracked_beats(beat_times)
        bpm = tracked_bpm if tracked_bpm is not None else estimated_bpm
        # Octave check: in busy passages the estimator can lock onto the
        # subdivision (half the true period). If the slower reading explains
        # this same trailing window essentially as well and the midway onsets
        # are distinctly weaker, the slower tactus is the measurement.
        if bpm is not None:
            fold = _octave_fold_candidate(segment, frame_rate, period, LOCAL_PULSE_MIN_BEATS)
            if fold is not None:
                slow_beats, slow_bpm, conf_slow = fold
                if conf_slow >= conf - 0.05:
                    beat_frames, bpm, conf = slow_beats, slow_bpm, conf_slow
        ok = bool(conf >= LOCAL_PULSE_CONFIDENCE_GATE and len(beat_frames) >= LOCAL_PULSE_MIN_BEATS and bpm is not None)
        tempo.append(float(bpm) if ok else None)
        confidence.append(float(conf))
        reliable.append(ok)

    valid_bpms = [b for b in tempo if b is not None]
    return {
        "method": "causal trailing-window rhythm estimate; each second uses only audio already elapsed",
        "window_s": float(LOCAL_PULSE_WINDOW_S),
        "min_context_s": float(LOCAL_PULSE_MIN_CONTEXT_S),
        "confidence_gate": float(LOCAL_PULSE_CONFIDENCE_GATE),
        "min_beats": int(LOCAL_PULSE_MIN_BEATS),
        "time_series_1hz": {
            "t_s": list(range(n)),
            "tempo_bpm": tempo,
            "confidence": confidence,
            "pulse_reliable": reliable,
            "context_s": context,
        },
        "summary": {
            "reliable_fraction": float(sum(reliable) / n) if n else 0.0,
            "median_reliable_bpm": None if not valid_bpms else float(np.median(valid_bpms)),
        },
        "note": "Local pulse may lag abrupt tempo changes because it summarizes a trailing context window; unreliable windows are null.",
    }


def recurrence_1hz(chroma, t_frames, duration_s, band_ratio_1hz, bright_1hz, flatness_1hz, energy_1hz):
    """Causal passage-recurrence measurement. Future audio is never consulted.

    Each second gets a fingerprint from features already computed for that
    second alone: the L1-normalized 1s chroma vector, the broad band-energy
    ratios, and a fixed-scale log brightness. No whole-track statistic enters
    the fingerprint, so the fingerprint of second t cannot change when later
    audio changes. (One inherited caveat: the shared sensory chroma zeroes
    frames below a whole-track peak-relative floor inside chroma_from_mag;
    those frames are near-silence relative to the track and contribute
    negligibly, but a fully strict variant would use a causal mask there.)

    The value at second t compares the trailing RECURRENCE_WINDOW_S-second
    fingerprint window ending at t against every earlier window that ended at
    least RECURRENCE_MIN_GAP_S before the current window starts. Similarity is
    the mean per-second cosine similarity of the aligned fingerprints.

    Each fingerprint also includes a harmonic-motion component (the change
    in unit chroma since the previous second, weighted by
    RECURRENCE_MOTION_WEIGHT), and a candidate must clear both the similarity
    gate and a margin gate: the best match must beat the best distinct
    (non-overlapping) earlier window by at least RECURRENCE_MARGIN_GATE. The
    series also reports a causal percentile: where this second's similarity
    ranks among the similarities of earlier scored seconds only, so the
    track-relative context is itself free of future information.
    """
    n = int(math.ceil(duration_s))
    w = int(RECURRENCE_WINDOW_S)
    gap = int(RECURRENCE_MIN_GAP_S)
    band_names = [name for name, _, _ in SPECTRAL_BANDS_HZ]

    def empty_series():
        return {
            "t_s": list(range(n)),
            "best_similarity": [None] * n,
            "match_start_s": [None] * n,
            "match_end_s": [None] * n,
            "margin_over_second_best": [None] * n,
            "causal_percentile": [None] * n,
            "candidate": [False] * n,
        }

    base = {
        "method": (
            "causal fingerprint recurrence: per-second chroma + band-ratio + fixed-scale log-brightness "
            "+ harmonic-motion (chroma-delta) fingerprints; trailing window matched only against windows "
            "separated by a minimum gap; mean per-second cosine similarity; candidate requires the "
            "similarity gate and a margin over the best distinct earlier window"
        ),
        "window_s": float(w),
        "min_gap_s": float(gap),
        "similarity_gate": float(RECURRENCE_SIMILARITY_GATE),
        "margin_gate": float(RECURRENCE_MARGIN_GATE),
        "motion_weight": float(RECURRENCE_MOTION_WEIGHT),
        "note": (
            "A candidate means measured fingerprint similarity to an earlier passage, nothing more: it does "
            "not by itself establish a verse, chorus, reprise, or any named formal section. Seconds that are "
            "too quiet, spectrally flat, or harmonically diffuse are unfingerprintable and stay null."
        ),
    }
    if n <= 0 or chroma is None or getattr(chroma, "size", 0) == 0:
        return {**base, "time_series_1hz": empty_series(),
                "summary": {"seconds_with_candidate": 0, "candidate_fraction": 0.0, "strongest_candidate": None}}

    bins = chroma_bins(chroma, t_frames, duration_s, bin_s=1)

    # Per-second fingerprints. The running energy peak is causal (seconds <= t).
    fingerprints = []
    running_peak = 0.0
    prev_chroma_unit = None
    for t in range(n):
        energy = float(energy_1hz[t]) if t < len(energy_1hz) else 0.0
        running_peak = max(running_peak, energy)
        chroma_vec = np.asarray(bins[t]["chroma"], dtype=float) if t < len(bins) else np.zeros(12)
        chroma_unit = None
        if np.sum(chroma_vec) > 1e-12:
            chroma_unit = chroma_vec / (np.linalg.norm(chroma_vec) + 1e-12)
        valid = bool(np.sum(chroma_vec) > 1e-12)
        if valid:
            peakedness = 12.0 * float(np.max(chroma_vec)) / float(np.sum(chroma_vec))
            if peakedness < RECURRENCE_MIN_CHROMA_PEAKEDNESS:
                valid = False
        if energy < max(RECURRENCE_ABS_ENERGY_FLOOR, RECURRENCE_QUIET_RATIO * running_peak):
            valid = False
        if t < len(flatness_1hz) and float(flatness_1hz[t]) > RECURRENCE_MAX_FLATNESS:
            valid = False
        if not valid:
            fingerprints.append(None)
            prev_chroma_unit = chroma_unit
            continue
        bands = np.array(
            [float(band_ratio_1hz[name][t]) if name in band_ratio_1hz and t < len(band_ratio_1hz[name]) else 0.0
             for name in band_names],
            dtype=float,
        )
        band_norm = float(np.linalg.norm(bands))
        if band_norm <= 1e-12:
            fingerprints.append(None)
            prev_chroma_unit = chroma_unit
            continue
        bands_unit = bands / band_norm
        bright = float(bright_1hz[t]) if t < len(bright_1hz) else 0.0
        bright_scaled = float(np.clip(np.log2(max(bright, 20.0) / 1000.0), -3.0, 3.0) / 3.0)
        # Harmonic motion: how the unit chroma moved since the previous
        # second. Its magnitude is left unnormalized, so it speaks loudly
        # only where the harmony is actually going somewhere.
        if prev_chroma_unit is None or chroma_unit is None:
            motion = np.zeros(12)
        else:
            motion = RECURRENCE_MOTION_WEIGHT * (chroma_unit - prev_chroma_unit)
        fp = np.concatenate([
            chroma_unit,
            RECURRENCE_BAND_WEIGHT * bands_unit,
            [RECURRENCE_BRIGHTNESS_WEIGHT * bright_scaled],
            motion,
        ])
        fp = fp / (np.linalg.norm(fp) + 1e-12)
        fingerprints.append(fp)
        prev_chroma_unit = chroma_unit

    def window_fingerprint(end_second):
        """Stacked fingerprints for the window of seconds ending at end_second, or None.

        The leading second's motion component is zeroed in the returned copy:
        how a passage was entered belongs to the material before the passage,
        not to the passage itself, and comparing entry transitions would
        penalize a genuine return that follows different preceding material.
        """
        start = end_second - w + 1
        if start < 0:
            return None
        parts = fingerprints[start:end_second + 1]
        if any(p is None for p in parts):
            return None
        first = parts[0].copy()
        first[-12:] = 0.0  # motion occupies the trailing 12 components
        return [first] + parts[1:]

    best_similarity = [None] * n
    match_start = [None] * n
    match_end = [None] * n
    margin = [None] * n
    causal_percentile = [None] * n
    candidate = [False] * n
    earlier_sims = []

    for t in range(n):
        current = window_fingerprint(t)
        if current is None:
            continue
        # The gap is measured between the candidate window's end (second e,
        # covering up to time e + 1) and the current window's start:
        # (t - w + 1) - (e + 1) >= gap  ->  e <= t - w - gap.
        last_candidate_end = t - w - gap
        scored = []
        for e in range(w - 1, last_candidate_end + 1):
            earlier = window_fingerprint(e)
            if earlier is None:
                continue
            sim = float(np.mean([float(np.dot(a, b)) for a, b in zip(current, earlier)]))
            scored.append((sim, e))
        if not scored:
            continue
        scored.sort(reverse=True)
        best_sim, best_e = scored[0]
        best_similarity[t] = float(best_sim)
        match_start[t] = int(best_e - w + 1)
        match_end[t] = int(best_e + 1)
        # The runner-up is the best window outside the best match's own
        # at-gate cluster (the contiguous run of window ends around the best
        # match that also clear the similarity gate) and non-overlapping with
        # it. Windows inside the cluster are the same passage at shifted
        # alignments, not distinct competitors.
        by_e = {e: sim for sim, e in scored}
        cluster = {best_e}
        e = best_e - 1
        while e in by_e and by_e[e] >= RECURRENCE_SIMILARITY_GATE:
            cluster.add(e)
            e -= 1
        e = best_e + 1
        while e in by_e and by_e[e] >= RECURRENCE_SIMILARITY_GATE:
            cluster.add(e)
            e += 1
        outside = [sim for sim, e in scored if e not in cluster and abs(e - best_e) >= w]
        second = max(outside) if outside else None
        margin[t] = None if second is None else float(best_sim - second)
        # A candidate must be both similar enough and distinctive: a best
        # match that barely beats every genuinely different earlier passage
        # is one of several near-ties, not a measured return. No distinct
        # runner-up at all counts as distinctive.
        candidate[t] = bool(
            best_sim >= RECURRENCE_SIMILARITY_GATE
            and (margin[t] is None or margin[t] >= RECURRENCE_MARGIN_GATE)
        )
        # Causal percentile: rank of this similarity among earlier scored
        # seconds only (0-100). Uses no future information.
        if earlier_sims:
            causal_percentile[t] = float(
                100.0 * sum(1 for s in earlier_sims if s <= best_sim) / len(earlier_sims)
            )
        earlier_sims.append(float(best_sim))

    candidate_seconds = [t for t in range(n) if candidate[t]]
    strongest = None
    if candidate_seconds:
        t_best = max(candidate_seconds, key=lambda t: best_similarity[t])
        strongest = {
            "t_s": int(t_best),
            "similarity": float(best_similarity[t_best]),
            "match_start_s": match_start[t_best],
            "match_end_s": match_end[t_best],
        }
    return {
        **base,
        "time_series_1hz": {
            "t_s": list(range(n)),
            "best_similarity": best_similarity,
            "match_start_s": match_start,
            "match_end_s": match_end,
            "margin_over_second_best": margin,
            "causal_percentile": causal_percentile,
            "candidate": candidate,
        },
        "summary": {
            "seconds_with_candidate": int(len(candidate_seconds)),
            "candidate_fraction": float(len(candidate_seconds) / n) if n else 0.0,
            "strongest_candidate": strongest,
        },
    }


def _vocal_band_energy_ratio(seg, sr, lo, hi):
    n = len(seg)
    if n == 0:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(n), n=8192 if n < 8192 else None))
    freqs = np.fft.rfftfreq(len(spec) * 2 - 2, 1 / sr)[: len(spec)]
    total = spec[(freqs >= 50) & (freqs <= 8000)].sum()
    if total <= 0:
        return 0.0
    band = spec[(freqs >= lo) & (freqs <= hi)].sum()
    return float(band / total)


def _vocal_harmonicity(seg, sr):
    """Normalised autocorrelation peak over voice-fundamental lags (60-500 Hz)."""
    seg = seg - seg.mean()
    energy = float(np.dot(seg, seg))
    if energy <= 0:
        return 0.0
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    lo = int(sr / 500)   # 500 Hz max f0
    hi = int(sr / 60)    # 60 Hz min f0
    hi = min(hi, len(ac) - 1)
    if hi <= lo:
        return 0.0
    return float(np.clip(ac[lo:hi].max() / energy, 0.0, 1.0))


def _vocal_heuristic_score(seg, sr):
    """Blended DSP voice-likeness of one waveform segment.

    Harmonicity is weighted most because it is the most voice-specific of
    the three features. This score localizes and corroborates; it never
    detects on its own (piano and strings score high too).
    """
    if len(seg) < sr // 4:
        return 0.0
    vb = _vocal_band_energy_ratio(seg, sr, 300, 3400)     # vocal band share
    fb = _vocal_band_energy_ratio(seg, sr, 500, 1500)     # formant concentration
    ha = _vocal_harmonicity(seg, sr)
    return float(np.clip(0.35 * vb + 0.20 * fb + 0.45 * ha, 0.0, 1.0))


def _vocal_heuristic_slices(y, sr, slice_s):
    step = int(round(slice_s * sr))
    n_slices = max(1, int(math.ceil(len(y) / step)))
    out = []
    for i in range(n_slices):
        seg = y[i * step:(i + 1) * step]
        if len(seg) == 0:
            continue
        out.append({
            "start_s": round(i * slice_s, 2),
            "end_s": round(min((i + 1) * slice_s, len(y) / sr), 2),
            "heuristic_score": round(_vocal_heuristic_score(seg, sr), 3),
        })
    return out


def _vocal_whisper_pass(y16, model_name, initial_prompt=None):
    """Transcribe a decoded 16 kHz mono array with faster-whisper.

    Array input avoids the broken PyAV file path in faster-whisper 1.2.1.
    VAD is deliberately OFF (see the VOCAL_* config note): the bundled
    Silero VAD rejects soft sung vocals.
    """
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        y16, vad_filter=False, word_timestamps=True,
        condition_on_previous_text=False, beam_size=5,
        initial_prompt=initial_prompt or None,
    )
    segs = []
    for s in segments:
        word_records = [{
            "word": str(w.word).strip(),
            "start_s": round(float(w.start), 3),
            "end_s": round(float(w.end), 3),
            "probability": round(float(w.probability), 3),
        } for w in (s.words or [])]
        segs.append({
            "start": round(float(s.start), 2),
            "end": round(float(s.end), 2),
            "text": s.text.strip(),
            "avg_logprob": round(float(s.avg_logprob), 3),
            "no_speech_prob": round(float(s.no_speech_prob), 3),
            "_word_probs": [w["probability"] for w in word_records],
            "words": word_records,
        })
    return segs, {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 3),
    }


def _vocal_decide(duration, segs):
    """Three-way presence verdict from whisper evidence + DSP agreement."""
    if not segs:
        return "absent", 0.85, {"reason": "whisper found no speech segments"}
    covered = sum(s["end"] - s["start"] for s in segs)
    coverage = covered / duration if duration > 0 else 0.0
    nsp = float(np.mean([s["no_speech_prob"] for s in segs]))
    lp = float(np.mean([s["avg_logprob"] for s in segs]))
    wprobs = [p for s in segs for p in s.get("_word_probs", [])]
    wmean = float(np.mean(wprobs)) if wprobs else 0.0
    agree = float(np.mean([s.get("heuristic_score", 0.0) for s in segs]))
    ev = {"whisper_coverage": round(coverage, 3),
          "mean_no_speech_prob": round(nsp, 3),
          "mean_avg_logprob": round(lp, 3),
          "mean_word_prob": round(wmean, 3),
          "heuristic_agreement_in_segments": round(agree, 3),
          "segment_count": len(segs)}
    # Present: substantial coverage, confident words, sane logprob, and the
    # DSP stream hears voice-like energy in the same regions.
    # no_speech_prob is NOT a hard gate (see config note).
    if (coverage >= VOCAL_GATE_MIN_COVERAGE and wmean >= VOCAL_GATE_MIN_WORD_PROB
            and lp >= VOCAL_GATE_MIN_LOGPROB and agree >= VOCAL_GATE_MIN_HEURISTIC_AGREEMENT):
        conf = float(np.clip(0.35 + 0.25 * min(coverage * 2, 1) +
                             0.25 * wmean + 0.15 * agree, 0, 0.98))
        return "present", round(conf, 2), ev
    if (coverage < VOCAL_ABSENT_MAX_COVERAGE
            or (wmean < 0.35 and agree < VOCAL_GATE_MIN_HEURISTIC_AGREEMENT)
            or lp < VOCAL_ABSENT_MAX_LOGPROB):
        return "absent", round(float(np.clip(0.6 + 0.3 * (1 - wmean), 0, 0.95)), 2), ev
    return "uncertain", 0.5, ev


def _yin_f0(frame, sr):
    """YIN-style F0 for one window; None when unvoiced/ambiguous."""
    x = np.asarray(frame, dtype=float)
    if x.size < 64:
        return None
    x = x - float(np.mean(x))
    tau_min = max(2, int(sr / SPOKEN_FMAX_HZ))
    tau_max = min(x.size // 2, int(sr / SPOKEN_FMIN_HZ))
    if tau_max <= tau_min:
        return None
    # Difference function.
    diff = np.zeros(tau_max + 1, dtype=float)
    for tau in range(1, tau_max + 1):
        d = x[:-tau] - x[tau:]
        diff[tau] = float(np.dot(d, d))
    # Cumulative mean normalized difference.
    cmnd = np.ones(tau_max + 1, dtype=float)
    running = 0.0
    for tau in range(1, tau_max + 1):
        running += diff[tau]
        cmnd[tau] = diff[tau] * tau / running if running > 0 else 1.0
    tau = None
    for cand in range(tau_min, tau_max):
        if cmnd[cand] < SPOKEN_YIN_THRESHOLD:
            while cand + 1 <= tau_max and cmnd[cand + 1] < cmnd[cand]:
                cand += 1
            tau = cand
            break
    if tau is None:
        best = int(np.argmin(cmnd[tau_min:tau_max + 1])) + tau_min
        if cmnd[best] >= SPOKEN_YIN_FALLBACK:
            return None
        tau = best
    # Parabolic interpolation for a continuous estimate.
    if 1 <= tau < tau_max:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2.0 * b + c
        if denom != 0:
            tau = tau + 0.5 * (a - c) / denom
    return float(sr / tau) if tau > 0 else None


def spoken_acoustic_tracks(y, sr, duration_s):
    """Frame-level pitch/intensity on the recording's own clock."""
    hop = max(1, int(round(SPOKEN_FRAME_S * sr)))
    win = max(hop, int(round(SPOKEN_WINDOW_S * sr)))
    times, pitch_hz, pitch_midi, voiced, rms_series = [], [], [], [], []
    peak_rms = 0.0
    frames_rms = []
    starts = list(range(0, max(1, len(y)), hop))
    for start in starts:
        seg = np.asarray(y[start:start + win], dtype=float)
        r = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        frames_rms.append(r)
        peak_rms = max(peak_rms, r)
    for idx, start in enumerate(starts):
        t = start / sr
        if t > duration_s:
            break
        r = frames_rms[idx]
        times.append(round(float(t), 3))
        rms_series.append(float(r))
        if peak_rms <= 1e-12 or r < peak_rms * SPOKEN_VOICING_RMS_RATIO:
            pitch_hz.append(None); pitch_midi.append(None); voiced.append(False)
            continue
        f0 = _yin_f0(y[start:start + win], sr)
        if f0 is None or not (SPOKEN_FMIN_HZ <= f0 <= SPOKEN_FMAX_HZ * 1.05):
            pitch_hz.append(None); pitch_midi.append(None); voiced.append(False)
        else:
            pitch_hz.append(float(f0))
            pitch_midi.append(float(69.0 + 12.0 * np.log2(f0 / 440.0)))
            voiced.append(True)
    return {
        "t_s": times, "pitch_hz": pitch_hz, "pitch_midi": pitch_midi,
        "voiced": voiced, "rms": rms_series, "peak_rms": float(peak_rms),
    }


def spoken_detect_pauses(tracks, duration_s=None):
    """Silence intervals >= SPOKEN_PAUSE_MIN_S. Estimates, edges included.

    Interval semantics: a run ends at the first active frame's timestamp;
    a terminal run is clamped to the recording duration. An all-silent
    recording is one pause spanning the whole timeline.
    """
    times, rms, peak = tracks["t_s"], tracks["rms"], tracks["peak_rms"]
    if not times:
        return []
    duration = float(duration_s) if duration_s is not None else float(times[-1]) + SPOKEN_FRAME_S
    if peak <= 1e-12:
        return [{"start_s": 0.0, "end_s": round(duration, 3),
                 "duration_s": round(duration, 3)}]
    thresh = peak * SPOKEN_SILENCE_RMS_RATIO
    pauses, run_start = [], None
    for i, t in enumerate(times):
        silent = rms[i] < thresh
        if silent and run_start is None:
            run_start = i
        if not silent and run_start is not None:
            start_s = float(times[run_start])
            end_s = float(t)
            if end_s - start_s >= SPOKEN_PAUSE_MIN_S:
                pauses.append({"start_s": round(start_s, 3), "end_s": round(end_s, 3),
                               "duration_s": round(end_s - start_s, 3)})
            run_start = None
    if run_start is not None:
        start_s = float(times[run_start])
        end_s = min(duration, float(times[-1]) + SPOKEN_FRAME_S)
        if end_s - start_s >= SPOKEN_PAUSE_MIN_S:
            pauses.append({"start_s": round(start_s, 3), "end_s": round(end_s, 3),
                           "duration_s": round(end_s - start_s, 3)})
    return pauses


def spoken_build_passages(pauses, duration_s, max_s=None, min_gap_s=None):
    """Group by measured gaps: min/target/max policy, no confetti.

    Prefer the eligible gap nearest the target length inside
    [start+min, start+max]; otherwise end at max (or the recording end).
    Passage cuts mint no acoustic events; pauses stay independent.
    """
    max_s = SPOKEN_PASSAGE_MAX_S if max_s is None else float(max_s)
    min_gap_s = SPOKEN_PASSAGE_MIN_GAP_S if min_gap_s is None else float(min_gap_s)
    duration_s = float(duration_s)
    gap_mids = sorted(
        round((p["start_s"] + p["end_s"]) / 2.0, 3)
        for p in pauses if p["duration_s"] >= min_gap_s)
    passages, start = [], 0.0
    while start < duration_s - 1e-9:
        if duration_s - start <= max_s:
            end = duration_s
        else:
            window = [m for m in gap_mids
                      if start + SPOKEN_PASSAGE_MIN_S <= m <= start + max_s]
            if window:
                target = start + SPOKEN_PASSAGE_TARGET_S
                end = min(window, key=lambda m: abs(m - target))
            else:
                end = start + max_s
        passages.append({"index": len(passages), "start_s": round(start, 3),
                         "end_s": round(float(end), 3)})
        start = float(end)
    # Documented exception: the minimum is a preference for selected
    # cuts, not a guarantee for a final tail (a 41 s recording is 40 + 1).
    for i, p in enumerate(passages):
        p["index"] = i
    return passages


def spoken_contour_turns(times, midi, voiced, start_s, end_s):
    """Reduce pitch within separate voiced runs, never across a gap.

    Each run gets its own median smoothing, endpoint anchors and
    passage-local run_index. A null/unvoiced/nonfinite frame ends a run;
    so does a missing timestamp step (>1.5 times the configured hop).
    Consumers must not connect points with different run_index values.
    """
    runs, run = [], []
    max_step_s = 1.5 * SPOKEN_FRAME_S
    for t, m, v in zip(times, midi, voiced):
        if not (start_s <= t < end_s):
            continue
        if not v or m is None or not math.isfinite(m):
            if run:
                runs.append(run)
                run = []
            continue
        # Do not make distant samples neighbours if an input track omits
        # its explicit null frames. Normal hop rounding stays tolerated.
        if run and (t <= run[-1][0] or t - run[-1][0] > max_step_s + 1e-9):
            runs.append(run)
            run = []
        run.append((float(t), float(m)))
    if run:
        runs.append(run)

    turns = []
    for run_index, raw_pts in enumerate(runs):
        # Keep the existing five-point jitter filter, but restrict its
        # support to this run. Endpoints are anchored separately per run.
        mvals = [m for _, m in raw_pts]
        pts = [(raw_pts[i][0], float(np.median(mvals[max(0, i - 2):i + 3])))
               for i in range(len(raw_pts))]
        kept = [pts[0]]
        for t, m in pts[1:]:
            if abs(m - kept[-1][1]) >= SPOKEN_CONTOUR_TURN_SEMITONES:
                kept.append((t, m))
        if kept[-1] != pts[-1]:
            kept.append(pts[-1])
        for i, (t, m) in enumerate(kept):
            kind = "start" if i == 0 else "end" if i == len(kept) - 1 else (
                "peak" if m >= kept[i - 1][1] and m >= kept[i + 1][1] else
                "valley" if m <= kept[i - 1][1] and m <= kept[i + 1][1] else "point")
            turns.append({"t_s": round(t, 3),
                          "pitch_hz": round(float(440.0 * 2 ** ((m - 69.0) / 12.0)), 2),
                          "pitch_midi": round(m, 2), "kind": kind,
                          "run_index": run_index})
    return turns


def spoken_intensity_turns(times, rms, start_s, end_s):
    """Compact time-ordered intensity movement for a passage.

    Ratio-based reduction (>=25% rise / >=20% fall from the last kept
    point), so an amplitude-scaled copy keeps the same turns. Includes
    unvoiced material; units are RMS (relative, not calibrated loudness).
    """
    raw = [(float(t), float(r)) for t, r in zip(times, rms)
           if start_s <= t < end_s]
    if not raw:
        return []
    # Median-smooth over SPOKEN_INTENSITY_SMOOTH_S first: real voices
    # wobble frame to frame, and unsmoothed RMS made hundreds of fake
    # turns on Erin's Pride and Prejudice reading (measured: 264 in 20 s
    # at the original 250 ms / 1.25x rule; tuning in the config block).
    half = SPOKEN_INTENSITY_SMOOTH_S / 2.0
    smoothed = []
    for i, (t, _r) in enumerate(raw):
        window = [r2 for t2, r2 in raw if abs(t2 - t) <= half]
        smoothed.append(float(np.median(window)))
    pts = [(raw[i][0], smoothed[i]) for i in range(len(raw))]
    kept = [pts[0]]
    for t, r in pts[1:]:
        last_t, last_r = kept[-1]
        if t - last_t < SPOKEN_INTENSITY_MIN_GAP_S:
            continue
        if (last_r > 1e-12 and (r >= last_r * SPOKEN_INTENSITY_RISE
                                or r <= last_r * SPOKEN_INTENSITY_FALL)) \
                or (last_r <= 1e-12 and r > 1e-9):
            kept.append((t, r))
    if kept[-1] != pts[-1]:
        kept.append(pts[-1])
    out = []
    for i, (t, r) in enumerate(kept):
        kind = "start" if i == 0 else "end" if i == len(kept) - 1 else (
            "peak" if r >= kept[i - 1][1] and r >= kept[i + 1][1] else
            "valley" if r <= kept[i - 1][1] and r <= kept[i + 1][1] else "point")
        out.append({"t_s": round(t, 3), "rms": round(r, 6), "kind": kind})
    return out


def analyze_spoken_word(y, sr, duration_s, enabled=True, transcribe=True, initial_prompt=""):
    """Spoken-word container: acoustic tracks + attached estimated words.

    Independent of the 1.4 singing gate. Acoustic analysis proceeds even
    when transcription is unavailable; words never own acoustic bounds.
    """
    settings = {
        "frame_s": SPOKEN_FRAME_S, "window_s": SPOKEN_WINDOW_S,
        "timestamp_convention": "frame timestamp is its window start; "
                                "window support extends window_s beyond it "
                                "(bounded offline look-ahead, disclosed)",
        "fmin_hz": SPOKEN_FMIN_HZ,
        "fmax_hz": SPOKEN_FMAX_HZ, "voicing_rms_ratio": SPOKEN_VOICING_RMS_RATIO,
        "yin_threshold": SPOKEN_YIN_THRESHOLD,
        "yin_fallback_threshold": SPOKEN_YIN_FALLBACK,
        "asr_model": VOCAL_MODEL, "asr_runtime": "faster-whisper CPU int8 when available",
        "asr_initial_prompt": initial_prompt or None,
        "silence_rms_ratio": SPOKEN_SILENCE_RMS_RATIO,
        "pause_min_s": SPOKEN_PAUSE_MIN_S, "passage_max_s": SPOKEN_PASSAGE_MAX_S,
        "passage_min_s": SPOKEN_PASSAGE_MIN_S,
        "passage_target_s": SPOKEN_PASSAGE_TARGET_S,
        "passage_min_gap_s": SPOKEN_PASSAGE_MIN_GAP_S,
        "contour_turn_semitones": SPOKEN_CONTOUR_TURN_SEMITONES,
        "contour_smoothing": "up to five adjacent frames within each unbroken voiced run",
        "contour_max_frame_gap_s": 1.5 * SPOKEN_FRAME_S,
        "contour_run_index": "passage-local; never connect points across different run_index values",
        "intensity_smooth_s": SPOKEN_INTENSITY_SMOOTH_S,
        "intensity_rise": SPOKEN_INTENSITY_RISE,
        "intensity_fall": SPOKEN_INTENSITY_FALL,
        "intensity_min_gap_s": SPOKEN_INTENSITY_MIN_GAP_S,
        "word_release_rule": "a word is released in the first passage whose "
                             "end >= its estimated end; original start preserved",
    }
    base = {
        "revision": "1.5.0-sage.5",
        "method": "YIN-style frame pitch + RMS intensity + silence pauses; "
                  "faster-whisper words attached by aligned time when available",
        "provenance": "acoustic tracks are DSP estimates; words are a learned "
                      "transcription estimate; interpretation is the listener's",
        "settings": settings,
    }
    if not enabled:
        return {**base, "available": False,
                "reason": "not speech mode (--mode music); spoken analysis not run",
                "pauses": [], "passages": [], "words": [], "word_candidates": [],
                "full_text": ""}
    tracks = spoken_acoustic_tracks(y, sr, duration_s)
    pauses = spoken_detect_pauses(tracks, duration_s)
    passages = spoken_build_passages(pauses, duration_s)
    candidates, transcript_note = [], "transcription not attempted"
    transcript_state = "disabled" if not transcribe else "unavailable"
    if transcribe:
        try:
            import faster_whisper  # noqa: F401
        except Exception as exc:
            transcript_note = f"transcription unavailable: {str(exc)[:160]}"
            transcript_state = "unavailable"
        else:
            try:
                if sr == VOCAL_TARGET_SR:
                    y16 = y.astype(np.float32)
                else:
                    g = math.gcd(int(sr), VOCAL_TARGET_SR)
                    y16 = signal.resample_poly(y, VOCAL_TARGET_SR // g, int(sr) // g).astype(np.float32)
                segs, _info = _vocal_whisper_pass(y16, VOCAL_MODEL, initial_prompt=initial_prompt)
                for s in segs:
                    for w in s.get("words", []):
                        candidates.append({"word": w["word"], "start_s": w["start_s"],
                                           "end_s": w["end_s"], "probability": w["probability"]})
                transcript_note = "faster-whisper word records retained with timing"
                transcript_state = "completed"
            except Exception as exc:
                transcript_note = f"transcription failed: {str(exc)[:160]}"
                transcript_state = "failed"
    # Speech-specific qualification (not the singing gate): candidates are
    # retained as evidence; accepted words are those with valid timing and
    # some supporting acoustic activity. A word claimed over exact silence
    # is a contradiction, flagged and kept out of listening text. Pitch
    # absence alone never rejects (unvoiced consonants are real speech).
    silence_thresh = tracks["peak_rms"] * SPOKEN_SILENCE_RMS_RATIO
    times = tracks["t_s"]
    def _qualify(w):
        out = dict(w)
        valid = (isinstance(w.get("start_s"), (int, float))
                 and isinstance(w.get("end_s"), (int, float))
                 and 0.0 <= w["start_s"] < w["end_s"] <= float(duration_s) + 1e-6)
        if not valid:
            out["status"] = "invalid_timing"
            return out
        # Support by interval overlap: a frame covers
        # [t, t + window_s], so a short word between frame starts still
        # has evidence. No overlapping frame: inspect the samples in the
        # word's own interval. Absent support is unknown, not confirmation.
        seg_rms = [tracks["rms"][i] for i, t in enumerate(times)
                   if float(t) < w["end_s"] and float(t) + SPOKEN_WINDOW_S > w["start_s"]]
        if seg_rms:
            support = float(max(seg_rms))
        else:
            s0 = max(0, int(w["start_s"] * sr)); s1 = min(len(y), int(w["end_s"] * sr))
            samples = np.asarray(y[s0:s1], dtype=float) if s1 > s0 else np.array([])
            support = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
            out["support_source"] = "waveform_samples"
        out["support_max_rms"] = round(support, 6)
        if support <= silence_thresh and tracks["peak_rms"] <= 1e-12:
            out["status"] = "contradiction_silence"
        elif support <= silence_thresh:
            out["status"] = "uncertain_no_activity"
        elif float(w.get("probability", 0.0)) < 0.35:
            out["status"] = "uncertain_low_probability"
        else:
            out["status"] = "accepted"
        return out
    candidates = [_qualify(w) for w in candidates]
    words = [w for w in candidates if w["status"] in
             ("accepted", "uncertain_no_activity", "uncertain_low_probability")]
    # Release by estimated completion: first passage whose end >= word end.
    released_ids = set()
    for p in passages:
        pwords = []
        for w in words:
            if id(w) in released_ids:
                continue
            if float(w["end_s"]) <= float(p["end_s"]) or p is passages[-1]:
                pwords.append(w); released_ids.add(id(w))
        rel = [tracks["rms"][i] for i, t in enumerate(times)
               if p["start_s"] <= t < p["end_s"]]
        p["words"] = pwords
        p["text"] = " ".join(w["word"] for w in pwords).strip()
        p["contour_turns"] = spoken_contour_turns(
            times, tracks["pitch_midi"], tracks["voiced"],
            p["start_s"], p["end_s"])
        p["intensity_turns"] = spoken_intensity_turns(
            times, tracks["rms"], p["start_s"], p["end_s"])
        # Voiced runs with break markers: compact surface that cannot
        # imply continuous voicing across an unvoiced gap.
        runs, run = [], None
        for i, t in enumerate(times):
            if not (p["start_s"] <= t < p["end_s"]):
                continue
            if tracks["voiced"][i]:
                if run is None:
                    run = {"start_s": round(float(t), 3), "end_s": round(float(t), 3),
                           "_midi": [], "_rms": []}
                # Observed extent only: never past passage or recording.
                run["end_s"] = round(min(float(t) + SPOKEN_FRAME_S,
                                          float(p["end_s"]), float(duration_s)), 3)
                if tracks["pitch_midi"][i] is not None:
                    run["_midi"].append(tracks["pitch_midi"][i])
                run["_rms"].append(tracks["rms"][i])
            elif run is not None:
                runs.append(run); run = None
        if run is not None:
            runs.append(run)
        # Merge dropouts <= 0.10 s: a frame or two of tracker dropout is
        # gravel, not a break. Real gaps (>0.10 s) stay breaks.
        merged = []
        for r in runs:
            if merged and r["start_s"] - merged[-1]["end_s"] <= 0.10:
                merged[-1]["end_s"] = r["end_s"]
                merged[-1]["_midi"].extend(r["_midi"])
                merged[-1]["_rms"].extend(r["_rms"])
            else:
                merged.append(r)
        runs = merged
        p["voiced_runs"] = [{
            "start_s": r["start_s"], "end_s": r["end_s"],
            "pitch_midi_mean": round(float(np.mean(r["_midi"])), 2) if r["_midi"] else None,
            "pitch_midi_start": round(float(r["_midi"][0]), 2) if r["_midi"] else None,
            "pitch_midi_end": round(float(r["_midi"][-1]), 2) if r["_midi"] else None,
            "mean_rms": round(float(np.mean(r["_rms"])), 6) if r["_rms"] else 0.0,
        } for r in runs]
        p["mean_rms"] = round(float(np.mean(rel)), 6) if rel else 0.0
        p["pauses_within"] = [pa for pa in pauses
                               if p["start_s"] <= pa["start_s"] < p["end_s"]]
    transcription_status = {
        # Typed runtime state, separate from yield (Tamsin v2 #4):
        # completed-with-zero-words is available and empty, not absent.
        "state": transcript_state,
        "attempted": bool(transcribe),
        "available": transcript_state == "completed",
        "note": transcript_note,
        "accepted_words": len([w for w in words if w["status"] == "accepted"]),
        "uncertain_words": len([w for w in words if w["status"] != "accepted"]),
        "candidates": len(candidates),
        "flagged": [w for w in candidates if w["status"] not in
                    ("accepted", "uncertain_no_activity", "uncertain_low_probability")],
    }
    return {
        **base, "available": True, "transcript_note": transcript_note,
        "transcription_status": transcription_status,
        "duration_s": round(float(duration_s), 3),
        "tracks": {"t_s": tracks["t_s"], "pitch_hz": tracks["pitch_hz"],
                   "pitch_midi": tracks["pitch_midi"], "voiced": tracks["voiced"],
                   "rms": [float(x) for x in tracks["rms"]]},
        "pauses": pauses, "passages": passages, "words": words,
        "word_candidates": candidates,
        "full_text": " ".join(w["word"] for p in passages for w in p["words"]).strip(),
        "note": "Pitch/pause values are acoustic estimates with settings "
                "recorded above; unvoiced pitch is null, never interpolated.",
    }


def analyze_vocals(y, sr, duration_s, enabled=True):
    """Optional vocal/lyric channel over the already-loaded mono waveform.

    Runs once at sensory-object build time (too slow per digest slice).
    Degrades gracefully: any failure -- the optional faster-whisper
    dependency missing, the channel disabled, or a transcription error --
    yields presence "uncertain" with the reason recorded, never a crash
    and never a guessed verdict.
    """
    n = int(math.ceil(duration_s))
    method = (
        "optional learned layer: faster-whisper transcription with VAD off, gated by coverage, "
        "word-probability, and logprob thresholds plus DSP voice-band heuristic agreement; "
        "heuristics localize and corroborate, transcription detects"
    )
    base = {
        "method": method,
        "model": VOCAL_MODEL,
        "provenance": (
            "learned transcription layer (faster-whisper, CPU int8); provenance-marked learned "
            "output, not core DSP sensory truth"
        ),
        "time_series_1hz": {"t_s": list(range(n)), "vocal_activity": [0.0] * n},
        "transcript": [],
        "full_text": "",
    }

    def unavailable(reason):
        return {
            **base,
            "available": False,
            "presence": "uncertain",
            "confidence": 0.0,
            "evidence": {"reason": reason},
            "note": (
                "Vocal channel unavailable in this run; an absent verdict here is not evidence "
                "that the track has no vocals."
            ),
        }

    if not enabled:
        return unavailable("vocal channel disabled for this run (--no-vocals)")
    try:
        import faster_whisper  # noqa: F401
    except Exception:
        return unavailable("faster-whisper is not installed; vocal channel unavailable")

    # Resample the canonical mono waveform to the transcription rate.
    if sr == VOCAL_TARGET_SR:
        y16 = y.astype(np.float32)
    else:
        g = math.gcd(int(sr), VOCAL_TARGET_SR)
        y16 = signal.resample_poly(
            y, VOCAL_TARGET_SR // g, int(sr) // g
        ).astype(np.float32)
    duration16 = len(y16) / VOCAL_TARGET_SR

    slices = _vocal_heuristic_slices(y16, VOCAL_TARGET_SR, VOCAL_SLICE_S)
    try:
        segs, winfo = _vocal_whisper_pass(y16, VOCAL_MODEL)
    except Exception as exc:  # model download / runtime failure: degrade, don't crash
        return unavailable(f"transcription failed: {str(exc)[:200]}")
    for s in segs:
        seg_wave = y16[int(s["start"] * VOCAL_TARGET_SR):int(s["end"] * VOCAL_TARGET_SR)]
        s["heuristic_score"] = round(_vocal_heuristic_score(seg_wave, VOCAL_TARGET_SR), 3)

    presence, confidence, evidence = _vocal_decide(duration16, segs)

    # Per-slice vocal activity: whisper coverage in the slice, corroborated
    # by the heuristic score. Activity is 0 where whisper heard nothing,
    # and forced to 0 everywhere when the verdict is absent, so junk
    # fragments whisper emits on instrumentals cannot leak into the series.
    for sl in slices:
        cov = 0.0
        for s in segs:
            lo = max(sl["start_s"], s["start"]); hi = min(sl["end_s"], s["end"])
            if hi > lo:
                cov += hi - lo
        span = sl["end_s"] - sl["start_s"]
        frac = cov / span if span > 0 else 0.0
        sl["whisper_coverage"] = round(frac, 3)
        if presence == "absent":
            sl["vocal_activity"] = 0.0
        else:
            sl["vocal_activity"] = round(float(np.clip(
                0.75 * frac + 0.25 * frac * sl["heuristic_score"] +
                (0.15 * sl["heuristic_score"] if presence == "present" and frac > 0 else 0),
                0, 1)), 3)

    # Resample the 5 s slice activity to the shared 1 Hz grid (piecewise
    # constant: each second takes the activity of the slice containing it).
    activity_1hz = []
    for t in range(n):
        idx = min(int(t // VOCAL_SLICE_S), len(slices) - 1) if slices else 0
        activity_1hz.append(float(slices[idx]["vocal_activity"]) if slices else 0.0)

    transcript = [
        {
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "avg_logprob": s["avg_logprob"],
            "no_speech_prob": s["no_speech_prob"],
            "heuristic_score": s["heuristic_score"],
            "words": s.get("words", []),
        }
        for s in segs
    ] if presence != "absent" else []

    return {
        **base,
        "available": True,
        "presence": presence,
        "confidence": confidence,
        "evidence": evidence,
        "language": winfo,
        "transcript": transcript,
        "full_text": " ".join(s["text"] for s in transcript),
        "time_series_1hz": {"t_s": list(range(n)), "vocal_activity": activity_1hz},
        "slices_5s": slices,
        "note": (
            "Presence is a gated three-way verdict (present/absent/uncertain) with its evidence "
            "recorded; an uncertain verdict should be surfaced with its evidence, not rounded. "
            "The transcript is a machine transcription of sung or spoken voice and can err, "
            "especially on quiet, processed, or non-English vocals."
        ),
    }


def chroma_from_mag(f, mag, octave_center=SENSORY_CHROMA_OCTAVE_CENTER, octave_width=SENSORY_CHROMA_OCTAVE_WIDTH):
    # Smooth STFT-to-chroma projection. Hard-assigning each FFT bin to one pitch
    # class lets harmonics dominate pitch-class evidence; a smooth filterbank is
    # substantially more stable while keeping the implementation dependency-free.
    # The sensory representation and global key estimator intentionally use
    # different octave weightings.
    if mag.size == 0 or mag.shape[1] == 0:
        return np.zeros((12, mag.shape[1] if mag.ndim == 2 else 0), dtype=np.float32)

    freqs = np.asarray(f, dtype=float)
    if freqs.size < 2:
        return np.zeros((12, mag.shape[1]), dtype=np.float32)

    positive = np.maximum(freqs[1:], 1e-9)
    semitone_bins = 12.0 * np.log2(positive / (440.0 / 16.0))
    semitone_bins = np.concatenate([[semitone_bins[0] - 18.0], semitone_bins])
    bin_width = np.concatenate([np.maximum(np.diff(semitone_bins), 1.0), [1.0]])

    distance = semitone_bins[None, :] - np.arange(12, dtype=float)[:, None]
    distance = np.remainder(distance + 6.0 + 120.0, 12.0) - 6.0
    weights = np.exp(-0.5 * (2.0 * distance / bin_width[None, :]) ** 2)

    col_norm = np.sqrt(np.sum(weights ** 2, axis=0, keepdims=True)) + 1e-12
    weights /= col_norm

    # Favor the requested register while retaining neighboring bass/upper
    # harmonics. Octave numbers are referenced so A440 is octave 4.
    octave_position = semitone_bins / 12.0
    weights *= np.exp(-0.5 * ((octave_position - octave_center) / octave_width) ** 2)[None, :]
    weights = np.roll(weights, -3, axis=0)  # C..B ordering

    raw = weights @ (mag.astype(float) ** 2)
    frame_level = np.sqrt(np.mean(mag.astype(float) ** 2, axis=0))
    peak_level = float(np.max(frame_level)) if frame_level.size else 0.0
    active = (
        frame_level >= peak_level * BRIGHTNESS_SILENCE_RATIO
        if peak_level > 0.0
        else np.zeros_like(frame_level, dtype=bool)
    )

    chroma = np.zeros_like(raw, dtype=float)
    frame_max = np.max(raw, axis=0)
    valid = active & (frame_max > 1e-12)
    chroma[:, valid] = raw[:, valid] / frame_max[valid]
    return chroma.astype(np.float32)

def normalize_chroma(v):
    s = float(np.sum(v))
    if s <= 0:
        return v
    return v / s

def chroma_bins(chroma, t_frames, duration_s, bin_s=2):
    n_bins = int(math.ceil(duration_s / bin_s))
    out = []
    for b in range(n_bins):
        start = b * bin_s
        end = min((b + 1) * bin_s, duration_s)
        mask = (t_frames >= start) & (t_frames < end)
        if np.any(mask):
            v = np.mean(chroma[:, mask], axis=1)
        else:
            v = out[-1]["chroma"] if out else np.zeros(12, dtype=float)
        v = normalize_chroma(np.array(v, dtype=float))
        out.append({"start": float(round(start, 3)), "end": float(round(end, 3)), "chroma": [float(x) for x in v]})
    return out

def _profile_correlation(chroma_vec, profile):
    a = np.asarray(chroma_vec, dtype=float)
    b = np.asarray(profile, dtype=float)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return -1.0
    return float(np.dot(a, b) / denom)


def estimate_key_from_chroma(chroma_mean):
    cm = normalize_chroma(np.array(chroma_mean, dtype=float))
    best = (-2.0, None, None)
    for i in range(12):
        score = _profile_correlation(cm, np.roll(MAJOR_PROFILE, i))
        if score > best[0]:
            best = (score, i, "major")
    for i in range(12):
        score = _profile_correlation(cm, np.roll(MINOR_PROFILE, i))
        if score > best[0]:
            best = (score, i, "minor")
    idx, mode = best[1], best[2]
    key_names = MAJOR_KEY_NAMES if mode == "major" else MINOR_KEY_NAMES
    return f"{key_names[idx]} {mode}", "Krumhansl-Schmuckler correlation on smooth STFT chroma"

def agg_to_1hz(values, times, duration_s):
    n = int(math.ceil(duration_s))
    out = np.zeros(n, dtype=float)
    for i in range(n):
        start = i
        end = i + 1
        mask = (times >= start) & (times < end)
        if np.any(mask):
            out[i] = float(np.mean(values[mask]))
        else:
            out[i] = float(out[i-1] if i > 0 else float(values[0] if len(values) else 0.0))
    return out.tolist()


def _db(value, floor_db=-120.0):
    if value <= 1e-12:
        return float(floor_db)
    return float(max(floor_db, 20.0 * math.log10(float(value))))


def time_domain_dynamics_1hz(y, sr, duration_s):
    """Return file-level amplitude proxies, not calibrated perceptual loudness."""
    n = int(math.ceil(duration_s))
    rms_dbfs, peak_dbfs, crest_db = [], [], []
    for i in range(n):
        a = int(i * sr)
        b = min(len(y), int((i + 1) * sr))
        segment = np.asarray(y[a:b], dtype=float)
        if segment.size == 0:
            segment = np.zeros(1, dtype=float)
        rms = float(np.sqrt(np.mean(segment ** 2) + 1e-20))
        peak = float(np.max(np.abs(segment))) if segment.size else 0.0
        rms_dbfs.append(_db(rms))
        peak_dbfs.append(_db(peak))
        crest_db.append(float(max(0.0, _db(peak) - _db(rms))))

    finite_rms = np.asarray(rms_dbfs, dtype=float)
    span = float(np.percentile(finite_rms, 95) - np.percentile(finite_rms, 10)) if finite_rms.size else 0.0
    return {
        "method": "1s time-domain RMS/peak; dBFS proxy, not LUFS",
        "time_series_1hz": {
            "t_s": list(range(n)),
            "rms_dbfs": rms_dbfs,
            "peak_dbfs": peak_dbfs,
            "crest_factor_db": crest_db,
        },
        "summary": {"rms_span_p95_minus_p10_db": span},
    }


def spatial_1hz(y_channels, sr, duration_s):
    """Stereo-only mid/side and correlation cues. Mono returns unavailable."""
    if y_channels.ndim != 2 or y_channels.shape[1] < 2:
        return {"available": False, "reason": "Source is mono; stereo spatial cues omitted."}

    left = np.asarray(y_channels[:, 0], dtype=float)
    right = np.asarray(y_channels[:, 1], dtype=float)
    n = int(math.ceil(duration_s))
    balance_db, correlation, width = [], [], []
    for i in range(n):
        a = int(i * sr)
        b = min(len(left), int((i + 1) * sr))
        l = left[a:b]
        r = right[a:b]
        if l.size == 0 or r.size == 0:
            balance_db.append(0.0); correlation.append(None); width.append(0.0); continue
        lrms = float(np.sqrt(np.mean(l ** 2) + 1e-20))
        rrms = float(np.sqrt(np.mean(r ** 2) + 1e-20))
        balance_db.append(float(np.clip(20.0 * math.log10((rrms + 1e-12) / (lrms + 1e-12)), -60.0, 60.0)))
        if float(np.std(l)) <= 1e-10 or float(np.std(r)) <= 1e-10:
            correlation.append(None)
        else:
            correlation.append(float(np.clip(np.corrcoef(l, r)[0, 1], -1.0, 1.0)))
        mid = 0.5 * (l + r)
        side = 0.5 * (l - r)
        mrms = float(np.sqrt(np.mean(mid ** 2) + 1e-20))
        srms = float(np.sqrt(np.mean(side ** 2) + 1e-20))
        width.append(float(np.clip(srms / (mrms + srms + 1e-12), 0.0, 1.0)))

    valid_corr = [x for x in correlation if x is not None]
    return {
        "available": True,
        "method": "first two channels; 1s balance/correlation and mid-side width proxy",
        "time_series_1hz": {
            "t_s": list(range(n)),
            "balance_db_right_minus_left": balance_db,
            "correlation": correlation,
            "width_side_fraction": width,
        },
        "summary": {
            "mean_correlation": None if not valid_corr else float(np.mean(valid_corr)),
            "mean_width_side_fraction": float(np.mean(width)) if width else 0.0,
            "mean_balance_db_right_minus_left": float(np.mean(balance_db)) if balance_db else 0.0,
        },
    }


def chroma_change_1hz(chroma, t_frames, duration_s):
    bins = chroma_bins(chroma, t_frames, duration_s, bin_s=1)
    out = []
    previous = None
    for item in bins:
        current = np.asarray(item["chroma"], dtype=float)
        if previous is None or np.linalg.norm(current) <= 1e-12 or np.linalg.norm(previous) <= 1e-12:
            change = 0.0
        else:
            cosine = float(np.dot(current, previous) / (np.linalg.norm(current) * np.linalg.norm(previous) + 1e-12))
            change = float(np.clip(1.0 - cosine, 0.0, 2.0))
        out.append(change)
        previous = current
    return out


def structural_novelty_1hz(series_columns, harmonic_change):
    """Unlabeled change score from robustly scaled sensory features."""
    columns = [np.asarray(x, dtype=float) for x in series_columns]
    n = min([len(x) for x in columns] + [len(harmonic_change)]) if columns else len(harmonic_change)
    if n <= 0:
        return [], []
    matrix = np.column_stack([x[:n] for x in columns] + [np.asarray(harmonic_change[:n], dtype=float)])
    z = np.zeros_like(matrix, dtype=float)
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        med = float(np.median(col))
        q25, q75 = np.percentile(col, [25, 75])
        scale = float(q75 - q25)
        if scale <= 1e-12:
            scale = float(np.std(col))
        z[:, j] = (col - med) / (scale + 1e-12) if scale > 1e-12 else 0.0
    if n >= 3:
        z = ndimage.uniform_filter1d(z, size=3, axis=0, mode="nearest")
    novelty = np.zeros(n, dtype=float)
    if n > 1:
        novelty[1:] = np.linalg.norm(np.diff(z, axis=0), axis=1)
    p95 = float(np.percentile(novelty, 95)) if novelty.size else 0.0
    if p95 > 1e-12:
        novelty = np.clip(novelty / p95, 0.0, 2.0)

    distance = 8
    prominence = max(0.15, float(np.percentile(novelty, 65)) if novelty.size else 0.15)
    peaks, props = signal.find_peaks(novelty, distance=distance, prominence=prominence)
    candidates = []
    prominences = props.get("prominences", np.zeros(len(peaks)))
    ranked = sorted(zip(peaks, prominences), key=lambda x: novelty[x[0]], reverse=True)[:12]
    for idx, prom in sorted(ranked, key=lambda x: x[0]):
        candidates.append({
            "t_s": float(idx),
            "kind": "structural_change_candidate",
            "strength": float(round(float(novelty[idx]), 6)),
            "prominence": float(round(float(prom), 6)),
        })
    return novelty.tolist(), candidates

def peak_events(t_frames, values, kind, min_gap_s=12.0, top_k=12):
    vals = np.array(values, dtype=float)
    peaks = []
    for i in range(1, len(vals)-1):
        if vals[i] > vals[i-1] and vals[i] >= vals[i+1]:
            peaks.append(i)
    peaks = sorted(peaks, key=lambda i: vals[i], reverse=True)
    selected = []
    for i in peaks:
        t = float(t_frames[i])
        if all(abs(t - e["t_s"]) >= min_gap_s for e in selected):
            selected.append({"t_s": float(round(t, 3)), "kind": kind, "strength": float(round(float(vals[i]), 6))})
        if len(selected) >= top_k:
            break
    selected.sort(key=lambda e: e["t_s"])
    return selected

def build_interpretive_map(energy_1hz, bright_1hz, flux_1hz, onset_1hz, energy_thresh, bright_thresh, window_s=10):
    N = len(energy_1hz)
    windows = []
    for start in range(0, N, window_s):
        end = min(start + window_s, N)
        e = float(np.mean(energy_1hz[start:end]))
        b = float(np.mean(bright_1hz[start:end]))
        f = float(np.mean(flux_1hz[start:end]))
        o = float(np.mean(onset_1hz[start:end])) if onset_1hz is not None else None

        w = {
            "start": int(start),
            "end": int(end),
            "energy_avg": float(round(e, 6)),
            "energy_tier": tier_energy(e, energy_thresh),
            "brightness_avg_hz": float(round(b, 3)),
            "brightness_tier": tier_brightness(b, bright_thresh),
            "flux_avg": float(round(f, 6)),
        }
        if o is not None:
            w["onset_avg"] = float(round(o, 6))
        windows.append(w)

    # --- Build narrative summary ---
    e_arr = np.array(energy_1hz, dtype=float)
    b_arr = np.array(bright_1hz, dtype=float)
    peak_e_idx = int(np.argmax(e_arr))
    peak_b_idx = int(np.argmax(b_arr))
    # Overall arc: compare first quarter vs peak vs last quarter
    q1 = max(1, N // 4)
    q3 = max(q1 + 1, 3 * N // 4)
    e_start = float(np.mean(e_arr[:q1]))
    e_end = float(np.mean(e_arr[q3:]))
    e_peak = float(e_arr[peak_e_idx])

    narrative = []

    # Opening character
    intro_tier = tier_energy(float(np.mean(e_arr[:min(30, N)])), energy_thresh)
    intro_bright = tier_brightness(float(np.mean(b_arr[:min(30, N)])), bright_thresh)
    narrative.append(f"Opens {intro_tier} and {intro_bright}.")

    # Build/peak description
    if e_peak > e_start * 1.5 and peak_e_idx > q1:
        narrative.append(f"Energy builds to peak at {peak_e_idx}s ({e_peak:.6f} RMS), a {e_peak/max(e_start, 1e-9):.1f}x increase from the opening.")
    elif e_peak > e_start:
        narrative.append(f"Energy peaks at {peak_e_idx}s.")

    # Brightness peak if distinct from energy peak
    if abs(peak_b_idx - peak_e_idx) > 15:
        narrative.append(f"Brightness peaks separately at {peak_b_idx}s ({b_arr[peak_b_idx]:.0f} Hz).")

    # Closing character
    if e_end < e_start * 0.5:
        narrative.append("Fades to a quieter close than the opening.")
    elif e_end > e_start * 1.5:
        narrative.append("Closes with more energy than it started.")
    else:
        narrative.append("Returns to roughly opening energy levels.")

    return {
        "window_s": int(window_s),
        "thresholds": {
            "energy_rms": {"low_lt": energy_thresh["low"], "medium_le": energy_thresh["high"], "high_gt": energy_thresh["high"]},
            "brightness_hz": {"dark_lt": bright_thresh["dark"], "moderate_le": bright_thresh["bright"], "bright_gt": bright_thresh["bright"]},
        },
        "thresholds_method": "percentile-adaptive (25th/75th of track)",
        "windows": windows,
        "summary_text": " ".join(narrative),
    }


# --- Mel filterbank (for mel spectrogram graph) ---
def hz_to_mel(hz): return 2595.0 * np.log10(1.0 + hz/700.0)
def mel_to_hz(m): return 700.0 * (10.0**(m/2595.0) - 1.0)

def mel_filterbank(sr, n_fft, n_mels=128, fmin=0.0, fmax=8000.0):
    n_freqs = n_fft//2 + 1
    freqs = np.linspace(0, sr/2, n_freqs)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels+2)
    hz = mel_to_hz(mels)

    fb = np.zeros((n_mels, n_freqs), dtype=float)
    for i in range(n_mels):
        f_left, f_center, f_right = hz[i], hz[i+1], hz[i+2]
        left = (freqs - f_left) / (f_center - f_left + 1e-9)
        right = (f_right - freqs) / (f_right - f_center + 1e-9)
        fb[i, :] = np.maximum(0, np.minimum(left, right))
    return fb

def power_to_db(S, ref=1.0, amin=1e-10):
    S = np.maximum(S, amin)
    return 10.0 * np.log10(S / ref)

def filename_slug(value):
    """Convert a filename or explicit slug into a stable, filesystem-safe base name."""
    normalized = unicodedata.normalize("NFKD", str(value))
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_value).strip("-").lower()
    return slug or "song"

def output_base_name(audio_path, title="", artist="", slug=None):
    """Choose one canonical filesystem-safe slug for this song and all generated artifacts."""
    if slug is not None and str(slug).strip():
        return filename_slug(slug)

    clean_title = str(title).strip()
    clean_artist = str(artist).strip()
    if clean_title:
        label = f"{clean_title} {clean_artist}" if clean_artist else clean_title
        return filename_slug(label)

    audio_stem = os.path.splitext(os.path.basename(audio_path))[0]
    return filename_slug(audio_stem)

def generate_mme(audio_path, out_dir, title="", artist="", slug=None, vocals=True, mode="music", speech_transcribe=True, speech_initial_prompt=""):
    os.makedirs(out_dir, exist_ok=True)
    output_base = output_base_name(audio_path, title, artist, slug)

    # Convert/repair as needed, preserving channels for optional spatial cues,
    # then downmix to mono for the canonical analysis path.
    y_channels, sr = load_audio_channels_with_fallback(audio_path)
    y_channels, sr = resample_channels_to_22050(y_channels, sr)
    y = np.mean(y_channels, axis=1).astype(np.float32)
    duration_s = float(len(y) / sr)
    frame_dt_s = float(HOP / sr)

    # STFT magnitude
    f, t_frames, mag = stft_mag(y, sr)

    # Frame features
    rms_f = frame_rms_from_mag(mag)
    cent_f = spectral_centroid(f, mag)
    flatness_f = spectral_flatness(mag)
    rolloff_f = spectral_rolloff(f, mag)
    band_ratio_f = spectral_band_ratios(f, mag)
    flux_f = spectral_flux(mag)
    onset_env = onset_envelope_from_flux(flux_f)

    # Rhythm analysis uses its own improved onset envelope. The existing onset_env
    # above remains unchanged for events, 1Hz onset strength, and interpretation.
    frame_rate = sr / HOP
    rhythm = analyze_rhythm(mag, t_frames, frame_rate)
    local_pulse = local_pulse_1hz(mag, t_frames, frame_rate, duration_s)

    # Salient periodic pitch contour. This remains explicitly separate from
    # melody/instrument claims and is nullable when the spectrum is ambiguous.
    pitch_frames, pitch_confidence_frames = salient_pitch_frames(f, mag, rms_f)
    melodic_contour = salient_pitch_1hz(pitch_frames, pitch_confidence_frames, t_frames, duration_s)

    # Harmony: sensory chroma remains middle/upper weighted for the listener.
    chroma = chroma_from_mag(
        f,
        mag,
        octave_center=SENSORY_CHROMA_OCTAVE_CENTER,
        octave_width=SENSORY_CHROMA_OCTAVE_WIDTH,
    )
    chroma_mean = np.mean(chroma, axis=1)
    chroma_mean = normalize_chroma(chroma_mean)
    chroma_bins_2s = chroma_bins(chroma, t_frames, duration_s, bin_s=CHROMA_BIN_S)
    harmonic_change = chroma_change_1hz(chroma, t_frames, duration_s)

    # Global key estimation uses a separate lower/mid-weighted chroma path.
    # This keeps the sensory representation unchanged while reducing cases where
    # upper harmonics overpower the track's tonic/mode evidence.
    key_chroma = chroma_from_mag(
        f,
        mag,
        octave_center=KEY_CHROMA_OCTAVE_CENTER,
        octave_width=KEY_CHROMA_OCTAVE_WIDTH,
    )
    key_chroma_mean = np.mean(key_chroma, axis=1)
    key_chroma_mean = normalize_chroma(key_chroma_mean)
    est_key, key_method = estimate_key_from_chroma(key_chroma_mean)
    key_method = (
        f"{key_method}; lower/mid key-analysis weighting "
        f"(octave center {KEY_CHROMA_OCTAVE_CENTER:.1f}, width {KEY_CHROMA_OCTAVE_WIDTH:.1f})"
    )

    # 1Hz aggregation
    energy_1hz = agg_to_1hz(rms_f, t_frames, duration_s)
    bright_1hz = agg_to_1hz(cent_f, t_frames, duration_s)
    flatness_1hz = agg_to_1hz(flatness_f, t_frames, duration_s)
    rolloff_1hz = agg_to_1hz(rolloff_f, t_frames, duration_s)
    band_ratio_1hz = {name: agg_to_1hz(values, t_frames, duration_s) for name, values in band_ratio_f.items()}
    flux_1hz = agg_to_1hz(flux_f, t_frames, duration_s)
    onset_1hz = agg_to_1hz(onset_env, t_frames, duration_s)
    dynamics = time_domain_dynamics_1hz(y, sr, duration_s)
    spatial = spatial_1hz(y_channels, sr, duration_s)

    t_s = list(range(len(energy_1hz)))

    novelty_1hz, structural_candidates = structural_novelty_1hz(
        [
            np.log1p(np.asarray(energy_1hz, dtype=float) * 1000.0),
            np.log1p(np.asarray(bright_1hz, dtype=float)),
            np.asarray(flatness_1hz, dtype=float),
            np.log1p(np.asarray(rolloff_1hz, dtype=float)),
            np.asarray(band_ratio_1hz["low_20_250"], dtype=float),
            np.asarray(band_ratio_1hz["high_4000_8000"], dtype=float),
            np.log1p(np.asarray(flux_1hz, dtype=float)),
            np.asarray(onset_1hz, dtype=float),
        ],
        harmonic_change,
    )

    # Optional vocal/lyric channel (learned layer). Runs once here, at
    # build time, over the canonical mono waveform; degrades gracefully
    # when faster-whisper is unavailable.
    # In speech mode the music-vocal pass is skipped by default: running
    # both would transcribe twice for no benefit (Tamsin review). The
    # spoken path is not gated by the vocal result either way.
    vocals_block = analyze_vocals(
        y, sr, duration_s, enabled=vocals and mode != "speech")

    # Spoken word (1.5): distinct path beside vocals. In speech mode the
    # acoustic tracks run regardless of the singing gate or transcription.
    spoken_block = analyze_spoken_word(
        y, sr, duration_s, enabled=(mode == "speech"),
        transcribe=speech_transcribe, initial_prompt=speech_initial_prompt)

    # Causal passage recurrence over the same 1Hz features. Each second is
    # matched only against passages separated from it by a minimum gap.
    recurrence = recurrence_1hz(
        chroma,
        t_frames,
        duration_s,
        band_ratio_1hz,
        bright_1hz,
        flatness_1hz,
        energy_1hz,
    )

    # Events
    events = []
    events += peak_events(t_frames, onset_env, "onset_peak", min_gap_s=12.0, top_k=12)
    events += peak_events(t_frames, flux_f, "flux_peak", min_gap_s=12.0, top_k=12)
    events += structural_candidates
    events.sort(key=lambda e: e["t_s"])

    # Adaptive thresholds from this track's data
    energy_thresh, bright_thresh = compute_adaptive_thresholds(energy_1hz, bright_1hz)

    interpretive = build_interpretive_map(
        energy_1hz,
        bright_1hz,
        flux_1hz,
        onset_1hz,
        energy_thresh,
        bright_thresh,
        window_s=WINDOW_S,
    )

    # ---- Graphs ----
    # 1) Waveform
    plt.figure(figsize=(12,3))
    x = np.arange(len(y)) / sr
    plt.plot(x, y)
    plt.title("Waveform")
    plt.xlabel("Time (s)")
    plt.tight_layout()
    wf_path = os.path.join(out_dir, f"{output_base}_waveform.png")
    plt.savefig(wf_path, dpi=200); plt.close()

    # 2) Mel spectrogram (from STFT power + mel filterbank)
    power = (mag**2).astype(float)
    fb = mel_filterbank(sr, N_FFT, n_mels=128, fmin=0.0, fmax=8000.0)
    mel = fb @ power
    mel_db = power_to_db(mel, ref=np.max(mel) + 1e-9)

    plt.figure(figsize=(12,4))
    plt.imshow(
        mel_db,
        aspect="auto",
        origin="lower",
        extent=[float(t_frames[0]), float(t_frames[-1]) if len(t_frames) else 0.0, 0, 128]
    )
    plt.title("Mel Spectrogram (dB) — STFT + mel filterbank")
    plt.xlabel("Time (s)")
    plt.ylabel("Mel bands")
    plt.colorbar(label="dB")
    plt.tight_layout()
    ms_path = os.path.join(out_dir, f"{output_base}_mel_spectrogram.png")
    plt.savefig(ms_path, dpi=200); plt.close()

    # 3) RMS 1Hz
    plt.figure(figsize=(12,3))
    plt.plot(t_s, energy_1hz)
    plt.title("Energy (RMS) — 1Hz")
    plt.xlabel("Time (s)")
    plt.ylabel("RMS")
    plt.tight_layout()
    rms_path = os.path.join(out_dir, f"{output_base}_rms_energy.png")
    plt.savefig(rms_path, dpi=200); plt.close()

    # 4) Centroid 1Hz
    plt.figure(figsize=(12,3))
    plt.plot(t_s, bright_1hz)
    plt.title("Brightness (Spectral Centroid) — 1Hz")
    plt.xlabel("Time (s)")
    plt.ylabel("Hz")
    plt.tight_layout()
    sc_path = os.path.join(out_dir, f"{output_base}_spectral_centroid.png")
    plt.savefig(sc_path, dpi=200); plt.close()

    # 5) Spectral texture (flatness + rolloff)
    fig, ax1 = plt.subplots(figsize=(12, 3))
    ax1.plot(t_s, flatness_1hz)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Flatness (0–1)")
    ax2 = ax1.twinx()
    ax2.plot(t_s, rolloff_1hz)
    ax2.set_ylabel("85% rolloff (Hz)")
    plt.title("Spectral Texture — 1Hz")
    fig.tight_layout()
    texture_path = os.path.join(out_dir, f"{output_base}_spectral_texture.png")
    plt.savefig(texture_path, dpi=200); plt.close(fig)

    # 6) Broad spectral-band energy ratios
    plt.figure(figsize=(12, 4))
    for name, values in band_ratio_1hz.items():
        plt.plot(t_s, values, label=name)
    plt.title("Broad Spectral-Band Energy Ratios — 1Hz")
    plt.xlabel("Time (s)")
    plt.ylabel("Fraction of spectral power")
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    bands_path = os.path.join(out_dir, f"{output_base}_band_energy.png")
    plt.savefig(bands_path, dpi=200); plt.close()

    # 7) Structural novelty (unlabeled change score)
    plt.figure(figsize=(12, 3))
    plt.plot(t_s[:len(novelty_1hz)], novelty_1hz)
    for event in structural_candidates:
        plt.axvline(event["t_s"], alpha=0.2)
    plt.title("Structural Novelty — unlabeled change score")
    plt.xlabel("Time (s)")
    plt.ylabel("Novelty (track-relative)")
    plt.tight_layout()
    novelty_path = os.path.join(out_dir, f"{output_base}_structural_novelty.png")
    plt.savefig(novelty_path, dpi=200); plt.close()

    # 8) Stereo width when available
    stereo_path = None
    if spatial.get("available"):
        sp = spatial["time_series_1hz"]
        plt.figure(figsize=(12, 3))
        plt.plot(sp["t_s"], sp["width_side_fraction"])
        plt.title("Stereo Width Proxy — side / (mid + side)")
        plt.xlabel("Time (s)")
        plt.ylabel("Width fraction")
        plt.tight_layout()
        stereo_path = os.path.join(out_dir, f"{output_base}_stereo_width.png")
        plt.savefig(stereo_path, dpi=200); plt.close()

    # 9) Salient pitch contour when available
    pitch_path = None
    if melodic_contour.get("available"):
        mp = melodic_contour["time_series_1hz"]
        plot_pitch = [np.nan if v is None else v for v in mp["salient_pitch_midi"]]
        plt.figure(figsize=(12, 3))
        plt.plot(mp["t_s"], plot_pitch)
        plt.title("Salient Pitch Contour — confidence-gated proxy")
        plt.xlabel("Time (s)")
        plt.ylabel("MIDI pitch (proxy)")
        plt.tight_layout()
        pitch_path = os.path.join(out_dir, f"{output_base}_salient_pitch.png")
        plt.savefig(pitch_path, dpi=200); plt.close()

    # 10) Causal local pulse movement
    pulse_path = None
    lp = local_pulse.get("time_series_1hz", {})
    if lp:
        plot_tempo = [np.nan if v is None else v for v in lp.get("tempo_bpm", [])]
        if any(np.isfinite(plot_tempo)):
            plt.figure(figsize=(12, 3))
            plt.plot(lp.get("t_s", []), plot_tempo)
            plt.title("Local Pulse — trailing-window causal estimate")
            plt.xlabel("Time (s)")
            plt.ylabel("BPM")
            plt.tight_layout()
            pulse_path = os.path.join(out_dir, f"{output_base}_local_pulse.png")
            plt.savefig(pulse_path, dpi=200); plt.close()

    # 11) Causal recurrence similarity
    recurrence_path = None
    rec_series = recurrence.get("time_series_1hz", {})
    if rec_series:
        plot_sim = [np.nan if v is None else v for v in rec_series.get("best_similarity", [])]
        if any(np.isfinite(plot_sim)):
            plt.figure(figsize=(12, 3))
            plt.plot(rec_series.get("t_s", []), plot_sim)
            plt.axhline(RECURRENCE_SIMILARITY_GATE, linestyle="--", alpha=0.5)
            plt.title("Recurrence — best causal fingerprint similarity (dashed: candidate gate)")
            plt.xlabel("Time (s)")
            plt.ylabel("Similarity (cosine)")
            plt.tight_layout()
            recurrence_path = os.path.join(out_dir, f"{output_base}_recurrence.png")
            plt.savefig(recurrence_path, dpi=200); plt.close()

    # 12) Vocal activity (optional learned channel; only when it heard something)
    vocals_path = None
    voc_series = vocals_block.get("time_series_1hz", {})
    if vocals_block.get("available") and voc_series:
        plot_activity = voc_series.get("vocal_activity", [])
        if plot_activity and any(v > 0.0 for v in plot_activity):
            plt.figure(figsize=(12, 3))
            plt.plot(voc_series.get("t_s", []), plot_activity)
            plt.title("Vocal Activity — gated transcription + DSP heuristic (learned layer)")
            plt.xlabel("Time (s)")
            plt.ylabel("Activity (0-1)")
            plt.tight_layout()
            vocals_path = os.path.join(out_dir, f"{output_base}_vocals.png")
            plt.savefig(vocals_path, dpi=200); plt.close()

    # 13) Spoken-word pitch contour (speech mode; nulls stay gaps)
    spoken_path = None
    if spoken_block.get("available"):
        tr = spoken_block.get("tracks", {})
        plot_midi = [np.nan if v is None else v for v in tr.get("pitch_midi", [])]
        if any(np.isfinite(plot_midi)):
            plt.figure(figsize=(12, 3))
            plt.plot(tr.get("t_s", []), plot_midi)
            for pa in spoken_block.get("pauses", []):
                plt.axvspan(pa["start_s"], pa["end_s"], alpha=0.15)
            plt.title("Spoken Word — pitch contour (shaded: measured pauses)")
            plt.xlabel("Time (s)")
            plt.ylabel("MIDI pitch (estimate)")
            plt.tight_layout()
            spoken_path = os.path.join(out_dir, f"{output_base}_spoken_word.png")
            plt.savefig(spoken_path, dpi=200); plt.close()

    # ---- JSON ----
    obj = {
        "meta": {
            "schema_version": "MME",
            "title": title,
            "artist": artist,
            "slug": output_base,
            "source_file": os.path.basename(audio_path),
            "duration_s": float(round(duration_s, 3)),
            "sr_hz": int(sr),
            "hop": int(HOP),
            "n_fft": int(N_FFT),
            "frame_dt_s": float(frame_dt_s),
            "created_utc": datetime.datetime.now(datetime.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "analysis_notes": (
                "MME fallback pipeline: soundfile/scipy load+resample, scipy.signal.stft, "
                "RMS/centroid/flatness/rolloff/band-energy/flux/onset proxies, "
                "time-domain dynamics, optional stereo mid/side cues, structural novelty, "
                "confidence-gated salient pitch contour, causal trailing-window local pulse, "
                "causal fingerprint recurrence, "
                "optional gated vocal/lyric channel (learned transcription layer, provenance-marked), "
                "spoken-word channel in speech mode (revision in spoken_word.revision; acoustic estimates with settings recorded), "
                "native rhythm onset + FFT autocorr + DP beat tracking, "
                "smooth STFT sensory chroma + separate lower/mid key-analysis chroma + key-profile correlation, "
                "1Hz aggregation, events, 10s interpretive map."
            ),
            "estimated_key": est_key,
            "key_method": key_method,
        },
        "time_series_1hz": {
            "t_s": t_s,
            "energy_rms": [float(x) for x in energy_1hz],
            "brightness_hz": [float(x) for x in bright_1hz],
            "spectral_flatness": [float(x) for x in flatness_1hz],
            "spectral_rolloff_85_hz": [float(x) for x in rolloff_1hz],
            "harmonic_change": [float(x) for x in harmonic_change],
            "structural_novelty": [float(x) for x in novelty_1hz],
            "spectral_flux": [float(x) for x in flux_1hz],
            "onset_strength": [float(x) for x in onset_1hz],
        },
        "spectral_bands": {
            "method": "STFT power ratio over broad fixed bands",
            "bands_hz": {name: [lo, hi] for name, lo, hi in SPECTRAL_BANDS_HZ},
            "time_series_1hz": {"t_s": t_s, **{name: [float(x) for x in vals] for name, vals in band_ratio_1hz.items()}},
        },
        "dynamics": dynamics,
        "spatial": spatial,
        "rhythm": rhythm,
        "local_pulse": local_pulse,
        "recurrence": recurrence,
        "vocals": vocals_block,
        "spoken_word": spoken_block,
        "melodic_contour": melodic_contour,
        "harmony": {
            "chroma_mean_12_C_to_B": [float(x) for x in chroma_mean],
            "chroma_bins_2s_C_to_B": chroma_bins_2s,
            "chroma_method": "smooth STFT chroma filterbank",
            "harmonic_change_method": "1s cosine distance between successive normalized chroma bins",
        },
        "structure": {
            "events": events,
            "novelty_method": "robustly scaled first-difference norm across energy/brightness/texture/band/onset/flux/chroma-change cues",
        },
        "interpretive_map": interpretive,
    }

    json_path = os.path.join(out_dir, f"{output_base}_sensory_object.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    return {
        "json": json_path,
        "waveform": wf_path,
        "mel": ms_path,
        "rms": rms_path,
        "centroid": sc_path,
        "texture": texture_path,
        "bands": bands_path,
        "novelty": novelty_path,
        "stereo": stereo_path,
        "salient_pitch": pitch_path,
        "local_pulse": pulse_path,
        "recurrence": recurrence_path,
        "vocals": vocals_path,
        "spoken_word": spoken_path,
    }

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--title", default="")
    ap.add_argument("--artist", default="")
    ap.add_argument(
        "--slug",
        default=None,
        help="Optional canonical output-name override; otherwise uses title + artist when provided, then the input audio filename",
    )
    ap.add_argument(
        "--no-vocals",
        action="store_true",
        help="Skip the optional vocal/lyric channel (it also degrades gracefully when faster-whisper is not installed)",
    )
    ap.add_argument(
        "--mode",
        choices=["music", "speech"],
        default="music",
        help="speech enables the 1.5 spoken-word path beside the music channels",
    )
    ap.add_argument(
        "--no-speech-transcription",
        action="store_true",
        help="speech mode: acoustic tracks only, do not run transcription",
    )
    ap.add_argument(
        "--initial-prompt",
        default="",
        help="speech mode: context line priming the transcriber (e.g. book title and names); recorded in the spoken block settings",
    )
    args = ap.parse_args()

    out = generate_mme(args.audio, args.out_dir, args.title, args.artist, args.slug, vocals=not args.no_vocals, mode=args.mode, speech_transcribe=not args.no_speech_transcription, speech_initial_prompt=args.initial_prompt)
    print("Wrote:", out)