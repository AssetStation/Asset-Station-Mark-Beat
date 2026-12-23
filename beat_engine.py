"""
Asset Station — Beat This! ONNX Beat, Downbeat & Transient Engine
Memory-safe, chunked, zero-SciPy implementation.
Uses MIT-licensed CPJKU Beat This! (final0) + exact log-mel ONNX frontend.
Decodes any audio/video via FFmpeg -> 22050 Hz mono float32 PCM -> ONNX Runtime.
"""

import sys
import os
import gc
import json
import shutil
import atexit
import argparse
import warnings
import subprocess

warnings.filterwarnings("ignore")

import numpy as np
import onnxruntime as ort

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

SAMPLE_RATE = 22050
HOP_LENGTH = 441  # 50 frames/sec at 22050 Hz
FPS = 50.0
MAX_CHUNK_FRAMES = 1500  # 30.0s per Beat This! inference call
OVERLAP_FRAMES = 300     # 6.0s overlap (150 frames border per side)
BORDER_FRAMES = OVERLAP_FRAMES // 2

LOGMEL_CHUNK_SEC = 60.0       # Chunk log-mel ONNX to prevent huge STFT spikes
LOGMEL_OVERLAP_SEC = 1.0
HITS_CHUNK_SEC = 60.0         # Chunk FFT hit detector to cap peak RAM < ~15 MB
MAX_DECODE_SEC = 1800.0       # Hard 30-min source decode safety cap (~159 MB f32 PCM)
MIN_BASE_RAM_MB = 450.0       # Minimum free RAM required to load ONNX Runtime + models safely

_ACTIVE_FFMPEG_PROC = None


def get_available_ram_mb():
    """Return available system RAM in MB using stdlib only, or None if unavailable."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / (1024.0 * 1024.0)
        elif sys.platform == "darwin":
            out = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=3)
            page_size = 4096
            pages_avail = 0
            for line in out.splitlines():
                if "page size of" in line:
                    for tok in line.split():
                        if tok.isdigit():
                            page_size = int(tok)
                            break
                elif line.startswith(("Pages free:", "Pages inactive:", "Pages speculative:")):
                    val = line.split(":", 1)[1].strip().rstrip(".")
                    if val.isdigit():
                        pages_avail += int(val)
            if pages_avail > 0:
                return (pages_avail * page_size) / (1024.0 * 1024.0)
        elif os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return kb / 1024.0
    except Exception:
        pass
    return None


def check_ram_headroom(required_mb, stage_label="audio analysis"):
    avail = get_available_ram_mb()
    if avail is not None and avail < required_mb:
        raise MemoryError(
            f"Not enough free RAM for {stage_label} "
            f"(~{int(round(avail))} MB available, ~{int(round(required_mb))} MB needed). "
            f"Try purging AE/PR cache, closing unused apps, or selecting a shorter clip."
        )


def _cleanup_active_ffmpeg():
    global _ACTIVE_FFMPEG_PROC
    proc = _ACTIVE_FFMPEG_PROC
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
    _ACTIVE_FFMPEG_PROC = None


atexit.register(_cleanup_active_ffmpeg)


def maximum_filter1d_np(arr, size, cval=-1e9):
    """Exact pure-NumPy 1D sliding-window maximum (replaces scipy.ndimage.maximum_filter1d)."""
    arr = np.asarray(arr)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()
    win = max(1, int(size))
    if win == 1:
        return arr.copy()
    pad_left = win // 2
    pad_right = win - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="constant", constant_values=cval)
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)
    return np.max(windows, axis=-1)


def resolve_base_dirs():
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        parent_dir = os.path.dirname(exe_dir)
        return [parent_dir, exe_dir, os.getcwd()]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return [script_dir, os.path.dirname(script_dir), os.getcwd()]


def resolve_model_path(filename):
    for d in resolve_base_dirs():
        cand = os.path.join(d, filename)
        if os.path.exists(cand):
            return cand
        cand_models = os.path.join(d, "models", filename)
        if os.path.exists(cand_models):
            return cand_models
    return os.path.join(resolve_base_dirs()[0], filename)


def resolve_ffmpeg(explicit_path=""):
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path

    is_win = sys.platform == "win32"
    for root in resolve_base_dirs():
        cands = (
            [os.path.join(root, "bin", "win", "ffmpeg.exe")]
            if is_win
            else [
                os.path.join(root, "bin", "mac", "ffmpeg_arm64"),
                os.path.join(root, "bin", "mac", "ffmpeg"),
                os.path.join(root, "bin", "mac", "ffmpeg_macos"),
            ]
        )
        for c in cands:
            if os.path.exists(c):
                return c

    return shutil.which("ffmpeg") or "ffmpeg"


def decode_audio_pcm(media_path, ffmpeg_bin, start_sec=0.0, duration_sec=0.0, stretch_ratio=1.0, is_reversed=False):
    """Decode audio slice to 22050 Hz mono float32 numpy array via FFmpeg."""
    global _ACTIVE_FFMPEG_PROC
    if not os.path.exists(media_path):
        raise FileNotFoundError(f"Audio/media file not found: {media_path}")

    # Hard cap source duration to prevent extreme speed-up (e.g. 5% stretch) from decoding hours of PCM
    if duration_sec and duration_sec > MAX_DECODE_SEC:
        raise MemoryError(
            f"Selected source span is too long to decode safely ({int(round(duration_sec))}s > {int(MAX_DECODE_SEC)}s limit). "
            f"Please shorten the clip or pre-compose/render it first."
        )

    est_dur = duration_sec if duration_sec and duration_sec > 0.0 else 0.0
    if est_dur > 0.0:
        src_mb = (est_dur * SAMPLE_RATE * 4.0) / (1024.0 * 1024.0)
        out_mb = src_mb * (stretch_ratio if stretch_ratio > 0 else 1.0)
        # Allow headroom for raw_bytes + float32 copy + optional stretch/reverse + ORT runtime
        needed_mb = max(MIN_BASE_RAM_MB, src_mb * 2.2 + (out_mb if abs(stretch_ratio - 1.0) > 0.005 else 0.0) + 280.0)
        check_ram_headroom(needed_mb, "decoding this audio clip")
    else:
        check_ram_headroom(MIN_BASE_RAM_MB, "starting MarkBeat")

    cmd = [ffmpeg_bin, "-v", "error", "-nostdin"]
    if start_sec and start_sec > 0.0:
        cmd += ["-ss", f"{start_sec:.6f}"]
    cmd += ["-i", media_path]
    if duration_sec and duration_sec > 0.0:
        cmd += ["-t", f"{duration_sec:.6f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"]

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    _ACTIVE_FFMPEG_PROC = proc
    try:
        raw_bytes, err_bytes = proc.communicate()
    finally:
        _ACTIVE_FFMPEG_PROC = None

    if proc.returncode != 0:
        err_msg = err_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg decode failed (code {proc.returncode}): {err_msg}")

    if not raw_bytes:
        return np.zeros(0, dtype=np.float32)

    audio = np.frombuffer(raw_bytes, dtype=np.float32).copy()
    del raw_bytes, err_bytes

    if stretch_ratio and abs(stretch_ratio - 1.0) > 0.005:
        target_len = max(1, int(round(len(audio) * stretch_ratio)))
        old_idx = np.linspace(0.0, 1.0, num=len(audio), endpoint=False, dtype=np.float32)
        new_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float32)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
        del old_idx, new_idx

    if is_reversed:
        audio = audio[::-1].copy()

    return audio


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def compute_logmel_chunked(audio, logmel_session):
    """
    Run exact Beat This! logmel.onnx frontend in bounded chunks to cap peak STFT RAM.
    Aligns overlapping chunk boundaries to exact HOP_LENGTH (441) multiples.
    """
    inp_name = logmel_session.get_inputs()[0].name
    out_name = logmel_session.get_outputs()[0].name

    chunk_samples = int(LOGMEL_CHUNK_SEC * SAMPLE_RATE)
    # Round to exact multiple of HOP_LENGTH so chunk frames line up seamlessly
    chunk_samples = (chunk_samples // HOP_LENGTH) * HOP_LENGTH
    overlap_frames = int(LOGMEL_OVERLAP_SEC * FPS)  # 50 frames (1.0s)
    overlap_samples = overlap_frames * HOP_LENGTH

    n_samples = len(audio)
    if n_samples <= chunk_samples + overlap_samples:
        wav = audio.reshape(1, -1).astype(np.float32, copy=False)
        mel = logmel_session.run([out_name], {inp_name: wav})[0]
        if mel.ndim == 3:
            mel = mel[0]
        return mel.astype(np.float32)

    parts = []
    pos = 0
    while pos < n_samples:
        seg_start = max(0, pos - overlap_samples)
        seg_end = min(n_samples, pos + chunk_samples + overlap_samples)
        wav = audio[seg_start:seg_end].reshape(1, -1).astype(np.float32, copy=False)
        mel_c = logmel_session.run([out_name], {inp_name: wav})[0]
        if mel_c.ndim == 3:
            mel_c = mel_c[0]

        trim_left = (pos - seg_start) // HOP_LENGTH
        keep_end_samples = min(n_samples, pos + chunk_samples)
        keep_frames = int(round((keep_end_samples - pos) / HOP_LENGTH))

        if keep_end_samples >= n_samples:
            part = mel_c[trim_left:]
        else:
            part = mel_c[trim_left : trim_left + keep_frames]

        if part.shape[0] > 0:
            parts.append(part.astype(np.float32, copy=False))
        pos += chunk_samples

    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 128), dtype=np.float32)


def run_beat_this_chunked(mel, beat_session):
    """Run Beat This! ONNX in overlapping <=1500-frame chunks with border trimming."""
    n_frames = mel.shape[0]
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    inp_name = beat_session.get_inputs()[0].name
    out_names = [o.name for o in beat_session.get_outputs()]

    beat_out = np.full(n_frames, -100.0, dtype=np.float32)
    downbeat_out = np.full(n_frames, -100.0, dtype=np.float32)

    if n_frames <= MAX_CHUNK_FRAMES:
        inp = mel[np.newaxis, :, :]
        b_logits, d_logits = beat_session.run(out_names, {inp_name: inp})
        return np.squeeze(b_logits, axis=0).astype(np.float32), np.squeeze(d_logits, axis=0).astype(np.float32)

    step = MAX_CHUNK_FRAMES - OVERLAP_FRAMES
    starts = list(range(0, max(1, n_frames - MAX_CHUNK_FRAMES), step))
    last_start = n_frames - MAX_CHUNK_FRAMES
    if not starts or starts[-1] < last_start:
        starts.append(last_start)

    for idx, start in enumerate(starts):
        end = start + MAX_CHUNK_FRAMES
        chunk = mel[start:end][np.newaxis, :, :]
        b_logits, d_logits = beat_session.run(out_names, {inp_name: chunk})
        b_c = np.squeeze(b_logits, axis=0).astype(np.float32)
        d_c = np.squeeze(d_logits, axis=0).astype(np.float32)

        trim_left = 0 if idx == 0 else BORDER_FRAMES
        trim_right = 0 if idx == len(starts) - 1 else BORDER_FRAMES

        dst_start = start + trim_left
        dst_end = end - trim_right
        src_start = trim_left
        src_end = MAX_CHUNK_FRAMES - trim_right

        beat_out[dst_start:dst_end] = b_c[src_start:src_end]
        downbeat_out[dst_start:dst_end] = d_c[src_start:src_end]

    return beat_out, downbeat_out


def pick_beat_peaks(logits, threshold_logit=0.0, min_distance_frames=7, fps=FPS):
    """Beat This! minimal peak picking with plateau collapse & parabolic sub-frame refinement."""
    if len(logits) == 0:
        return []

    win_size = max(3, int(min_distance_frames) | 1)
    local_max = maximum_filter1d_np(logits, size=win_size, cval=-1e9)
    is_peak = (logits == local_max) & (logits > threshold_logit)
    raw_idx = np.flatnonzero(is_peak)
    if len(raw_idx) == 0:
        return []

    peaks = []
    probs = sigmoid(logits)
    group = [int(raw_idx[0])]
    min_gap = max(2, win_size // 2)

    def flush_group(g):
        mid = (g[0] + g[-1]) / 2.0
        idx = int(round(mid))
        if len(g) == 1 and 0 < idx < len(logits) - 1:
            y0, y1, y2 = float(logits[idx - 1]), float(logits[idx]), float(logits[idx + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-6:
                offset = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
                mid = idx + offset
        peaks.append((mid / fps, float(probs[idx]), mid))

    for i in raw_idx[1:]:
        i = int(i)
        if i - group[-1] <= min_gap:
            group.append(i)
        else:
            flush_group(group)
            group = [i]
    flush_group(group)

    return peaks


def align_downbeats_to_beats(beat_peaks, downbeat_peaks, max_snap_sec=0.09):
    if not beat_peaks or not downbeat_peaks:
        return set()

    beat_times = np.array([p[0] for p in beat_peaks], dtype=np.float64)
    downbeat_indices = set()
    for dt, _, _ in downbeat_peaks:
        diffs = np.abs(beat_times - dt)
        best_i = int(np.argmin(diffs))
        if diffs[best_i] <= max_snap_sec:
            downbeat_indices.add(best_i)
    return downbeat_indices


def estimate_bpm_and_meter(beats):
    if len(beats) < 2:
        return 0.0, 4

    times = np.array([b["time"] for b in beats], dtype=np.float64)
    ibis = np.diff(times)
    valid = ibis[(ibis >= 0.25) & (ibis <= 1.5)]
    if len(valid) == 0:
        valid = ibis[ibis > 0.05]
    if len(valid) == 0:
        return 0.0, 4

    median_ibi = float(np.median(valid))
    bpm = 60.0 / median_ibi if median_ibi > 0 else 0.0

    db_indices = [i for i, b in enumerate(beats) if b.get("isDownbeat")]
    meter = 4
    if len(db_indices) >= 3:
        bar_lens = np.diff(db_indices)
        valid_bars = bar_lens[(bar_lens >= 2) & (bar_lens <= 12)]
        if len(valid_bars) > 0:
            vals, counts = np.unique(valid_bars, return_counts=True)
            meter = int(vals[int(np.argmax(counts))])

    return round(bpm, 1), meter


def detect_hits_spectral_flux(audio, sr=SAMPLE_RATE, min_gap_sec=0.10):
    """
    Chunked multi-band spectral-flux transient detector (for /markbeat hits mode).
    Processes in 60s chunks so peak FFT RAM stays < ~15 MB even on 15-minute clips.
    """
    if len(audio) < 1024:
        return []

    n_fft = 1024
    hop = 256
    fps = sr / hop
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    low_mid_mask = (freqs >= 40) & (freqs <= 4500)

    chunk_samples = int(HITS_CHUNK_SEC * sr)
    chunk_samples = (chunk_samples // hop) * hop
    env_parts = []
    prev_last_spec = None
    pos = 0

    while pos < len(audio):
        seg_end = min(len(audio), pos + chunk_samples + (n_fft - hop))
        seg = audio[pos:seg_end]
        if len(seg) < n_fft:
            break

        n_frames = 1 + (len(seg) - n_fft) // hop
        strides = (seg.strides[0] * hop, seg.strides[0])
        frames = np.lib.stride_tricks.as_strided(seg, shape=(n_frames, n_fft), strides=strides)
        log_spec = np.log1p(100.0 * np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)))

        if prev_last_spec is None:
            diff = np.diff(log_spec, axis=0, prepend=log_spec[:1])
        else:
            diff = np.diff(log_spec, axis=0, prepend=prev_last_spec)
        prev_last_spec = log_spec[-1:].copy()

        pos_diff = np.maximum(0.0, diff)
        flux = np.sum(pos_diff, axis=1).astype(np.float32)
        flux_lm = np.sum(pos_diff[:, low_mid_mask], axis=1).astype(np.float32)
        env_parts.append(0.65 * flux_lm + 0.35 * flux)

        del log_spec, diff, pos_diff, flux, flux_lm
        pos += chunk_samples

    if not env_parts:
        return []

    env = np.concatenate(env_parts, axis=0)
    del env_parts
    max_val = float(np.max(env))
    if max_val < 1e-6:
        return []
    env /= max_val

    k = max(5, int(round(0.7 * fps)) | 1)
    pad = k // 2
    padded = np.pad(env, pad, mode="edge")
    csum = np.concatenate(([0.0], np.cumsum(padded)))
    local_mean = (csum[k:] - csum[:-k]) / k

    min_gap_frames = max(3, int(round(min_gap_sec * fps)))
    local_max = maximum_filter1d_np(env, size=min_gap_frames * 2 + 1, cval=0.0)
    threshold = np.maximum(local_mean * 1.65 + 0.08, 0.14)
    idx_list = np.flatnonzero((env == local_max) & (env > threshold))

    hits = []
    for idx in idx_list:
        idx = int(idx)
        pos_f = float(idx)
        if 0 < idx < len(env) - 1:
            y0, y1, y2 = float(env[idx - 1]), float(env[idx]), float(env[idx + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-6:
                pos_f = idx + max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
        # Center of STFT window matches neural beat timing (~20 ms closer than 0.25)
        t = (pos_f * hop + n_fft * 0.5) / sr
        hits.append({"time": round(max(0.0, t), 4), "strength": round(float(env[idx]), 3)})

    return hits


def compute_energy_profile(audio, bins=160):
    if len(audio) == 0:
        return []
    bins = max(16, min(bins, 320))
    chunk = max(1, len(audio) // bins)
    usable = chunk * bins
    if usable > len(audio):
        return [float(np.sqrt(np.mean(audio ** 2)))]
    reshaped = audio[:usable].reshape(bins, chunk)
    rms = np.sqrt(np.mean(reshaped ** 2, axis=1))
    peak = float(np.max(rms))
    if peak < 1e-6:
        return [0.0] * bins
    return [round(float(v / peak), 3) for v in rms]


def create_ort_session(model_path, use_gpu=False):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    available = ort.get_available_providers()
    providers = []
    if use_gpu:
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "ROCMExecutionProvider"):
            if p in available:
                providers.append(p)
    providers.append("CPUExecutionProvider")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Keep RAM bounded and leave CPU cores free for AE/PR UI responsiveness
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    cpu_cnt = os.cpu_count() or 2
    opts.intra_op_num_threads = max(1, min(4, cpu_cnt - 1))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


def analyze_audio(
    media_path,
    ffmpeg_bin="",
    start_sec=0.0,
    duration_sec=0.0,
    stretch_ratio=1.0,
    is_reversed=False,
    sensitivity="medium",
    use_gpu=False,
    model_name="beat_this_final0.onnx",
    logmel_name="logmel.onnx",
):
    ff = resolve_ffmpeg(ffmpeg_bin)
    audio = decode_audio_pcm(
        media_path,
        ff,
        start_sec=start_sec,
        duration_sec=duration_sec,
        stretch_ratio=stretch_ratio,
        is_reversed=is_reversed,
    )

    total_dur = len(audio) / SAMPLE_RATE if len(audio) > 0 else 0.0
    if len(audio) < int(SAMPLE_RATE * 0.25):
        return {
            "status": "success",
            "engine": "beat_this_final0",
            "duration_sec": round(total_dur, 3),
            "bpm": 0.0,
            "time_signature": 4,
            "beats": [],
            "downbeats": [],
            "hits": [],
            "energy_profile": [],
            "silent": True,
        }

    rms_all = float(np.sqrt(np.mean(audio ** 2)))
    if rms_all < 1e-4:
        return {
            "status": "success",
            "engine": "beat_this_final0",
            "duration_sec": round(total_dur, 3),
            "bpm": 0.0,
            "time_signature": 4,
            "beats": [],
            "downbeats": [],
            "hits": [],
            "energy_profile": [0.0] * 120,
            "silent": True,
        }

    max_abs = float(np.max(np.abs(audio)))
    if 1e-5 < max_abs < 0.08:
        audio *= (0.5 / max_abs)

    # Save head RMS for silent-edge phantom beat suppression before freeing audio
    head = audio[: int(SAMPLE_RATE * 0.04)]
    head_silent = len(head) == 0 or float(np.sqrt(np.mean(head ** 2))) < 5e-4

    # Precompute lightweight waveform & hits before loading the large neural model
    print("PROGRESS:Analyzing waveform & transient hits...", file=sys.stderr, flush=True)
    hit_gap = {"low": 0.24, "medium": 0.13, "high": 0.08}.get(str(sensitivity).lower(), 0.13)
    hits = detect_hits_spectral_flux(audio, sr=SAMPLE_RATE, min_gap_sec=hit_gap)
    energy_profile = compute_energy_profile(audio, bins=160)

    # Stage 1: log-mel frontend (freed immediately before loading beat model!)
    print("PROGRESS:Extracting log-mel spectrogram...", file=sys.stderr, flush=True)
    logmel_path = resolve_model_path(logmel_name)
    model_path = resolve_model_path(model_name)

    logmel_sess = create_ort_session(logmel_path, use_gpu=False)
    mel = compute_logmel_chunked(audio, logmel_sess)
    del logmel_sess, audio
    gc.collect()

    # Stage 2: Beat This! neural beat & downbeat inference (freed immediately after!)
    check_ram_headroom(320.0, "loading the Beat This! neural model")
    print("PROGRESS:Running neural beat & downbeat model...", file=sys.stderr, flush=True)
    beat_sess = create_ort_session(model_path, use_gpu=use_gpu)
    beat_logits, downbeat_logits = run_beat_this_chunked(mel, beat_sess)
    del beat_sess, mel
    gc.collect()

    sens_map = {"low": 0.65, "medium": 0.0, "high": -0.75}
    thr = sens_map.get(str(sensitivity).lower(), 0.0)

    beat_peaks = pick_beat_peaks(beat_logits, threshold_logit=thr, min_distance_frames=7, fps=FPS)
    downbeat_peaks = pick_beat_peaks(downbeat_logits, threshold_logit=thr, min_distance_frames=11, fps=FPS)
    del beat_logits, downbeat_logits

    if beat_peaks and beat_peaks[0][0] < 0.04 and head_silent:
        beat_peaks = beat_peaks[1:]

    downbeat_set = align_downbeats_to_beats(beat_peaks, downbeat_peaks, max_snap_sec=0.09)

    beats = []
    bar_num = 0
    beat_in_bar = 0
    for i, (t, strength, _) in enumerate(beat_peaks):
        is_db = i in downbeat_set
        if is_db:
            bar_num += 1
            beat_in_bar = 1
        else:
            beat_in_bar = (beat_in_bar + 1) if bar_num > 0 else (i + 1)
        beats.append({
            "time": round(float(t), 4),
            "strength": round(float(strength), 3),
            "isDownbeat": bool(is_db),
            "bar": bar_num if bar_num > 0 else 0,
            "beatInBar": beat_in_bar,
        })

    downbeats = [b for b in beats if b["isDownbeat"]]
    if not downbeats and downbeat_peaks:
        for idx_d, (dt, ds, _) in enumerate(downbeat_peaks):
            downbeats.append({
                "time": round(float(dt), 4),
                "strength": round(float(ds), 3),
                "isDownbeat": True,
                "bar": idx_d + 1,
                "beatInBar": 1,
            })

    bpm, meter = estimate_bpm_and_meter(beats)

    return {
        "status": "success",
        "engine": "beat_this_final0",
        "duration_sec": round(total_dur, 3),
        "bpm": bpm,
        "time_signature": meter,
        "beats": beats,
        "downbeats": downbeats,
        "hits": hits,
        "energy_profile": energy_profile,
        "silent": False,
    }


def main():
    parser = argparse.ArgumentParser(description="Asset Station Beat This! ONNX Engine")
    parser.add_argument("--input", required=True, help="Path to source audio or video file")
    parser.add_argument("--ffmpeg", default="", help="Explicit path to FFmpeg binary")
    parser.add_argument("--start", type=float, default=0.0, help="Start offset in source file (seconds)")
    parser.add_argument("--duration", type=float, default=0.0, help="Duration to analyze from source (seconds, 0=full)")
    parser.add_argument("--stretch", type=float, default=1.0, help="Time stretch ratio (timeline/source)")
    parser.add_argument("--reverse", action="store_true", help="Reverse decoded audio before tracking")
    parser.add_argument("--sensitivity", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--gpu", action="store_true", help="Prefer GPU execution provider if available")
    parser.add_argument("--model", default="beat_this_final0.onnx", help="Beat model filename or path")
    parser.add_argument("--logmel", default="logmel.onnx", help="Log-mel frontend filename or path")
    parser.add_argument("--output", default="", help="Optional output JSON file path")
    args = parser.parse_args()

    try:
        result = analyze_audio(
            media_path=args.input,
            ffmpeg_bin=args.ffmpeg,
            start_sec=max(0.0, args.start),
            duration_sec=max(0.0, args.duration),
            stretch_ratio=max(0.05, args.stretch),
            is_reversed=bool(args.reverse),
            sensitivity=args.sensitivity,
            use_gpu=bool(args.gpu),
            model_name=args.model,
            logmel_name=args.logmel,
        )
        payload = json.dumps(result, ensure_ascii=False)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(payload)
            print(json.dumps({"status": "success", "output": args.output}), flush=True)
        else:
            print(payload, flush=True)
    except Exception as e:
        raw_msg = str(e)
        if isinstance(e, MemoryError) or any(k in raw_msg.lower() for k in ("bad allocation", "failed to allocate", "out of memory", "memoryerror")):
            if "not enough free ram" in raw_msg.lower() or "too long to decode" in raw_msg.lower():
                friendly_msg = raw_msg
            else:
                friendly_msg = (
                    "Not enough free RAM to complete MarkBeat analysis. "
                    "Try purging AE/PR cache, closing unused apps, or selecting a shorter clip."
                )
            err_payload = json.dumps({"status": "error", "message": friendly_msg}, ensure_ascii=False)
        else:
            err_payload = json.dumps({"status": "error", "message": raw_msg}, ensure_ascii=False)
        if args.output:
            try:
                with open(args.output, "w", encoding="utf-8") as f:
                    f.write(err_payload)
            except Exception:
                pass
        print(err_payload, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
