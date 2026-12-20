#!/usr/bin/env python3
"""
General-purpose Marlin M495 resonance sweep G-code generator & audio analyzer.

Dependencies: Python 3 standard library + ffmpeg (for decoding audio files).

Examples:
  # 1. Generate G-code for a Y-axis sweep (15..90 Hz, 20 s/oct, 20 mm/s^2/Hz)
  python3 resonance_sweep.py gcode --axis Y --fmin 15 --fmax 90 --octave 20 --accel 20 -o sweep_y.gcode

  # 2. Analyze the recorded audio with the same parameters
  python3 resonance_sweep.py analyze y.m4a --axis Y --fmin 15 --fmax 90 --octave 20
"""

import argparse
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path


def sweep_duration(fmin: float, fmax: float, octave: float) -> float:
    return octave * math.log2(fmax / fmin)


def freq_at(t_rel: float, fmin: float, octave: float) -> float:
    return fmin * (2.0 ** (t_rel / octave))


def goertzel_power(samples, sr: int, freq: float) -> float:
    n = len(samples)
    if n == 0 or freq <= 0 or freq >= sr / 2:
        return 0.0
    w = 2.0 * math.pi * freq / sr
    c = 2.0 * math.cos(w)
    s0 = s1 = s2 = 0.0
    for x in samples:
        s0 = x + c * s1 - s2
        s2 = s1
        s1 = s0
    return max(0.0, (s1 * s1 + s2 * s2 - c * s1 * s2) / (n * n))


def decode_audio(src: Path, sr: int = 16000):
    if shutil.which("ffmpeg") is None:
        sys.exit("Error: ffmpeg not found in PATH. Install ffmpeg to decode audio files.")
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "audio.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), "-f", "wav", str(wav_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(str(wav_path), "rb") as w:
            rate = w.getframerate()
            n = w.getnframes()
            raw = w.readframes(n)
    samples = struct.unpack(f"<{n}h", raw)
    return rate, [v / 32768.0 for v in samples]


def score_tstart(samples, sr: int, t0: float, fmin: float, fmax: float, octave: float, n_probes: int = 14) -> float:
    """Score how strongly harmonics {1x, 2x, 3x} of the expected log sweep appear across [t0, t0 + D]."""
    dur = sweep_duration(fmin, fmax, octave)
    total = 0.0
    win = int(sr * 0.35)
    # Sample from 15%..95% of sweep where frequency is well above DC & mic roll-off
    for k in range(n_probes):
        frac = 0.15 + 0.80 * (k / max(1, n_probes - 1))
        t_rel = frac * dur
        t_abs = t0 + t_rel
        i0 = int(t_abs * sr) - win // 2
        i1 = i0 + win
        if i0 < 0 or i1 > len(samples):
            return -1.0
        seg = samples[i0:i1]
        e_tot = sum(x * x for x in seg) / win + 1e-12
        f = freq_at(t_rel, fmin, octave)
        # Sum narrowband harmonic energy relative to off-frequency neighbors
        h_on = (
            goertzel_power(seg, sr, f)
            + goertzel_power(seg, sr, 2.0 * f)
            + goertzel_power(seg, sr, 3.0 * f)
        )
        h_off = (
            goertzel_power(seg, sr, f * 1.13)
            + goertzel_power(seg, sr, 2.0 * f * 1.13)
            + goertzel_power(seg, sr, 3.0 * f * 1.13)
        )
        total += (h_on - h_off) / e_tot
    return total / n_probes


def find_sweep_start(samples, sr: int, fmin: float, fmax: float, octave: float):
    audio_dur = len(samples) / sr
    dur = sweep_duration(fmin, fmax, octave)
    max_t0 = audio_dur - dur
    if max_t0 < -0.5:
        sys.exit(
            f"Error: Audio ({audio_dur:.2f}s) is shorter than expected sweep ({dur:.2f}s). "
            "Check --fmin, --fmax, and --octave."
        )
    max_t0 = max(0.0, max_t0)

    # Coarse search (0.5 s steps)
    best_t0, best_score = 0.0, -1e9
    t = 0.0
    while t <= max_t0:
        sc = score_tstart(samples, sr, t, fmin, fmax, octave, n_probes=12)
        if sc > best_score:
            best_score, best_t0 = sc, t
        t += 0.5

    # Fine search (0.05 s steps around coarse peak)
    lo = max(0.0, best_t0 - 1.0)
    hi = min(max_t0, best_t0 + 1.0)
    t = lo
    while t <= hi:
        sc = score_tstart(samples, sr, t, fmin, fmax, octave, n_probes=18)
        if sc > best_score:
            best_score, best_t0 = sc, t
        t += 0.05

    return best_t0, best_score


def cmd_gcode(args):
    axis = args.axis.upper()
    dur = sweep_duration(args.fmin, args.fmax, args.octave)
    peak_accel = args.fmax * args.accel
    lines = [
        f"; Marlin M495 Resonance Sweep — Axis {axis}",
        f"; Range: {args.fmin:g}..{args.fmax:g} Hz | Octave: {args.octave:g} s/oct | Accel/Hz: {args.accel:g}",
        f"; Expected sweep duration: {dur:.2f} s | Peak accel at {args.fmax:g} Hz: {peak_accel:.0f} mm/s^2",
    ]
    if args.beep:
        lines.append("M300 P200 S1000")
    lines.append(f"M495 {axis} F{args.fmin:g} T{args.fmax:g} O{args.octave:g} A{args.accel:g} S")
    if args.beep:
        lines.append("M300 P200 S1000")
    gcode = "\n".join(lines) + "\n"

    if args.output:
        Path(args.output).write_text(gcode, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(gcode, end="")

    print("\nAfter recording, analyze with:")
    print(
        f"  python3 {Path(sys.argv[0]).name} analyze <recording.m4a> "
        f"--axis {axis} --fmin {args.fmin:g} --fmax {args.fmax:g} --octave {args.octave:g}"
    )


def cmd_analyze(args):
    axis = args.axis.upper()
    audio_path = Path(args.audio)
    if not audio_path.is_file():
        sys.exit(f"Error: File not found: {audio_path}")

    sr, samples = decode_audio(audio_path)
    audio_dur = len(samples) / sr
    dur = sweep_duration(args.fmin, args.fmax, args.octave)

    if args.tstart is not None:
        t_start = args.tstart
        lock_msg = f"manual (--tstart {t_start:.2f}s)"
    else:
        t_start, score = find_sweep_start(samples, sr, args.fmin, args.fmax, args.octave)
        lock_msg = f"auto harmonic lock (score={score:.3f})"

    t_end = t_start + dur
    print(f"=== Axis {axis} Resonance Analysis: {audio_path.name} ===")
    print(f"Audio: {audio_dur:.2f}s | Sweep: {args.fmin:g}..{args.fmax:g} Hz (O={args.octave:g} s/oct, D={dur:.2f}s)")
    print(f"Window: [{t_start:.2f}s .. {t_end:.2f}s] ({lock_msg})\n")

    # Compute RMS and accel-normalized RMS/f across the sweep
    step = 0.25
    win_half = 0.20
    rows = []
    t_rel = 0.0
    while t_rel <= dur:
        t_abs = t_start + t_rel
        i0 = max(0, int((t_abs - win_half) * sr))
        i1 = min(len(samples), int((t_abs + win_half) * sr))
        seg = samples[i0:i1]
        if len(seg) >= 100:
            rms = math.sqrt(sum(v * v for v in seg) / len(seg))
            fc = freq_at(t_rel, args.fmin, args.octave)
            rows.append((t_rel, fc, rms))
        t_rel += step

    # Skip first 0.5s when finding max to ignore any move-to-center transient at t=0
    valid_rows = [r for r in rows if r[0] >= 0.5]
    max_rms = max(r[2] for r in valid_rows)

    print("Time(s) | Freq(Hz) |  RMS(dB) | RMS/f | Amplitude")
    print("--------+----------+----------+-------+----------------------------------------")
    stride = max(1, len(rows) // 55)
    for i, (tr, fc, rms) in enumerate(rows):
        if i % stride == 0 and tr >= 0.5:
            db = 20.0 * math.log10((rms + 1e-12) / (max_rms + 1e-12))
            bar = "#" * int(40 * min(1.0, rms / (max_rms + 1e-12)))
            print(f" {tr:6.2f} | {fc:8.2f} | {db:7.1f}  | {rms/fc*1000:5.2f} | {bar}")

    # 3-point smoothed local maxima (skip initial 0.75s transient)
    sm = []
    for i in range(len(valid_rows)):
        lo, hi = max(0, i - 1), min(len(valid_rows), i + 2)
        avg = sum(valid_rows[j][2] for j in range(lo, hi)) / (hi - lo)
        sm.append((valid_rows[i][0], valid_rows[i][1], avg))

    peaks = [
        sm[i] for i in range(1, len(sm) - 1)
        if sm[i][2] > sm[i - 1][2] and sm[i][2] >= sm[i + 1][2]
    ]
    peaks_raw = sorted(peaks, key=lambda x: x[2], reverse=True)
    peaks_norm = sorted(peaks, key=lambda x: x[2] / x[1], reverse=True)

    print("\nTop raw RMS peaks:")
    for tr, fc, rms in peaks_raw[:5]:
        db = 20.0 * math.log10((rms + 1e-12) / (max_rms + 1e-12))
        print(f"  {fc:6.1f} Hz  (t={tr:5.2f}s, RMS={rms:.4f}, {db:+5.1f} dB, RMS/f={rms/fc*1000:.3f})")

    print("\nTop accel-normalized (RMS/f) peaks:")
    for tr, fc, rms in peaks_norm[:5]:
        print(f"  {fc:6.1f} Hz  (t={tr:5.2f}s, RMS={rms:.4f}, RMS/f={rms/fc*1000:.3f})")

    if peaks_raw:
        f_dom = peaks_raw[0][1]
        print("\nSuggested Marlin FT Motion commands:")
        print(f"  M493 {axis} C8 A{f_dom:.1f} I0.10    ; MZV shaper (sharpest corners)")
        print(f"  M493 {axis} C5 A{f_dom:.1f} I0.10    ; EI shaper  (wider suppression notch)")
        print("  M500")


def build_parser():
    p = argparse.ArgumentParser(
        description="Marlin M495 resonance sweep G-code generator & audio analyzer."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--axis", "-x", required=True, choices=["X", "Y", "Z", "x", "y", "z"], help="Axis to test")
        sp.add_argument("--fmin", type=float, default=15.0, help="Start frequency in Hz (default: 15)")
        sp.add_argument("--fmax", type=float, default=90.0, help="End frequency in Hz (default: 90)")
        sp.add_argument("--octave", "-O", type=float, default=20.0, help="Octave duration in seconds (default: 20)")

    pg = sub.add_parser("gcode", help="Generate M495 test G-code")
    add_common(pg)
    pg.add_argument("--accel", "-A", type=float, default=25.0, help="Acceleration per Hz (default: 25)")
    pg.add_argument("--no-beep", dest="beep", action="store_false", help="Omit M300 start/end beeps")
    pg.add_argument("-o", "--output", help="Write G-code to file instead of stdout")
    pg.set_defaults(func=cmd_gcode)

    pa = sub.add_parser("analyze", help="Analyze recorded audio from an M495 sweep")
    pa.add_argument("audio", help="Path to audio recording (m4a, wav, mp3, etc.)")
    add_common(pa)
    pa.add_argument("--tstart", type=float, default=None, help="Override auto-detected sweep start time (seconds)")
    pa.set_defaults(func=cmd_analyze)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.fmax <= args.fmin or args.fmin <= 0 or args.octave <= 0:
        sys.exit("Error: require 0 < fmin < fmax and octave > 0.")
    args.func(args)


if __name__ == "__main__":
    main()
