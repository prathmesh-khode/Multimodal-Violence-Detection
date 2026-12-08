"""
diag_ast_file.py — Offline check that AST reacts to REAL audio, and what the
AST calibrator does to it. No camera, no threads, no fusion.

Decodes the audio of a media file, slides a 10 s window across it exactly as
the live AudioBuffer would (zero-padded at the start), and prints per second:
  audio loudness (RMS) | raw AST score | calibrated AST score

Run from D:\\integration_system\\integration\\ :
    python diag_ast_file.py --media "C:\\Users\\user\\Downloads\\m2-res_1080p.mp4"
"""
import argparse
import subprocess
import numpy as np

import config
from wrappers.ast_wrapper import ASTWrapper
from calibration.calibrator_utils import load_calibrator, apply_calibrator


def decode_audio(path, sr):
    cmd = ["ffmpeg", "-nostdin", "-i", path, "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
           "-ac", "1", "-ar", str(sr), "-loglevel", "error", "-"]
    p = subprocess.run(cmd, capture_output=True)
    data = p.stdout[: len(p.stdout) // 4 * 4]
    if p.returncode != 0 or not data:
        print(f"NO AUDIO DECODED (ffmpeg exit {p.returncode}): "
              f"{p.stderr.decode(errors='replace').strip() or 'no audio track'}")
        return None
    return np.frombuffer(data, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", required=True)
    ap.add_argument("--hop", type=float, default=1.0, help="seconds between windows")
    args = ap.parse_args()

    sr = config.AST_SAMPLE_RATE
    win = int(config.AST_DURATION_S * sr)
    wav = decode_audio(args.media, sr)
    if wav is None:
        return
    print(f"Decoded {len(wav) / sr:.1f}s of audio.\n")

    model = ASTWrapper()
    cal = load_calibrator(config.CALIBRATOR_PATHS["ast"])

    print(f"{'t(s)':>6} {'RMS':>8} {'raw':>10} {'calibrated':>11}")
    raws, cals = [], []
    for end in range(int(args.hop * sr), len(wav) + 1, int(args.hop * sr)):
        w = wav[max(0, end - win):end]
        if len(w) < win:                                  # same start-of-stream padding as AudioBuffer
            w = np.concatenate([np.zeros(win - len(w), np.float32), w])
        raw = float(model.predict(w))
        c = float(apply_calibrator(cal, raw))
        raws.append(raw); cals.append(c)
        print(f"{end / sr:>6.1f} {np.sqrt(np.mean(w[-2 * sr:] ** 2)):>8.4f} {raw:>10.5f} {c:>11.4f}")

    raws, cals = np.array(raws), np.array(cals)
    print("\nSUMMARY")
    print(f"  raw        min {raws.min():.5f}  max {raws.max():.5f}  std {raws.std():.5f}")
    print(f"  calibrated min {cals.min():.4f}  max {cals.max():.4f}  std {cals.std():.4f}")
    if raws.std() < 1e-4:
        print("  -> AST raw score is essentially CONSTANT on this audio: model/wrapper problem.")
    elif cals.std() < 1e-3:
        print("  -> raw score varies but the CALIBRATED score is constant: the AST calibrator is saturated/bad.")
    elif cals.min() > 0.95 or cals.max() < 0.05:
        print("  -> calibrated score is pinned near one extreme: check the AST calibrator fit.")
    else:
        print("  -> AST responds to the audio and the calibrator maps it to a usable range.")


if __name__ == "__main__":
    main()
