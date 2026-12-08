"""Check Nushan's recordings before upload. Standard library only.

Flags takes that are clipped, too quiet, too short/long for their text, or
have long silences, so they can be re-recorded while the mic set-up is fresh.

Usage:
    python scripts/check_takes.py [--dir data/recordings]
Writes data/reports/check_<date>.csv and prints a summary per session.
"""
import argparse
import array
import csv
import datetime as dt
import math
import wave
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_env  # noqa: E402


def stats(path: Path):
    with wave.open(str(path), "rb") as w:
        rate, n, sw, ch = w.getframerate(), w.getnframes(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(n)
    if sw != 2:
        return {"secs": n / rate, "peak": 0, "rms_db": -99, "silence_max": 0, "rate": rate}
    a = array.array("h", raw)
    if ch > 1:
        a = a[::ch]
    peak = max((abs(x) for x in a), default=0) / 32768
    sq = sum(x * x for x in a) / max(1, len(a))
    rms_db = 20 * math.log10(math.sqrt(sq) / 32768 + 1e-9)
    # longest silent stretch (20 ms frames under -45 dBFS) inside the take
    fr = max(1, rate // 50)
    thr = 32768 * 10 ** (-45 / 20)
    run = best = 0
    for i in range(0, len(a) - fr, fr):
        seg = a[i : i + fr]
        if max(abs(x) for x in seg) < thr:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return {"secs": len(a) / rate, "peak": peak, "rms_db": rms_db, "silence_max": best * 0.02, "rate": rate}


def main():
    env = load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=env["RECORDINGS_DIR"])
    args = ap.parse_args()
    root = Path(args.dir)
    rows, total = [], 0.0
    for meta in sorted(root.glob("session_*/metadata.csv")):
        sess = meta.parent.name
        with open(meta, encoding="utf-8") as fh:
            items = list(csv.DictReader(fh, delimiter="|"))
        bad = 0
        for it in items:
            p = meta.parent / it["audio_file"]
            if not p.exists():
                rows.append([sess, it["audio_file"], "", "", "", "", "MISSING", it["text"]])
                bad += 1
                continue
            s = stats(p)
            total += s["secs"]
            words = len(it["text"].split())
            spw = s["secs"] / max(1, words)
            issues = []
            if s["peak"] > 0.97:
                issues.append("clipped")
            if s["rms_db"] < -38:
                issues.append("too quiet")
            if spw < 0.25:
                issues.append("too fast/short")
            if spw > 1.3:
                issues.append("too slow/long")
            if s["silence_max"] > 1.5:
                issues.append(f"pause {s['silence_max']:.1f}s")
            if issues:
                bad += 1
            rows.append([sess, it["audio_file"], f"{s['secs']:.1f}", f"{s['peak']:.2f}", f"{s['rms_db']:.0f}",
                         f"{spw:.2f}", "; ".join(issues), it["text"]])
        print(f"{sess}: {len(items)} takes, {bad} to look at")
    out = ROOT / "data" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"check_{dt.date.today().isoformat()}.csv"
    with open(f, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "file", "seconds", "peak", "rms_dB", "sec_per_word", "issues", "text"])
        w.writerows(rows)
    print(f"\n{total / 3600:.2f} hours recorded. Report: {f}")


if __name__ == "__main__":
    main()
