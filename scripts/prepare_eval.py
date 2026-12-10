"""Create deterministic noisy/clean pairs from held-out LibriSpeech test-clean.

This is an English synthetic-noise conversion check, not an URGENT reproduction.
The original test-clean archive (CC BY 4.0) is downloaded from OpenSLR.
"""
import argparse
import hashlib
import io
import json
from math import gcd
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--root", default="data/eval")
    p.add_argument("--speakers", type=int, default=8)
    p.add_argument("--rates", nargs="+", type=int, default=[8000, 16000, 24000, 48000])
    p.add_argument("--seconds", nargs="+", type=int, default=[1, 5, 10])
    p.add_argument("--snr-db", nargs="+", type=float, default=[0, 10])
    args = p.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "test-clean.tar.gz"
    url = "https://www.openslr.org/resources/12/test-clean.tar.gz"
    if not archive.exists():
        part = archive.with_suffix(".partial")
        urllib.request.urlretrieve(url, part)
        part.replace(archive)
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_hash != "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23":
        raise ValueError("LibriSpeech test-clean archive SHA256 does not match the qualified dataset")
    rng = np.random.default_rng(20261210)
    selected, rows = set(), []
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            speaker = Path(member.name).name.split("-")[0]
            if speaker in selected:
                continue
            source = tf.extractfile(member)
            clean, sr = sf.read(io.BytesIO(source.read()), dtype="float32")
            if sr != 16000 or clean.ndim != 1 or len(clean) < max(args.seconds) * sr:
                continue
            selected.add(speaker)
            for rate in args.rates:
                factor = gcd(rate, sr)
                converted = resample_poly(clean, rate // factor, sr // factor).astype(np.float32)
                for seconds in args.seconds:
                    target = converted[:rate * seconds].copy()
                    target *= 0.8 / max(float(np.max(np.abs(target))), 1e-8)
                    for snr in args.snr_db:
                        identifier = f"{Path(member.name).stem}-{rate}-{seconds}s-{snr:g}dB"
                        noise = rng.standard_normal(len(target)).astype(np.float32)
                        noise *= np.sqrt(np.mean(target ** 2) /
                                         max(np.mean(noise ** 2), 1e-12) / (10 ** (snr / 10)))
                        noisy = target + noise
                        peak = max(1., float(np.max(np.abs(noisy))))
                        clean_path, noisy_path = root / f"{identifier}-clean.wav", root / f"{identifier}-noisy.wav"
                        sf.write(clean_path, target / peak, rate, subtype="FLOAT")
                        sf.write(noisy_path, noisy / peak, rate, subtype="FLOAT")
                        rows.append({"id": identifier, "noisy": noisy_path.name,
                                     "clean": clean_path.name, "sample_rate": rate,
                                     "source": member.name, "snr_db": snr,
                                     "degradation": "seeded additive white Gaussian noise",
                                     "language": "en", "source_license": "CC-BY-4.0"})
            if len(selected) >= args.speakers:
                break
    if len(selected) != args.speakers:
        raise ValueError("Insufficient eligible unique speakers")
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "provenance.json").write_text(json.dumps({
        "source": url, "archive_sha256": archive_hash,
        "seed": 20261210, "configuration": vars(args), "examples": len(rows),
        "speakers": sorted(selected), "limitation": "English, synthetic AWGN only; no multilingual or real-noise claim",
    }, indent=2) + "\n")
    print(len(rows), "pairs", flush=True)


if __name__ == "__main__":
    main()
