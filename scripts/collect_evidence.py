"""Copy portable metadata into reports/raw; audio and binary plans stay in artifacts."""
import hashlib
from pathlib import Path
import shutil


out = Path("reports")
out.mkdir(exist_ok=True)
for name in ("results", "engines", "logs"):
    for source in (Path("artifacts") / name).rglob("*"):
        if source.is_file() and source.suffix in (".json", ".jsonl", ".log"):
            target = out / "raw" / source.relative_to("artifacts")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
for source, target in (
    ("artifacts/environment.json", "environment.json"),
    ("artifacts/container.json", "container.json"),
    ("artifacts/selection.json", "selected_configuration.json"),
    ("artifacts/triton_matrix_selection.json", "triton_matrix_selection.json"),
    ("artifacts/upstream/snapshot.json", "model_snapshot.json"),
    ("data/eval/provenance.json", "dataset_provenance.json"),
    ("data/eval/manifest.jsonl", "dataset_manifest.jsonl"),
    ("artifacts/telemetry.csv", "gpu_telemetry.csv"),
):
    if Path(source).exists():
        shutil.copy2(source, out / target)
files = sorted(p for p in out.rglob("*") if p.is_file() and
               "artifacts" not in p.parts and "data" not in p.parts and
               p.name != "SHA256SUMS" and p.suffix != ".gz")
(out / "SHA256SUMS").write_text("".join(
    hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(out)) + "\n"
    for p in files))
print(f"Collected metadata; hashed {len(files)} report files")
