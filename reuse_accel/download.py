"""Download a complete immutable model snapshot, verifying upstream LFS hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from . import MODEL_ID, MODEL_REVISION


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest, revision=MODEL_REVISION):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{MODEL_ID}/tree/{revision}?recursive=true"
    with urllib.request.urlopen(api, timeout=60) as response:
        files = json.load(response)
    evidence = {}
    for item in files:
        if item["type"] != "file":
            continue
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe upstream path")
        path = dest / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = item.get("lfs", {}).get("oid")
        if not path.exists() or (expected and sha256(path) != expected):
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{revision}/{relative.as_posix()}"
            partial = path.with_suffix(path.suffix + ".partial")
            with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as out:
                while chunk := source.read(1024 * 1024):
                    out.write(chunk)
            if expected and sha256(partial) != expected:
                raise ValueError(f"SHA256 mismatch: {relative}")
            partial.replace(path)
        evidence[relative.as_posix()] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        print(relative, path.stat().st_size, flush=True)
    (dest / "snapshot.json").write_text(json.dumps({
        "repo_id": MODEL_ID, "revision": revision, "files": evidence,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dest", default="artifacts/upstream")
    parser.add_argument("--revision", default=MODEL_REVISION)
    args = parser.parse_args()
    download(args.dest, args.revision)
