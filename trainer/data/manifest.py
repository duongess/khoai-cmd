"""Hash the source artifacts used by a prepared training run."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

from config import REPO_ROOT


SPLITS = ("train", "val", "test_auto", "val_copy")


def artifact_paths(data_dir: Path, model_dir: Path, tokenizer_json: Path) -> dict[str, Path]:
    return {"tokenizer_json": tokenizer_json, "vocab.bin": model_dir / "vocab.bin",
            **{f"{split}.jsonl": data_dir / f"{split}.jsonl" for split in SPLITS}}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(data_dir: Path, model_dir: Path, tokenizer_json: Path) -> Path:
    paths = artifact_paths(data_dir, model_dir, tokenizer_json)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    manifest = {"commit": commit, "run_name": os.environ.get("RUN_NAME", ""),
                "files": {key: {"path": str(path.resolve()),
                "sha256": sha256_file(path)} for key, path in paths.items()}}
    out = data_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def verify_manifest(data_dir: Path, model_dir: Path, tokenizer_json: Path) -> None:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        if (data_dir / "val_copy.jsonl").exists():
            raise FileNotFoundError(f"missing training manifest: {manifest_path}")
        return  # Existing datasets without a copy split keep their legacy behavior.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = artifact_paths(data_dir, model_dir, tokenizer_json)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError(f"invalid training manifest: {manifest_path}")
    for key, path in paths.items():
        entry = manifest["files"].get(key)
        if not isinstance(entry, dict) or entry.get("sha256") != sha256_file(path):
            raise ValueError(f"manifest SHA256 mismatch for {key}: {path}")
