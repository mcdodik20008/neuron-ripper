"""Identify a Hugging Face checkpoint by its on-disk model and tokenizer files."""

from hashlib import sha256
from pathlib import Path


def local_checkpoint_sha256(source):
    directory = Path(source).expanduser()
    if not directory.is_dir():
        return None
    digest = sha256()
    suffixes = {".safetensors", ".bin", ".json", ".txt", ".model", ".jinja"}
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if path.is_file() and path.suffix in suffixes:
            digest.update(path.name.encode("utf-8") + b"\0")
            digest.update(path.stat().st_size.to_bytes(8, "big"))
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()
