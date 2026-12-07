"""Install a model checkpoint directory or ZIP archive with SHA256 verification."""

import argparse
from collections.abc import Iterable
from pathlib import Path
from shutil import copy2, copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from neuron_ripper.models.checkpoints.fingerprint import local_checkpoint_sha256
from neuron_ripper.storage import weights_dir

__all__ = ("DEFAULT_FILES", "install_snapshot", "main")

DEFAULT_FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
_OPTIONAL_DOCS = ("LICENSE", "NOTICE", "README.md", "SOURCE.md")


def install_snapshot(
    source: Path | str,
    destination: Path | str,
    *,
    files: Iterable[str] = DEFAULT_FILES,
    expected_hash: str | None = None,
    expected_sha256: str | None = None,
) -> Path:
    target_hash = expected_hash if expected_hash is not None else expected_sha256
    src = Path(source).expanduser()
    dst = Path(destination).expanduser()
    if not src.exists():
        raise FileNotFoundError(src)

    required_files = tuple(files)
    if dst.exists():
        if target_hash is None or local_checkpoint_sha256(dst) == target_hash:
            return dst
        raise FileExistsError(f"Different files already exist in {dst}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent, prefix=".import-") as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        if src.is_dir():
            _copy_from_dir(src, stage, required_files)
        else:
            _extract_from_zip(src, stage, required_files)

        if target_hash is not None:
            actual_sha256 = local_checkpoint_sha256(stage)
            if actual_sha256 != target_hash:
                raise ValueError(
                    f"Checkpoint SHA256 mismatch: expected {target_hash}, got {actual_sha256}"
                )

        try:
            stage.rename(dst)
        except OSError:
            if not dst.is_dir() or (
                target_hash is not None and local_checkpoint_sha256(dst) != target_hash
            ):
                raise
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to a checkpoint ZIP or directory")
    parser.add_argument("--model-id", required=True, help="Model identifier for weight storage")
    parser.add_argument("--revision", default="main", help="Model revision tag")
    parser.add_argument("--expected-sha256", default=None, help="Optional expected SHA256 hex digest")
    parser.add_argument(
        "--files",
        nargs="+",
        default=list(DEFAULT_FILES),
        help="Checkpoint filenames to stage",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Explicit target directory")
    args = parser.parse_args()

    dest = args.output_dir or weights_dir(args.model_id, args.revision)
    installed = install_snapshot(
        args.source,
        dest,
        files=args.files,
        expected_sha256=args.expected_sha256,
    )
    print(installed)


def _copy_from_dir(src: Path, stage: Path, required_files: tuple[str, ...]) -> None:
    for name in (*required_files, *_OPTIONAL_DOCS):
        path = src / name
        if name in required_files or path.is_file():
            copy2(path, stage / name)


def _extract_from_zip(src: Path, stage: Path, required_files: tuple[str, ...]) -> None:
    with ZipFile(src) as archive:
        # Resolve one common prefix; copy named files only, never extract arbitrary paths.
        configs = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == "config.json"]
        if len(configs) != 1:
            raise ValueError("The archive must contain one checkpoint with config.json")
        prefix = configs[0][: -len("config.json")]
        names = set(archive.namelist())
        for name in (*required_files, *_OPTIONAL_DOCS):
            member = prefix + name
            if name in required_files or member in names:
                with archive.open(member) as reader, (stage / name).open("wb") as writer:
                    copyfileobj(reader, writer, length=1024 * 1024)


if __name__ == "__main__":
    main()