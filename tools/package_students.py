"""Build the student ZIP from project sources and the curated reference results."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("neuron_ripper", "tests", "tools")
DOCUMENTS = ("README.md", "requirements-qwen.txt", ".gitignore", ".gitattributes")
BENCHMARK_FILES = ("README.md", "cruxeval/cruxeval_LICENSE.txt", "evalplus/Dockerfile", "evalplus/requirements.txt")
REFERENCE_FILES = {
    "layer-surgery": ("report.json", "summary.md"),
    "task-channels": ("report.json", "summary.md", "single_channels.json", "single_channels.md", "layers.png"),
    "cross-primary": ("report.json", "summary.md", "comparison.md"),
    "cross-controls": ("report.json", "summary.md"),
    "phase-timing": ("report.json", "summary.md"),
}


def student_files(root):
    files = [root / name for name in DOCUMENTS]
    benchmarks = root / "neuron_ripper/experiments/code_benchmarks"
    files.extend(benchmarks / name for name in BENCHMARK_FILES)
    corpus = root / "data/calibration/mbpp-train"
    files.extend(corpus / name for name in ("README.md", "manifest.json", "pairs.jsonl"))
    files.append(root / "data/wiki_eval.json")
    for directory in SOURCE_DIRS:
        source = root / directory
        if not source.is_dir():
            raise FileNotFoundError(f"Missing source directory: {source}")
        for path in sorted(source.rglob("*.py")):
            parts = path.relative_to(source).parts
            if not any(part.startswith(".") or part == "__pycache__" for part in parts):
                files.append(path)
    for group, names in REFERENCE_FILES.items():
        files.extend(root / "references" / "qwen2.5-0.5b" / group / name for name in names)
    for path in files:
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid student handout file: {path}")
    return files


def main():
    files = student_files(ROOT)
    destination = ROOT / "dist" / "neuron-ripper-students.zip"
    destination.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        archive = Path(staging) / destination.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
            for path in files:
                bundle.write(path, "neuron-ripper/" + path.relative_to(ROOT).as_posix())
        archive.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
