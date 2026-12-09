"""Build and load the 4-domain non-MBPP calibration dataset (en_text, ru_text, kotlin, python)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIXED_DIR = ROOT / "data/calibration/mixed-domain"
SAMPLES_PATH = MIXED_DIR / "samples.jsonl"
MANIFEST_PATH = MIXED_DIR / "manifest.json"
README_PATH = MIXED_DIR / "README.md"

DOMAINS = ("en_text", "ru_text", "kotlin", "python")
SAMPLES_PER_DOMAIN = 32
TOKENS_PER_SAMPLE = 80
TOTAL_SAMPLES = len(DOMAINS) * SAMPLES_PER_DOMAIN
TOTAL_TOKENS = TOTAL_SAMPLES * TOKENS_PER_SAMPLE
SEED = 20261208

KEXERCISES_REPO = "JetBrains/KExercises"
KEXERCISES_REV = "2e0d8e98d483491e206f0a376d23bd8687452737"
KEXERCISES_FILE = "data/train-00000-of-00001.parquet"
KEXERCISES_SHA256 = "fb63b2f20cd60666f5b991e00cd0e79c8543acd4ac2522ee18017c880d9f1540"

CSN_PY_REPO = "Nan-Do/code-search-net-python"
CSN_PY_REV = "39db91866dd0f251f3b0c7f42c0f85634101df6e"
CSN_PY_FILE = "data/train-00000-of-00004-ee77a7de79eb2ab2.parquet"
CSN_PY_SHA256 = "089a9cde49cd4e5322d2bddef77ac448595cb399e6dea07c8f6feb65044f9376"

COMPACT_TOKENIZER_SHA256 = "3ca1227859cf284134c0899dc538ae769e82517c930ad116d2037e457844136c"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slice_exact_tokens(tokenizer, text: str, target_len: int = TOKENS_PER_SAMPLE) -> str | None:
    """Slice text to a UTF-8 snippet whose compact-tokenizer re-encoding has exact length target_len."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < target_len:
        return None
    for offset in range(min(16, len(ids) - target_len + 1)):
        chunk = ids[offset : offset + target_len]
        decoded = tokenizer.decode(chunk, skip_special_tokens=False)
        if "\ufffd" in decoded:
            continue
        reencoded = tokenizer.encode(decoded, add_special_tokens=False)
        if len(reencoded) == target_len:
            return decoded
    return None


def _normalized_lines(text: str) -> list[str]:
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def audit_contamination(samples: list[dict], benchmark_dir: Path, mbpp_pairs_path: Path) -> dict:
    """Verify zero overlap against evaluation benchmarks and MBPP-train calibration pairs."""
    ref_texts: list[tuple[str, str]] = []
    for suite_file in sorted(benchmark_dir.glob("*.jsonl")):
        for line in suite_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            parts = [str(v) for k, v in row.items() if isinstance(v, str) and k != "task_id"]
            ref_texts.append((suite_file.stem, "\n".join(parts)))
    if mbpp_pairs_path.is_file():
        for line in mbpp_pairs_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            ref_texts.append(("mbpp_train", f"{row.get('prompt', '')}\n{row.get('code', '')}"))

    ref_shingles: set[tuple[str, ...]] = set()
    ref_long_lines: set[str] = set()
    for _, rtext in ref_texts:
        lines = _normalized_lines(rtext)
        for line in lines:
            if len(line) >= 50:
                ref_long_lines.add(line)
        for i in range(max(0, len(lines) - 9)):
            ref_shingles.add(tuple(lines[i : i + 10]))

    exact_matches = 0
    long_line_matches = 0
    shingle_matches = 0
    for sample in samples:
        stext = sample["text"]
        slines = _normalized_lines(stext)
        if any(stext in rtext for _, rtext in ref_texts):
            exact_matches += 1
        if any(line in ref_long_lines for line in slines):
            long_line_matches += 1
        for i in range(max(0, len(slines) - 9)):
            if tuple(slines[i : i + 10]) in ref_shingles:
                shingle_matches += 1
                break

    return {
        "checked_against_suites": sorted(p.stem for p in benchmark_dir.glob("*.jsonl")),
        "checked_against_mbpp_train": mbpp_pairs_path.is_file(),
        "reference_entries": len(ref_texts),
        "exact_substring_matches": exact_matches,
        "long_line_matches_ge50_chars": long_line_matches,
        "ten_line_shingle_matches": shingle_matches,
    }


def build_dataset(
    tokenizer_dir: Path | None = None,
    benchmark_dir: Path | None = None,
) -> dict:
    """Create data/calibration/mixed-domain/{samples.jsonl,manifest.json,README.md}."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    if tokenizer_dir is None:
        tokenizer_dir = ROOT / "runs/wifv-3070/tokenizer"
    if benchmark_dir is None:
        benchmark_dir = ROOT / "runs/wifv-3070/code/data"

    tok_json = tokenizer_dir / "tokenizer.json"
    if _sha256(tok_json) != COMPACT_TOKENIZER_SHA256:
        raise ValueError(f"{tok_json}: unexpected compact tokenizer SHA-256")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)

    wiki_path = ROOT / "data/wiki_cal.json"
    wiki = json.loads(wiki_path.read_text(encoding="utf-8"))

    kt_parquet = Path(
        hf_hub_download(
            KEXERCISES_REPO,
            KEXERCISES_FILE,
            repo_type="dataset",
            revision=KEXERCISES_REV,
        )
    )
    if _sha256(kt_parquet) != KEXERCISES_SHA256:
        raise ValueError("KExercises parquet SHA-256 mismatch")
    kt_table = pq.read_table(kt_parquet, columns=["problem", "solution"])

    py_parquet = Path(
        hf_hub_download(
            CSN_PY_REPO,
            CSN_PY_FILE,
            repo_type="dataset",
            revision=CSN_PY_REV,
        )
    )
    if _sha256(py_parquet) != CSN_PY_SHA256:
        raise ValueError("CodeSearchNet-Python parquet SHA-256 mismatch")
    py_table = pq.read_table(py_parquet, columns=["repo", "path", "func_name", "original_string"])

    rng = random.Random(SEED)
    samples: list[dict] = []

    def pick_from_candidates(domain: str, source_name: str, candidates: list[tuple[str, str]]) -> None:
        indices = list(range(len(candidates)))
        rng.shuffle(indices)
        picked = 0
        for idx in indices:
            source_id, raw_text = candidates[idx]
            snippet = _slice_exact_tokens(tokenizer, raw_text, TOKENS_PER_SAMPLE)
            if snippet is None:
                continue
            samples.append(
                {
                    "id": f"{domain}_{picked:02d}",
                    "domain": domain,
                    "source": source_name,
                    "source_id": source_id,
                    "token_count": TOKENS_PER_SAMPLE,
                    "text": snippet,
                }
            )
            picked += 1
            if picked == SAMPLES_PER_DOMAIN:
                return
        raise RuntimeError(f"{domain}: only collected {picked}/{SAMPLES_PER_DOMAIN} samples")

    en_candidates = [(f"wiki_en:{i}", t.strip()) for i, t in enumerate(wiki["en"]) if len(t.strip()) >= 400]
    ru_candidates = [(f"wiki_ru:{i}", t.strip()) for i, t in enumerate(wiki["ru"]) if len(t.strip()) >= 400]

    kt_candidates = []
    for i in range(kt_table.num_rows):
        prob = kt_table["problem"][i].as_py() or ""
        sol = kt_table["solution"][i].as_py() or ""
        combined = f"{prob.rstrip()}\n{sol.lstrip()}"
        if "fun " in combined and len(combined.strip()) >= 200:
            kt_candidates.append((f"kexercises:{i}", combined))

    py_candidates = []
    for i in range(py_table.num_rows):
        code = py_table["original_string"][i].as_py() or ""
        if "def " in code and len(code.strip()) >= 200:
            repo = py_table["repo"][i].as_py() or ""
            path = py_table["path"][i].as_py() or ""
            py_candidates.append((f"{repo}:{path}#{i}", code))

    pick_from_candidates("en_text", "data/wiki_cal.json[en]", en_candidates)
    pick_from_candidates("ru_text", "data/wiki_cal.json[ru]", ru_candidates)
    pick_from_candidates("kotlin", f"{KEXERCISES_REPO}@{KEXERCISES_REV}", kt_candidates)
    pick_from_candidates("python", f"{CSN_PY_REPO}@{CSN_PY_REV}", py_candidates)

    audit = audit_contamination(samples, benchmark_dir, ROOT / "data/calibration/mbpp-train/pairs.jsonl")
    if (
        audit["exact_substring_matches"] != 0
        or audit["long_line_matches_ge50_chars"] != 0
        or audit["ten_line_shingle_matches"] != 0
    ):
        raise ValueError(f"Contamination detected: {audit}")

    MIXED_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_bytes = (
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in samples) + "\n"
    ).encode("utf-8")
    SAMPLES_PATH.write_bytes(jsonl_bytes)

    manifest = {
        "name": "mixed-domain-128x80",
        "seed": SEED,
        "total_samples": len(samples),
        "tokens_per_sample": TOKENS_PER_SAMPLE,
        "total_tokens": sum(s["token_count"] for s in samples),
        "samples_sha256": hashlib.sha256(jsonl_bytes).hexdigest(),
        "compact_tokenizer_sha256": COMPACT_TOKENIZER_SHA256,
        "domains": {
            domain: {
                "samples": sum(1 for s in samples if s["domain"] == domain),
                "tokens": sum(s["token_count"] for s in samples if s["domain"] == domain),
            }
            for domain in DOMAINS
        },
        "sources": {
            "en_text": {"file": "data/wiki_cal.json", "sha256": _sha256(wiki_path), "key": "en"},
            "ru_text": {"file": "data/wiki_cal.json", "sha256": _sha256(wiki_path), "key": "ru"},
            "kotlin": {
                "repo": KEXERCISES_REPO,
                "revision": KEXERCISES_REV,
                "file": KEXERCISES_FILE,
                "sha256": KEXERCISES_SHA256,
            },
            "python": {
                "repo": CSN_PY_REPO,
                "revision": CSN_PY_REV,
                "file": CSN_PY_FILE,
                "sha256": CSN_PY_SHA256,
            },
        },
        "contamination_audit": audit,
    }
    MANIFEST_PATH.write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    readme = (
        "# Mixed-Domain Non-MBPP Calibration Corpus\n\n"
        "128 sequences of exactly 80 compact-tokenizer tokens each (10,240 tokens total), "
        "matching the token budget of MBPP-train `full` (10,228 tokens) without any MBPP/HumanEval/CRUXEval data.\n\n"
        "- `en_text` (32 x 80 = 2,560 tokens): English Wikipedia (`data/wiki_cal.json`)\n"
        "- `ru_text` (32 x 80 = 2,560 tokens): Russian Wikipedia (`data/wiki_cal.json`)\n"
        f"- `kotlin` (32 x 80 = 2,560 tokens): `{KEXERCISES_REPO}`\n"
        f"- `python` (32 x 80 = 2,560 tokens): `{CSN_PY_REPO}`\n"
    )
    README_PATH.write_bytes(readme.encode("utf-8"))
    return manifest


def load_mixed_calibration() -> tuple[list[dict], dict]:
    """Load and verify the 4-domain calibration samples against manifest.json."""
    manifest = json.loads(MANIFEST_PATH.read_bytes())
    raw = SAMPLES_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["samples_sha256"]:
        raise ValueError("mixed-domain/samples.jsonl SHA-256 differs from manifest.json")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    if len(rows) != TOTAL_SAMPLES or sum(r["token_count"] for r in rows) != TOTAL_TOKENS:
        raise ValueError("mixed-domain calibration sample or token count mismatch")
    return rows, manifest


if __name__ == "__main__":
    info = build_dataset()
    print(json.dumps(info, indent=2, ensure_ascii=False))
