import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neuron_ripper.experiments.code_benchmarks import humaneval_xl as xl


def examples(language):
    description = {"English": "Return the input.", "Russian": "Вернуть аргумент."}[language]
    return [
        {
            "task_id": f"python/{i}",
            "prompt": f'def solve(x):\n    """{description}"""\n',
            "entry_point": "solve",
            "test": f"def check(candidate):\n    assert candidate({i}) == {i}",
            "language": "python",
            "canonical_solution": "    return x\n",
            "description": description,
            "natural_language": language,
        }
        for i in range(2)
    ]


class HumanEvalXLDataTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(xl, "TASK_COUNT", 2))
        self.rows = {key: examples(lang) for key, lang in xl.LANGUAGES.items()}

    def test_pairs_by_official_id_allow_repeated_function_names(self):
        self.assertEqual(xl.validate_pairs(self.rows), ["python/0", "python/1"])
        for field, value in (
            ("task_id", "python/1"),
            ("test", "another suite"),
            ("entry_point", "other"),
            ("canonical_solution", "    return 32\n"),
            ("natural_language", "English"),
            ("prompt", 'def solve(x, y):\n    """Другое число аргументов."""\n'),
        ):
            with self.subTest(field=field):
                rows = copy.deepcopy(self.rows)
                rows["ru"][0][field] = value
                with self.assertRaises(ValueError):
                    xl.validate_pairs(rows)

    def test_pins_caches_and_separates_model_inputs_from_gold(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        blobs = {
            f"data/python/{language}.jsonl": "".join(json.dumps(row) + "\n" for row in self.rows[code]).encode("utf-8")
            for code, language in xl.LANGUAGES.items()
        }
        blobs.update({"LICENSE": b"synthetic license", "mxeval/mxeval/execution.py": b"# synthetic executor\n"})
        pins = {k: (xl.SOURCES[k][0], hashlib.sha256(data).hexdigest()) for k, data in blobs.items()}
        self.enterContext(patch.object(xl, "SOURCES", pins))
        with patch.object(xl, "urlopen", side_effect=lambda url, timeout: io.BytesIO(blobs[url.removeprefix(xl.RAW_URL + "/")])) as download:
            manifest = xl.prepare(root)
        self.assertEqual(download.call_count, len(blobs))
        with patch.object(xl, "urlopen", side_effect=AssertionError("network access in offline mode")):
            self.assertEqual(xl.prepare(root, offline=True), manifest)
            self.assertEqual(xl.verify_prepared(root), manifest)
            for code, language in xl.LANGUAGES.items():
                info = manifest["languages"][code]
                model_rows = [json.loads(row) for row in (root / info["prompts_file"]).read_bytes().splitlines()]
                self.assertEqual(model_rows, [{k: row[k] for k in ("task_id", "prompt")} for row in self.rows[code]])
                self.assertEqual((root / info["tasks_file"]).read_bytes(), blobs[f"data/python/{language}.jsonl"])
            prompt = root / manifest["languages"]["ru"]["prompts_file"]
            original = prompt.read_bytes()
            prompt.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "prepared data"):
                xl.verify_prepared(root)
            prompt.write_bytes(original)
            (root / xl.MANIFEST_PATH).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                xl.verify_prepared(root)
            (root / pins["data/python/Russian.jsonl"][0]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                xl.prepare(root, offline=True)

    def test_unverified_source_is_never_cached(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.object(xl, "urlopen", return_value=io.BytesIO(b"unexpected content")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                xl.prepare(root)
        self.assertEqual(list(root.rglob("*")), [])
