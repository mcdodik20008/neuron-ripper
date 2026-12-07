"""Identify measurable task overlap and validate surviving MBPP train references in isolated Python."""

import ast
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata
import uuid

from neuron_ripper.experiments.code_benchmarks import cruxeval, evalplus, humaneval_xl


DEFAULT_IMAGE = "python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34"
# Reviewed against the pinned statements and reference code. Record differences for close variants.
REVIEWED_OVERLAPS = {
    649: ("Sum the list elements in an interval given by its two indices.", ("mbpp_plus/Mbpp/170",)),
    666: ("Count occurrences of one character in a string.", ("cruxeval_o/sample_45", "cruxeval_o/sample_285")),
    667: ("Count occurrences of characters supplied by the second argument; repeated characters there can change the result.",
          ("cruxeval_o/sample_563",)),
    676: ("Keep the alphanumeric characters from a string in their original order; regular-expression and character predicates differ.",
          ("cruxeval_o/sample_680", "cruxeval_o/sample_794")),
    678: ("Remove all ASCII spaces using the same string replacement.", ("mbpp_plus/Mbpp/451", "mbpp_plus/Mbpp/800")),
    686: ("Build the element frequency dictionary; train returns its string representation.",
          ("mbpp_plus/Mbpp/88", "cruxeval_o/sample_308")),
    687: ("Greatest common divisor of two integers, with a recursion constraint in train.",
          ("humaneval_plus/HumanEval/13", "humaneval_xl_en/python/4", "humaneval_xl_ru/python/4")),
    691: ("Group the first members of pairs by their second members into lists; CRUX takes the pairs from a dictionary.",
          ("cruxeval_o/sample_120",)),
    693: ("Collapse consecutive spaces into one; CRUX also strips leading and trailing whitespace and normalizes other whitespace.",
          ("cruxeval_o/sample_186", "cruxeval_o/sample_206")),
    694: ("Sort the unique elements collected from all lists in the dictionary values.", ("cruxeval_o/sample_551",)),
    727: ("Keep the alphanumeric characters from a string in their original order; regular-expression and character predicates differ.",
          ("cruxeval_o/sample_680", "cruxeval_o/sample_794")),
    813: ("Return the length of a string.", ("humaneval_plus/HumanEval/23",)),
    823: ("Check whether text starts with a supplied string; train reports three text outcomes while CRUX returns a Boolean.",
          ("cruxeval_o/sample_461", "cruxeval_o/sample_604")),
    836: ("Both track the maximum contiguous subarray sum using Kadane's algorithm on shared test input; train reports a length.",
          ("mbpp_plus/Mbpp/559",)),
    841: ("Count inversions in an array.", ("mbpp_plus/Mbpp/296",)),
    873: ("Compute the n-th Fibonacci number on shared inputs n >= 1.", ("humaneval_plus/HumanEval/55",)),
    879: ("Both match a string with the same end-anchored a-to-b regular expression; the return formats differ.",
          ("mbpp_plus/Mbpp/794",)),
    916: ("Find three elements with a specified sum; HumanEval uses a zero target and returns a Boolean instead of a witness.",
          ("humaneval_plus/HumanEval/40",)),
    924: ("Maximum of two numbers.", ("mbpp_plus/Mbpp/309",)),
    940: ("Heap sort in both MBPP references; CRUX also sorts the list in place and returns it.",
          ("mbpp_plus/Mbpp/635", "cruxeval_o/sample_504")),
    958: ("Convert an integer to Roman numerals; accepted range and letter case differ.", ("humaneval_plus/HumanEval/156",)),
    970: ("Minimum of two numbers.", ("mbpp_plus/Mbpp/404",)),
}
RULES = {
    "mbpp_plus_id": "Exact original MBPP task ID in the pinned MBPP+ evaluation.",
    "description": "Exact normalized description, docstring or leading comment; examples and boilerplate removed.",
    "near_description": "At least 8 words on each side, token-set Jaccard >= 0.8 and word-sequence similarity >= 0.90.",
    "reference_ast": "Same top-level function AST after removing docstrings, annotations and source locations.",
    "renamed_reference_ast": "Same function after additionally renaming its declared variables/parameters and function name.",
    "published_assertions": "At least two identical normalized input/output assertions, covering at least two thirds of the candidate's distinct assertions.",
    "reviewed_task": "Manually confirmed overlap of the concrete problem, with the matched evaluation IDs and reason recorded per row.",
    "duplicate_train": "Same content tests applied to earlier accepted train candidates in ascending task ID order.",
}


def normalized_description(text):
    lines = []
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if re.match(r"^(assert\b|>>>|examples?\s*:|for example\b)", line, re.I):
            break
        lines.append(line)
    text = unicodedata.normalize("NFKC", " ".join(lines)).casefold()
    text = re.sub(r"^\s*(?:write|create|implement) (?:a |an )?(?:python )?function (?:that |to |which )?", "", text)
    return tuple(re.findall(r"\w+|!=|==|<=|>=|[<>]", text))


def digest_ast(node):
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def signatures(code, descriptions, tests):
    try:
        module = ast.parse(code)
    except (SyntaxError, ValueError):
        module = ast.Module(body=[], type_ignores=[])
    descriptions = list(descriptions)
    descriptions += [line for line in code.splitlines() if line.lstrip().startswith("#")]
    functions = [n for n in module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in [module, *functions]:
        if ast.get_docstring(node):
            descriptions.append(ast.get_docstring(node))
    wording = {value for text in descriptions if text for value in [normalized_description(text)] if len(value) >= 3}
    fingerprints = set()
    names = {node.name for node in functions}
    for fn in functions:
        for node in ast.walk(fn):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                node.returns = None
                if ast.get_docstring(node) is not None:
                    node.body = node.body[1:]
            elif isinstance(node, ast.arg):
                node.annotation = None
        fingerprints.add(("reference_ast", digest_ast(fn)))
        # Preserve called builtins, imported APIs, literal values and operation order.
        locals_ = {n.arg for n in ast.walk(fn) if isinstance(n, ast.arg)}
        locals_.update(n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        replacements = {fn.name: "function"}
        fn.name = "function"
        for n in ast.walk(fn):
            if isinstance(n, ast.arg):
                n.arg = replacements.setdefault(n.arg, f"var{len(replacements)}")
            elif isinstance(n, ast.Name) and (n.id in locals_ or n.id in replacements):
                n.id = replacements.setdefault(n.id, f"var{len(replacements)}")
        fingerprints.add(("renamed_reference_ast", digest_ast(fn)))
    assertions = set()
    for test in tests:
        try:
            test_tree = ast.parse(test)
        except (SyntaxError, ValueError):
            continue
        for check in (n.test for n in ast.walk(test_tree) if isinstance(n, ast.Assert)):
            has_target = False
            for n in ast.walk(check):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in (names | {"candidate"}):
                    n.func.id = "candidate"
                    has_target = True
            if has_target:
                assertions.add(digest_ast(check))
    return wording, fingerprints, assertions


class OverlapIndex:
    def __init__(self):
        self.ids = set()
        self.wording = defaultdict(set)
        self.word_sets = {}
        self.functions = defaultdict(set)
        self.assertions = defaultdict(set)

    def add(self, reference, signature):
        self.ids.add(reference)
        wording, functions, assertions = signature
        for words in wording:
            self.wording[words].add(reference)
            self.word_sets[words] = set(words)
        for fingerprint in functions:
            self.functions[fingerprint].add(reference)
        for assertion in assertions:
            self.assertions[assertion].add(reference)

    def matches(self, signature):
        wording, functions, assertions = signature
        hits = defaultdict(set)
        for words in wording:
            hits["description"].update(self.wording.get(words, ()))
            if len(words) < 8:
                continue
            vocabulary = set(words)
            for other, other_vocab in self.word_sets.items():
                if other == words or len(other) < 8:
                    continue
                if len(vocabulary & other_vocab) < 0.8 * len(vocabulary | other_vocab):
                    continue
                if SequenceMatcher(None, words, other, autojunk=False).ratio() >= 0.90:
                    hits["near_description"].update(self.wording[other])
        for fingerprint in functions:
            hits[fingerprint[0]].update(self.functions.get(fingerprint, ()))
        shared = Counter(ref for item in assertions for ref in self.assertions.get(item, ()))
        hits["published_assertions"].update(ref for ref, count in shared.items()
                                           if count >= 2 and 3 * count >= 2 * len(assertions))
        return {key: sorted(values) for key, values in hits.items() if values}


def evaluation_index(code_bench_dir, xl_dir):
    manifests = humaneval_xl.verify_prepared(xl_dir)
    files = []
    for name, release in evalplus.RELEASES.items():
        files.append((name, code_bench_dir / "data" / release.filename, release.sha256))
    local, expected = cruxeval.SOURCES["data/cruxeval.jsonl"]
    files.append(("cruxeval_o", code_bench_dir / local, expected))
    for lang in ("en", "ru"):
        name = f"humaneval_xl_{lang}"
        files.append((name, xl_dir / "data" / f"{name}_tasks.jsonl", manifests["languages"][lang]["tasks_sha256"]))
    index = OverlapIndex()
    mbpp_ids = {}
    sources = {}
    for name, path, expected in files:
        raw = path.read_bytes()
        cruxeval.verify(raw, expected, str(path))
        lines = (gzip.decompress(raw) if path.suffix == ".gz" else raw).splitlines()
        sources[name] = {"filename": path.name, "sha256": expected, "rows": len(lines)}
        for encoded in lines:
            doc = json.loads(encoded)
            identifier = doc["id"] if name == "cruxeval_o" else doc["task_id"]
            ref = f"{name}/{identifier}"
            if name == "mbpp_plus":
                mbpp_ids[int(identifier.split("/")[-1])] = ref
            code = doc["code"] if name == "cruxeval_o" else doc["prompt"] + doc["canonical_solution"]
            index.add(ref, signatures(code, [doc.get("description", "")],
                                      [doc.get("test", ""), doc.get("assertion", "")]))
    reviewed_ids = {ref for _, references in REVIEWED_OVERLAPS.values() for ref in references}
    if reviewed_ids - index.ids:
        raise ValueError(f"Unknown evaluation IDs in reviewed overlaps: {sorted(reviewed_ids - index.ids)}")
    return index, mbpp_ids, sources


def validate_references(rows, image):
    info = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True).strip()
    worker = Path(__file__).with_name("worker.py").resolve()
    name = f"neuron-ripper-mbpp-cal-{uuid.uuid4().hex}"
    command = [
        "docker", "run", "--rm", "-i", "--name", name, "--pull=never", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534", "--pids-limit=64",
        "--memory=1g", "--memory-swap=1g", "--cpus=1.5", "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--workdir=/tmp", "--mount", f"type=bind,source={worker},target=/worker.py,readonly",
        "--entrypoint=python3", info, "-IB", "/worker.py",
    ]
    payload = "".join(json.dumps({key: r[key] for key in ("task_id", "code", "test_setup_code", "test_list", "challenge_test_list")})
                      + "\n" for r in rows)
    try:
        result = subprocess.run(command, input=payload, capture_output=True, encoding="utf-8", timeout=60 + 10 * len(rows))
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        subprocess.run(["docker", "rm", "--force", name], capture_output=True, timeout=15)
        raise
    if result.returncode:
        raise RuntimeError(f"Reference worker failed ({result.returncode}): {result.stderr[-2000:]}")
    records = [json.loads(line) for line in result.stdout.splitlines()]
    if ([r["task_id"] for r in records] != [row["task_id"] for row in rows] or
            any(not isinstance(r["status"], str) for r in records)):
        raise RuntimeError("Reference worker returned missing, duplicated or invalid results")
    return {r["task_id"]: r["status"] for r in records}, {"image": image, "image_id": info, "timeout_seconds": 8,
            "worker_lf_sha256": hashlib.sha256(worker.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "method": "Each reference executed in a fresh Python process, followed by fixture setup, test_list and challenge_test_list in published order."}


def audit_candidates(rows, *, code_bench_dir: Path, xl_dir: Path, image: str = DEFAULT_IMAGE):
    ordered = sorted(rows, key=lambda row: int(row["task_id"]))
    if len(ordered) != len({int(row["task_id"]) for row in ordered}):
        raise ValueError("Duplicate input MBPP task IDs")
    evaluation, mbpp_ids, sources = evaluation_index(code_bench_dir, xl_dir)
    candidates = []
    exclusions = []
    for row in ordered:
        key = int(row["task_id"])
        sig = signatures(row["code"], [row["text"]], [*row["test_list"], *row["challenge_test_list"]])
        matches = evaluation.matches(sig)
        if key in mbpp_ids:
            matches["mbpp_plus_id"] = [mbpp_ids[key]]
        details = {}
        if key in REVIEWED_OVERLAPS:
            explanation, references = REVIEWED_OVERLAPS[key]
            matches["reviewed_task"] = list(references)
            details["review_reason"] = explanation
        if matches:
            exclusions.append({"task_id": key, "reason": "evaluation_overlap", "matches": matches, **details})
        else:
            candidates.append((row, sig))
    statuses, environment = validate_references([row for row, _ in candidates], image)
    eligible = []
    training = OverlapIndex()
    for row, sig in candidates:
        key = row["task_id"]
        if statuses[key] != "passed":
            exclusions.append({"task_id": key, "reason": "reference_failed", "detail": statuses[key]})
            continue
        matches = training.matches(sig)
        if matches:
            exclusions.append({"task_id": key, "reason": "duplicate_train", "matches": matches})
        else:
            eligible.append(row)
            training.add(f"train/{key}", sig)
    reasons = Counter(r["reason"] for r in exclusions)
    rules = Counter(rule for r in exclusions if r["reason"] == "evaluation_overlap" for rule in r["matches"])
    return eligible, {
        "eval_sources": sources, "rules": RULES, "reference_environment": environment,
        "counts": {"input": len(ordered), "eligible": len(eligible), "reference_checked": len(statuses),
                   "reference_passed": sum(status == "passed" for status in statuses.values()), **reasons},
        "evaluation_overlap_by_rule_nonexclusive": dict(rules),
        "exclusions": sorted(exclusions, key=lambda row: int(row["task_id"])),
    }
