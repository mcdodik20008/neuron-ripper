import unittest
from unittest.mock import patch

from neuron_ripper.datasets.mbpp import checks, worker


def task(key, code, name="solve", text=None):
    return {
        "task_id": key, "code": code, "text": text or f"Find the fixture output for case {key}.",
        "test_setup_code": "", "test_list": [f"assert {name}(7) == 15"],
        "challenge_test_list": [],
    }


class MbppChecksTest(unittest.TestCase):
    def test_reviewed_equivalent_problems_do_not_enter_reference_validation(self):
        reviewed = {649, 666, 667, 676, 678, 686, 687, 691, 693, 694, 727, 813, 823, 836, 841, 873,
                    879, 916, 924, 940, 958, 970}
        self.assertTrue(reviewed.issubset(checks.REVIEWED_OVERLAPS))
        # Train 768 computes parity of the number of set bits; Mbpp/406 tests oddness of the number itself.
        self.assertNotIn(768, checks.REVIEWED_OVERLAPS)
        rows = [task(key, f"def solve(x): return x + {key}") for key in checks.REVIEWED_OVERLAPS]
        with patch.object(checks, "evaluation_index", return_value=(checks.OverlapIndex(), {}, {})), \
                patch.object(checks, "validate_references", return_value=({}, {})) as validate:
            eligible, info = checks.audit_candidates(rows, code_bench_dir=None, xl_dir=None)
        validate.assert_called_once_with([], checks.DEFAULT_IMAGE)
        self.assertFalse(eligible)
        self.assertEqual(len(info["exclusions"]), len(rows))
        for excluded in info["exclusions"]:
            reason, refs = checks.REVIEWED_OVERLAPS[excluded["task_id"]]
            self.assertEqual(excluded["review_reason"], reason)
            self.assertEqual(excluded["matches"]["reviewed_task"], list(refs))

    def test_isolated_worker_defines_reference_before_building_test_fixtures(self):
        source = task(1, "class Node: pass")
        source.update(test_setup_code="root = Node()", test_list=["assert isinstance(root, Node)"],
                      challenge_test_list=["assert type(root) is Node"])
        with patch("builtins.exec") as execute:
            self.assertEqual(worker.check_reference(source), "passed")
        self.assertEqual([call.args[0].co_filename for call in execute.call_args_list],
                         ["<reference>", "<setup>", "<assertion>", "<assertion>"])

    def test_description_examples_comments_and_renamed_implementation(self):
        baseline = checks.signatures(
            'def total(xs: list):\n    """Write a Python function to return the sum of unique elements in a collection.\n'
            '    >>> total([1])\n    1\n    """\n    items = set(xs)\n    return sum(items)',
            [], [],
        )
        index = checks.OverlapIndex()
        index.add("eval/1", baseline)
        candidate = checks.signatures(
            "# Return the sum of unique elements in a collection.\n"
            "def f(numbers):\n    distinct = set(numbers)\n    return sum(distinct)", [], [],
        )
        hits = index.matches(candidate)
        self.assertEqual(hits, {"description": ["eval/1"], "renamed_reference_ast": ["eval/1"]})
        different = checks.signatures("def f(numbers):\n    distinct = set(numbers)\n    return max(distinct)", [], [])
        self.assertEqual(index.matches(different), {})

    def test_close_wording_and_multiple_reference_assertions(self):
        index = checks.OverlapIndex()
        text = "Find all positions in the given list where the previous element is smaller than the next one"
        index.add("eval/2", checks.signatures("def find(seq): return list(seq)", [text],
                                              ["def check(candidate):\n assert candidate([]) == []\n assert candidate([1]) == [1]"]))
        near = checks.signatures("def f(x): return x[:]", [text.replace("given list", "supplied list")],
                                 ["assert f([]) == []", "assert f([1]) == [1]", "assert f([2]) == []"])
        self.assertEqual(index.matches(near), {"near_description": ["eval/2"], "published_assertions": ["eval/2"]})
        only_one = checks.signatures("def f(x): return x[:]", [], ["assert f([1]) == [1]"])
        self.assertNotIn("published_assertions", index.matches(only_one))

    def test_audit_exclusions_keep_only_passing_distinct_train_rows(self):
        idx = checks.OverlapIndex()
        rows = [task(601, "def solve(x): return x"),
                task(602, "def solve(x): return 15"), task(603, "def solve(x): return x + 8"),
                task(604, "def renamed(value): return value + 8", "renamed")]
        origins = {"mbpp_plus": {"sha256": "fixture"}}
        with patch.object(checks, "evaluation_index", return_value=(idx, {601: "mbpp_plus/Mbpp/601"}, origins)), \
                patch.object(checks, "validate_references", return_value=(
                    {602: "assertion_1: AssertionError", 603: "passed", 604: "passed"}, {"image_id": "test"}
                )) as validate:
            eligible, info = checks.audit_candidates(rows[::-1], code_bench_dir=None, xl_dir=None)
        self.assertEqual([r["task_id"] for r in validate.call_args.args[0]], [602, 603, 604])
        self.assertEqual(eligible, [rows[2]])
        self.assertEqual(info["evaluation_overlap_by_rule_nonexclusive"], {"mbpp_plus_id": 1})
        self.assertEqual([r["reason"] for r in info["exclusions"]],
                         ["evaluation_overlap", "reference_failed", "duplicate_train"])
        self.assertEqual(info["exclusions"][-1]["matches"]["renamed_reference_ast"], ["train/603"])


if __name__ == "__main__":
    unittest.main()
