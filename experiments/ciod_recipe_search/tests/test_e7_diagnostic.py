"""CPU checks for replay agreement against each checkpoint's own evidence."""

from copy import deepcopy
from pathlib import Path
import unittest

from experiments.ciod_recipe_search.e7_diagnostic import replay_agreement, retained_cases


def records():
    trace = [{"output_start": 0, "verify_size": 3, "anchor_token": 10,
              "draft_tokens": [20, 99], "target_argmax": [20, 30, 40],
              "accepted_draft_tokens": 1, "committed_progress": 2,
              "committed_tokens": [20, 30]}]
    generated = {"response_ids": [10, 20, 30], "finish_reason": "length",
                 "trace": trace, "native_generation_seconds": 0.25}
    native = {"raw_blocks": [{"candidates": [10, 20, 99],
                              "posterior": [20, 30, 40], "positions": [9, 10, 11],
                              "progress": 2, "target_cuda_graph": True}],
              "prefill_forwards": 1, "target_graph_forward_flags": [False, True]}
    return generated, native, deepcopy(generated), deepcopy(native)


class ReplayAgreementTests(unittest.TestCase):
    def test_own_trajectory_all_scientific_fields_match(self):
        generated, native, retained, retained_native = records()
        retained["native_generation_seconds"] = 999.0
        result = replay_agreement(generated, native, retained, retained_native)
        self.assertEqual(set(result), {"response_ids", "termination", "trace",
                                       "native_blocks", "prefill_forwards",
                                       "target_graph_flags"})
        self.assertTrue(all(result.values()))

    def test_each_required_comparison_detects_its_own_difference(self):
        changes = [
            (0, "response_ids", [10, 20, 31], "response_ids"),
            (0, "finish_reason", "eos", "termination"),
            (0, "trace", [], "trace"),
            (1, "raw_blocks", [], "native_blocks"),
            (1, "prefill_forwards", 2, "prefill_forwards"),
            (1, "target_graph_forward_flags", [False, False], "target_graph_flags"),
        ]
        for index, field, value, comparison in changes:
            with self.subTest(comparison=comparison):
                inputs = records()
                inputs[index][field] = value
                result = replay_agreement(*inputs)
                self.assertEqual([key for key, passed in result.items() if not passed],
                                 [comparison])

    def test_raw_trace_detects_changes_beyond_committed_output(self):
        inputs = records()
        inputs[1]["raw_blocks"][0]["posterior"][2] = 41
        result = replay_agreement(*inputs)
        self.assertTrue(result["response_ids"])
        self.assertTrue(result["trace"])
        self.assertFalse(result["native_blocks"])

    def test_e4_and_e7_can_reproduce_distinct_own_outputs(self):
        e4 = records()
        e7 = records()
        for index in (0, 2):
            e7[index]["response_ids"] = [10, 20, 31]
            e7[index]["trace"][0]["committed_tokens"] = [20, 31]
            e7[index]["trace"][0]["target_argmax"] = [20, 31, 40]
        for index in (1, 3):
            e7[index]["raw_blocks"][0]["posterior"] = [20, 31, 40]
        self.assertNotEqual(e4[0]["response_ids"], e7[0]["response_ids"])
        self.assertTrue(all(replay_agreement(*e4).values()))
        self.assertTrue(all(replay_agreement(*e7).values()))
        self.assertFalse(replay_agreement(e7[0], e7[1], e4[2], e4[3])["response_ids"])

    def test_missing_required_fields_do_not_pass_as_empty_defaults(self):
        fields = {
            0: ("response_ids", "finish_reason", "trace"),
            1: ("raw_blocks", "prefill_forwards", "target_graph_forward_flags"),
            2: ("response_ids", "finish_reason", "trace"),
            3: ("raw_blocks", "prefill_forwards", "target_graph_forward_flags"),
        }
        for index, names in fields.items():
            for field in names:
                with self.subTest(index=index, field=field):
                    inputs = records()
                    del inputs[index][field]
                    with self.assertRaises(KeyError):
                        replay_agreement(*inputs)

    def test_comparison_does_not_mutate_retained_records(self):
        inputs = records()
        before = deepcopy(inputs)
        replay_agreement(*inputs)
        self.assertEqual(inputs, before)

    def test_retained_bindings_use_distinct_exports_and_native_records(self):
        root = Path("/study")
        cases = retained_cases(root)
        self.assertEqual(tuple(cases), ("E4", "E7"))
        self.assertEqual(cases["E4"]["raw"], root / "jobs/canonical/evaluation/raw/0018-01.json")
        self.assertEqual(cases["E7"]["native"],
                         root / "trials/A0/20261204T065709342264Z/event-008/native/000018.json")
        self.assertNotEqual(cases["E4"]["checkpoint"], cases["E7"]["checkpoint"])


if __name__ == "__main__":
    unittest.main()
