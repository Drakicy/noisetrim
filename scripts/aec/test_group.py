"""Audit the dialogue IDs used by the local and remote participants."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from group import group_sources


class Sources(unittest.TestCase):
    def setUp(self):
        names = ["one-en-a", "one-en-a", "two-zh-b", "three-en-c", "four-zh-d", "five-en-e"]
        self.events = [(Path(name), {"turn": i}) for i, name in enumerate(names)]

    def test_consumes_the_original_scenario_draw_and_excludes_all_same_dialogue_turns(self):
        with patch("group.conversations", return_value=self.events):
            for split, seed in (("dev", 7057), ("group", 9041), ("train", 7313)):
                for index in (0, 1, 2):
                    first, second, rng = group_sources("fixture", index, split)
                    self.assertEqual(first, self.events[index])
                    control = np.random.default_rng([seed, index])
                    choices = [3, 5] if index < 2 else [4]
                    chosen = choices[control.integers(len(choices))]
                    self.assertEqual(second, self.events[chosen])
                    self.assertEqual(rng.random(), control.random())

    def test_only_training_wraps_sources(self):
        n = len(self.events)
        with patch("group.conversations", return_value=self.events):
            first, _, _ = group_sources("fixture", n, "train")
            self.assertEqual(first, self.events[0])
            for split in ("dev", "group"):
                with self.assertRaises(IndexError):
                    group_sources("fixture", n, split)


if __name__ == "__main__":
    unittest.main()
