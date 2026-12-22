import unittest

from shorts.plan import short_source_title, valid_short_title


class ShortTitleTests(unittest.TestCase):
    def test_keeps_source_identity_in_one_short_sentence(self):
        source = "Minecraft Builds Reveal a Hidden Underground City in Survival Mode"
        candidate = "Minecraft Builds Reveal a Hidden Underground City."
        self.assertTrue(valid_short_title(candidate, source))
        self.assertLessEqual(len(candidate), 70)
        self.assertLessEqual(len(candidate.split()), 12)

    def test_rejects_unrelated_or_multi_sentence_titles(self):
        source = "Minecraft Builds Reveal a Hidden Underground City"
        self.assertFalse(valid_short_title("A Completely Different Story Changes Everything.", source))
        self.assertFalse(valid_short_title("Minecraft Builds Reveal Something. Then It Changes.", source))

    def test_rejects_overlong_titles(self):
        source = "Minecraft Builds Reveal a Hidden Underground City"
        candidate = "Minecraft Builds Reveal a Hidden Underground City With Several Extra Details"
        self.assertFalse(valid_short_title(candidate, source))

    def test_source_fallback_is_compact_and_recognizable(self):
        source = "Minecraft Builds Reveal a Hidden Underground City in Survival Mode With Friends"
        fallback = short_source_title(source)
        self.assertLessEqual(len(fallback), 70)
        self.assertLessEqual(len(fallback.split()), 13)
        self.assertTrue(fallback.startswith("Minecraft Builds Reveal"))


if __name__ == "__main__":
    unittest.main()
