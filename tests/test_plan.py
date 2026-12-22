import unittest

from shorts.plan import clean_source_description, short_source_title, valid_short_title


class ShortTitleTests(unittest.TestCase):
    def test_keeps_source_identity_in_one_concise_title(self):
        source = "Minecraft Builds Reveal a Hidden Underground City in Survival Mode"
        candidate = "Minecraft Builds Uncover a Hidden Underground City"
        self.assertTrue(valid_short_title(candidate, source))
        self.assertLessEqual(len(candidate), 55)
        self.assertLessEqual(len(candidate.split()), 9)
        self.assertFalse(candidate.endswith("."))

    def test_rejects_unrelated_or_multi_sentence_titles(self):
        source = "Minecraft Builds Reveal a Hidden Underground City"
        self.assertFalse(valid_short_title("A Completely Different Story Changes Everything", source))
        self.assertFalse(valid_short_title("Minecraft Builds Reveal Something. Then It Changes", source))

    def test_rejects_titles_outside_word_and_character_limits(self):
        source = "Minecraft Builds Reveal a Hidden Underground City"
        self.assertFalse(valid_short_title("Minecraft Builds Reveal a Hidden Underground City Today", source))
        self.assertFalse(valid_short_title("Minecraft Builds Reveal a Hidden Underground City With More Details", source))
        self.assertFalse(valid_short_title("Minecraft Builds Reveal City", source))

    def test_source_fallback_is_compact_and_recognizable(self):
        source = "Minecraft Builds Reveal a Hidden Underground City in Survival Mode With Friends"
        fallback = short_source_title(source)
        self.assertLessEqual(len(fallback), 55)
        self.assertLessEqual(len(fallback.split()), 9)
        self.assertFalse(fallback.endswith("."))
        self.assertTrue(fallback.startswith("Minecraft Builds Reveal"))

    def test_description_context_is_cleaned_and_limited(self):
        description = "  A useful fact <b>about Minecraft</b>. https://example.com/page  " + ("extra " * 100)
        cleaned = clean_source_description(description)
        self.assertNotIn("<b>", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertLessEqual(len(cleaned), 300)


if __name__ == "__main__":
    unittest.main()
