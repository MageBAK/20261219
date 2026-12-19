import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from shorts.styles import TEMPLATES, style, HOOK_Y, CAPTION_Y, HOOK_BOUNDS, CAPTION_BOUNDS
from shorts.images import thumbnail_prompt
from shorts.render import captions


class TemplateTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(set(TEMPLATES), set(map(str, [1,2,10,15,17,19,20,22,23,24,25,26,27,28,29])))
        for spec in TEMPLATES.values():
            self.assertIn("{scene_subject}", spec["thumbnail"])
            self.assertIn("{scene_subject}", spec["background"])
            self.assertIn("{thumbnail_text}", spec["thumbnail"])

    def test_safe_positions(self):
        self.assertTrue(0.14 <= HOOK_Y / 1920 <= 0.18)
        self.assertTrue(0.63 <= CAPTION_Y / 1920 <= 0.67)

    def test_blank_prop(self):
        prompt = thumbnail_prompt("a referee", style(17), "wet turf")
        self.assertNotIn("{thumbnail_text}", prompt)
        self.assertIn("blank", prompt)

    def test_caption_highlight(self):
        from PIL import ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
        with TemporaryDirectory() as d, patch("shorts.render.category_font", return_value=font):
            path = Path(d) / "captions.ass"
            captions("The referee hesitates", path, 17, {"highlight_words": ["referee"]})
            self.assertIn(r"{\c&H004040FF&}referee", path.read_text())


    def test_layout_bounds(self):
        self.assertLess(0.12 * 1920, HOOK_BOUNDS[1])
        self.assertLess(HOOK_BOUNDS[3], CAPTION_BOUNDS[1])
        self.assertLess(CAPTION_BOUNDS[3], 0.68 * 1920)
        self.assertEqual({s["preset"] for s in TEMPLATES.values()},
                         {"cinematic_minimal", "word_highlight", "film_caption", "editorial_box"})

    def test_preset_styles(self):
        from PIL import ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
        with TemporaryDirectory() as d, patch("shorts.render.category_font", return_value=font):
            contents = []
            for category in (1, 17, 20, 25):
                path = Path(d) / f"{category}.ass"
                captions("The referee made a decision", path, category, {"highlight_words": ["referee"]})
                contents.append(path.read_text())
            self.assertEqual(len(set(contents)), 4)
            self.assertIn(r"\q2", contents[0])
            self.assertIn("Style: Default", contents[-1])

    def test_font_alias(self):
        from shorts.fonts import family_alias
        self.assertNotEqual(family_alias("Pretendard Medium"), family_alias("Pretendard Regular"))


if __name__ == "__main__":
    unittest.main()
