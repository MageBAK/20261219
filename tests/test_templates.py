import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from shorts.styles import TEMPLATES, style, SPEAKER_Y, CAPTION_Y
from shorts.timing import word_times, merge_functions
from shorts.render import make_stream, captions


class EnglishLayoutTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(set(TEMPLATES), set(map(str, [1,2,10,15,17,19,20,22,23,24,25,26,27,28,29])))
        self.assertEqual(style(17)["font"], "Barlow Condensed ExtraBold")
        self.assertEqual(style(29)["mode"], "speaker_word_rapid")
        self.assertEqual(style(28)["color"], "#22D3EE")

    def test_positions(self):
        self.assertAlmostEqual(SPEAKER_Y / 1920, .595, places=3)
        self.assertAlmostEqual(CAPTION_Y / 1920, .648, places=3)

    def test_events_and_merge(self):
        words = word_times("The call in seconds", [(1, 0), (5, .2), (10, .4), (13, .6)], 1)
        merged = merge_functions(words)
        self.assertEqual([w["text"] for w in merged], ["The call", "in seconds"])
        self.assertAlmostEqual(merged[0]["end"], .4)
        self.assertEqual(merged[-1]["end"], 1)

    def test_stream_modes(self):
        words = word_times("One whistle changed the game.", [], 2)
        rapid = make_stream(words, 2, 17, {"highlight_words": ["whistle", "game"]})
        self.assertEqual([w["text"] for w in rapid], ["ONE", "WHISTLE", "CHANGED", "THE GAME."])
        self.assertTrue(rapid[1]["highlight"])
        self.assertFalse(rapid[0]["highlight"])
        self.assertAlmostEqual(rapid[-1]["end"], 30)
        phrase = make_stream(words, 2, 1, {"highlight_words": ["whistle"]})
        self.assertTrue(any(w["highlight"] for w in phrase))
        self.assertEqual(phrase[0]["text"], "ONE")

    def test_caption_effects(self):
        from PIL import ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
        with TemporaryDirectory() as d, patch("shorts.render.category_font", side_effect=lambda category, size: font.font_variant(size=size)):
            path = Path(d) / "captions.ass"
            captions("The referee changed the game.", path, 17, {"highlight_words": ["referee"]})
            text = path.read_text()
            self.assertIn(r"\fscx112\fscy112", text)
            self.assertIn(r"\c&H303BFF&", text)
            captions("A quiet scene unfolds.", path, 1)
            self.assertIn(r"\fscx112", path.read_text())


    def test_contrast_settings(self):
        from shorts.styles import CAPTION_STYLE, speaker_color
        self.assertEqual(speaker_color("COMMENTATOR", style(17)), "#FFFFFFCC")
        self.assertEqual(CAPTION_STYLE["speaker"]["badge_bg"], "#00000088")
        self.assertEqual(CAPTION_STYLE["bottom_scrim"]["opacity_end"], .55)
        self.assertEqual(CAPTION_STYLE["word_stream"]["font_scale"], 1.18)

    def test_scrim_and_badge(self):
        from PIL import Image, ImageFont
        from shorts.render import backplate
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        with TemporaryDirectory() as d, patch("shorts.render.category_font",
                side_effect=lambda category, size: font.font_variant(size=size)):
            path = Path(d) / "plate.png"
            backplate(path, {"speaker_label": "COMMENTATOR"}, 17)
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((0, 1000))[3], 0)
                self.assertGreater(image.getpixel((0, 1900))[3], 130)
                self.assertEqual(image.getpixel((0, 1900))[:3], (0, 0, 0))


    def test_hook_variants(self):
        from PIL import Image, ImageFont
        from shorts.render import hook_banner
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 42)
        with TemporaryDirectory() as d, patch("shorts.render.category_font",
                side_effect=lambda category, size: font.font_variant(size=size)):
            for category, color in ((17, (255, 214, 10)), (25, (255, 59, 48))):
                path = Path(d) / f"{category}.png"
                hook_banner("One Call Changed Everything", path, category)
                with Image.open(path) as image:
                    self.assertIn((*color, 255), {pixel for _, pixel in image.getcolors(image.width * image.height)})
            path = Path(d) / "none.png"
            hook_banner("A Quiet Story", path, 1)
            with Image.open(path) as image:
                self.assertIsNone(image.getbbox())


if __name__ == "__main__":
    unittest.main()
