import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shorts.creative_story import date_error, clock_story
from shorts.creative_video import direct_shots
from shorts.images import shot_prompt
from shorts.timing import scene_segments, scene_frame_counts, word_times, caption_groups
from shorts.render import phrase_captions, camera
from shorts.mix import loudness, mix_tracks
from shorts.music import create_bed
from shorts.effects import create_effects


class EditTests(unittest.TestCase):
    narration = ("What is that red glow in the forest? The path leads to a bridge. "
                 "The player checks for traps. A red clock suddenly starts ticking. "
                 "Fans wonder if December 27 is a clue. The hands begin moving backwards.")

    def test_timeline(self):
        segments = scene_segments(self.narration)
        words = word_times(self.narration, [], 15)
        self.assertTrue(all(s["text"].endswith((".", "?")) for s in segments))
        groups = caption_groups(words, segments)
        self.assertEqual(" ".join(g["text"] for g in groups), self.narration)
        self.assertTrue(all(2 <= len(g["text"].split()) <= 4 for g in groups))
        self.assertEqual(sum(scene_frame_counts(self.narration, words, 15, 24, 15)), 360)
        self.assertEqual(len({camera(i, 60) for i in range(6)}), 6)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "phrases.ass"
            phrase_captions(path, words, segments)
            self.assertNotIn("NARRATOR", path.read_text())

    def test_fiction_prompt_safeguards(self):
        from shorts.creative_story import fiction_error, FICTION_SCHEMA
        import re
        pattern = FICTION_SCHEMA["properties"]["narration"]["pattern"]
        for invalid in ("The clock reads 3:14 AM.", "Tomorrow: the clock stops.", "Day 4"):
            self.assertIsNone(re.fullmatch(pattern, invalid))
            self.assertTrue(fiction_error(invalid))
        for invalid in ("June first", "Last DECEMBER", "at midnight", "At five o'clock"):
            self.assertTrue(fiction_error(invalid))
        self.assertIsNone(fiction_error("Could the clock hold a clue?"))
        self.assertIsNotNone(re.fullmatch(pattern, "Could the clock hold a clue?"))

    def test_native_portrait_and_sharpening(self):
        from shorts.images import finish_portrait
        from PIL import Image, ImageDraw, ImageFilter, ImageChops
        image = Image.new("RGB", (720, 1280), "#707070")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 10, 1279), fill="red")
        draw.rectangle((709, 0, 719, 1279), fill="blue")
        draw.line((300, 0, 300, 1280), fill="#a8a8a8", width=2)
        result = finish_portrait(image)
        enlarged = image.resize((1080, 1920), Image.Resampling.LANCZOS)
        self.assertEqual(result.size, (1080, 1920))
        self.assertEqual(result.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(result.getpixel((1079, 1919)), (0, 0, 255))
        expected = enlarged.filter(ImageFilter.UnsharpMask(radius=1.5, percent=85, threshold=4))
        self.assertIsNone(ImageChops.difference(expected, result).getbbox())
        self.assertIsNotNone(ImageChops.difference(enlarged, result).getbbox())

    def test_unverified_date(self):
        seed = "Release date speculation: December 27th"
        self.assertIsNotNone(date_error("It launches on December 26.", "", seed))
        self.assertIsNotNone(date_error("It launches on Dec 27.", "", seed))
        self.assertIsNone(date_error("Fans wonder if December 27 is a clue.", "", seed))
        self.assertIsNone(date_error("Could it be Dec 27?", "", seed))

    @patch("shorts.plan.generate")
    def test_shots(self, generate):
        generate.return_value = json.dumps({"subject": "a striped cat", "setting": "autumn woods",
                                             "scenes": [{"prompt": "a glowing map overlay"} for _ in range(6)]})
        story = {"input": {}, "title": "Lost"}
        thumbnail = {"rendering_style": "3D Roblox", "scene_visual": "a clock"}
        plan = direct_shots(story, thumbnail, scene_segments(self.narration))
        shots = [shot_prompt(plan, scene) for scene in plan["scenes"]]
        self.assertTrue(all("scarlet hoodie" in s and "overlay" not in s for s in shots))
        self.assertIn("tripwire", shots[2])
        thumbnail["rendering_style"] = "photography"
        self.assertEqual(direct_shots(story, thumbnail, scene_segments(self.narration))["subject"], "a striped cat")

    def test_clock_fallback_requires_visible_props(self):
        self.assertIsNone(clock_story("A Game", "Release date?", {"original": "a clock"}))
        case = clock_story("A Game", "Release date?", {"original": "a clock", "capture_1": "a bridge"})
        self.assertEqual(len(scene_segments(case["narration"])), 6)
        self.assertEqual(case["narration"].count(".") + case["narration"].count("?"), 6)
        self.assertNotRegex(case["narration"], r"\d")
        self.assertIn("Imagine", case["narration"])

    def test_forest_shots_follow_physical_clues_and_watch_speed(self):
        from shorts.creative_video import forest_shot
        from shorts.watch import speed
        bridge = forest_shot("The clock slows as you walk.", 0)
        self.assertIn("low wooden footbridge", bridge[0])
        self.assertNotIn("suspension", bridge[0])
        self.assertIn("shadow", forest_shot("A shadow stretches across the deck.", 2)[0])
        self.assertIn("leaf", forest_shot("A leaf falls on the boards.", 4)[0])
        self.assertIn("solid ground", forest_shot("You reach the forest trail.", 5)[0])
        self.assertLess(speed("The hands move slower."), speed("The hands move."))
        self.assertEqual(speed("You freeze."), 0)
        self.assertGreater(speed("You step forward.", 0), 0)
        self.assertLess(speed("The hands reverse."), 0)
        self.assertEqual(speed("The forest looks quiet.", 0.20), 0.20)

    def test_mix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bed, speech = root / "music.wav", root / "pulse.wav"
            create_bed(bed, 24, 3)
            create_effects(speech, [12] * 6, 24, 3)
            master = mix_tracks(speech, bed, speech, root, 3)
            self.assertTrue(-19 < loudness(master) < -10)


if __name__ == "__main__":
    unittest.main()
