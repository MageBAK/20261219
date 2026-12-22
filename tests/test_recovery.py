"""Regressions for a failed VLM, mixed announcements and scarce usable captures."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from shorts import creative_story, four_shots, overlays, source_reframe, thumbnail_review
from shorts.plan import source_banner


class StoryRecoveryTests(unittest.TestCase):
    def test_mixed_announcements_and_repeated_frame_requests(self):
        title = "RESET YOUR PASSWORD NOW!!"
        fact = "Fortnite Attack on Titan cosmetics officially returning to the item shop again."
        hook = "Yes, the Fortnite Attack on Titan cosmetics are officially returning to the item shop."
        question = "Anyone here been waiting for AOT to return? 👀"
        brief = {"key_hook": hook, "facts": [title, fact, "New messages sent to players."],
                 "viewer_pulse": ["Should I reset my password?", question]}
        anchor = four_shots.focus_brief(brief, title)
        self.assertEqual(brief["facts"], [fact])
        self.assertIn(question, brief["viewer_pulse"])
        self.assertNotIn(question, brief["facts"])
        banner = source_banner("FORTNITE ATTACK", "PASSWORD NOW", hook, source_title=anchor)
        self.assertEqual(banner, ("ATTACK ON TITAN", "COSMETICS RETURN"))
        lines = [hook, "You will find them in the item shop.",
                 "The returning set includes the previously announced cosmetics.",
                 "The announcement describes their return to the shop.",
                 "One viewer asks who has been waiting for this return.",
                 "That puts the crossover back in the item shop."]
        raw = {k: {"sentence": text, "visual_ref": "capture_3"}
               for k, text in zip(four_shots.ROLES, lines)}
        frames = {ref: {"subject": "person", "backdrop": "blue"} for ref in ("capture_1", "capture_3")}
        result = four_shots.direction(raw, brief, frames)
        self.assertNotRegex(result["narration"].lower(), "security|password|message")
        shots = result["shots"]
        self.assertEqual([s["sentence"] for s in shots], lines)
        self.assertIn("cosmetics are officially returning", shots[0]["sentence"])
        self.assertIn("item shop", shots[1]["sentence"])
        self.assertTrue(shots[4]["sentence"].startswith("One viewer asks"))
        self.assertEqual([s["visual_ref"] for s in shots], ["capture_3", "capture_1"] * 3)

    def test_no_invented_date_or_reversed_polarity(self):
        fact = "The new expansion isn't confirmed for March."
        self.assertFalse(four_shots._supported("The new expansion is confirmed for March.", [fact]))
        self.assertFalse(four_shots._supported("The new expansion isn't confirmed for March 15.", [fact]))

    def test_date_from_another_announcement_cannot_enter_hook(self):
        fact = "The Christmas Incident event drops on Christmas Day."
        brief = {"key_hook": "The Christmas Incident drops Christmas Day or early January.",
                 "facts": [fact, "Another patch arrives in January."], "viewer_pulse": []}
        four_shots.focus_brief(brief, "Christmas Incident Trailer")
        self.assertEqual(brief["key_hook"], fact)
        self.assertFalse(four_shots.supported_dates("Christmas Incident Returns In January", brief["facts"][:1]))
        self.assertEqual(source_banner("CHRISTMAS INCIDENT", "DROPS CHRISTMAS DAY",
                                       "The Christmas Incident Drops on Christmas Day."),
                         ("CHRISTMAS INCIDENT", "DROPS CHRISTMAS DAY"))

    def test_masked_backdrop_ignores_foreground_and_letterbox(self):
        image = Image.new("RGB", (120, 100), "black")
        image.paste("blue", (0, 20, 120, 80))
        image.paste("red", (20, 20, 100, 80))
        mask = Image.new("L", image.size)
        mask.paste(255, (20, 20, 100, 80))
        self.assertEqual(four_shots.palette(image, exclude=mask)[0], "blue")


class FrameRecoveryTests(unittest.TestCase):
    def test_two_silhouettes_produce_different_guides_for_generic_person(self):
        raw = Image.new("RGB", (480, 270), "navy")
        mask = Image.new("L", raw.size)
        first, second = [290, 15, 350, 260], [120, 20, 185, 255]
        for box, color in [(first, "green"), (second, "red")]:
            raw.paste(color, box)
            mask.paste(255, box)
        objects = [{"label": "person", "bbox": first, "confidence": .7}]
        source = [("capture_1.png", raw, {"foreground_mask": mask, "visual_objects": objects})]
        scenes = [{"visual_ref": "capture_1", "source_subject": "person"}] * 2
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                source_reframe, "source_images", return_value=source), patch.object(source_reframe, "audit"):
            rows = source_reframe.create_scene_frames(tmp, tmp, 2, scenes, size=(90, 160))
            self.assertEqual(rows[1]["layout"]["alternate_silhouette"], second)
            self.assertNotEqual(Path(rows[0]["path"]).read_bytes(), Path(rows[1]["path"]).read_bytes())
            self.assertFalse(rows[1]["layout"]["repeat_crop"])

    def test_tall_portrait_keeps_thumbnail_title_at_top(self):
        obj = {"label": "person", "confidence": .7, "bbox": [290, 60, 350, 310]}
        profile = {"protect_head": creative_story.tall_portrait({"size": (480, 360),
                                                                 "visual_objects": [obj]})}
        y = overlays.banner_y(profile)
        self.assertTrue(profile["protect_head"])
        self.assertEqual(y, 190)
        self.assertLess(y + overlays.BANNER_SIZE[1], 900)
        self.assertEqual(overlays.banner_y({}), y)
        obj["label"] = "car"
        self.assertFalse(creative_story.tall_portrait({"size": (480, 360), "visual_objects": [obj]}))

    def test_tall_subject_stays_inside_both_crops(self):
        raw = Image.new("RGB", (480, 272))
        obj = {"bbox": [153, 25, 261, 251]}
        first, _ = source_reframe._crop_around_object(raw, obj, [])
        second, _ = source_reframe._crop_around_object(raw, obj, [], zoom=1.18, previous=[first])
        self.assertNotEqual(first, second)
        for left, top, right, bottom in (first, second):
            self.assertTrue(left <= 153 and top <= 25 and right >= 261 and bottom >= 251)

    def test_partial_extraction_keeps_successful_frames(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(thumbnail_review, "OUT", Path(tmp)), \
             patch.object(thumbnail_review, "audit") as audit, patch.object(thumbnail_review, "log"):
            def extract(args, **kwargs):
                if "--dump-single-json" in args:
                    return SimpleNamespace(stdout='{"duration": 100}')
                if "--max-filesize" in args:
                    (Path(tmp) / "source_video.mp4").touch()
                elif args[-1].endswith("capture_1.png"):
                    Image.new("RGB", (1280, 720)).save(args[-1])
                else:
                    raise subprocess.CalledProcessError(1, args, stderr=b"http error 403: private URL")
            with patch.object(thumbnail_review.subprocess, "run", side_effect=extract):
                captures = thumbnail_review.download_video_captures("abcdefghijk")
            self.assertEqual([c["timestamp"] for c in captures], [8.0])
            self.assertEqual(captures[0]["image"].size, (1280, 720))
            audit.assert_called_once_with("native_capture_fallback", stage="extract", reason="HTTP 403", retained=1)
            self.assertFalse((Path(tmp) / "source_video.mp4").exists())
