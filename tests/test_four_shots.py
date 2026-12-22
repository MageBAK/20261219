import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from shorts import creative_story, creative_video, interest_only, scene_thumbnail
from shorts.four_shots import (ROLES, content_view, direction, image_prompt, observation,
                                profiles, story_schema)
from shorts.images import shot_prompt
from shorts.timing import directed_segments, scene_frame_counts


class FourShotsTests(unittest.TestCase):
    def setUp(self):
        self.view = Image.new("RGB", (160, 90), "darkred")
        self.entry = observation(self.view, {
            "style": '{"art_medium":"3d_render","materials":"rough stone"}',
            "physical": '{"subject_count":"UNCLEAR","subject_geometry":"yellow figure",'
                        '"environment":"dark enclosed space","visual_effects":"glowing particles"}',
            "text": '{"text_status":"UNREADABLE","exact_text":"May 2026"}'})
        self.brief = {"core_question": "Where does the story take place?",
                      "conclusion": "The journey begins inside a network of caverns.",
                      "facts": ["Underground caverns", "A network of tunnels"],
                      "audience_claims": ["summer 2026"]}
        self.raw = {r: {"sentence": "The scene reveals a network of tunnels.",
                        "visual_ref": "capture_1", "framing": "wide shot", "focus": "subject"}
                    for r in reversed(ROLES)}
        self.raw.update(top_hook_line1="UNDERGROUND JOURNEY", top_hook_line2="CAVERNS REVEALED")

    def test_observation_and_letterbox(self):
        boxed = Image.new("RGB", (160, 120))
        boxed.paste(self.view, (0, 15))
        self.assertEqual(content_view(boxed).size, (160, 90))
        self.assertEqual(content_view(self.view).size, self.view.size)
        self.assertEqual(self.entry["style"]["dominant_colors"], ["red"])
        self.assertIsNone(self.entry["text"]["exact_text"])
        self.assertEqual(observation(self.view, {})["text"]["text_status"], "UNKNOWN")

    def test_partial_observation(self):
        frame = observation(self.view, {"physical": '{"subject_count": 1, "subject_geometry": "round form", "env',
                                        "text": '{"text_status":"READABLE","exact_text":"sample"}'})
        frames, cues = profiles({"capture_1": frame})
        self.assertIn("round form", frames["capture_1"]["subject"])
        self.assertEqual(cues[0]["visible_text"], "sample")
        self.assertNotIn("sample", image_prompt({"visual": frames["capture_1"]}))

    def test_no_narration_or_ocr_in_prompt(self):
        poster = observation(self.view, {"style": '{"art_medium":"2d_illustration"}'})
        frames, cues = profiles({"original": poster, "capture_1": self.entry})
        self.assertEqual(list(frames), ["capture_1"])
        self.assertNotIn("subject", cues[0])
        story = direction(self.raw, self.brief, frames)
        self.assertEqual([s["role"] for s in story["shots"]], list(ROLES))
        self.assertEqual(story["shots"][0]["sentence"], self.brief["conclusion"])
        self.assertFalse(story["format_fallback"])
        first = story["shots"][0]
        self.assertEqual(first["focus"], "environment")
        prompt = image_prompt(first)
        self.assertTrue(prompt.startswith("3D rendered scene, dark enclosed space"))
        self.assertIn("glowing particles", prompt)
        self.assertEqual(shot_prompt({}, dict(first, narration="a clock")), prompt)
        for forbidden in ("yellow", "journey", "2026", "UNKNOWN", "clock", "summer"):
            self.assertNotIn(forbidden, prompt)

    def test_role_schema_and_local_recovery(self):
        frames, _ = profiles({})
        self.assertEqual(list(story_schema(frames)["properties"])[2:], list(ROLES))
        story = direction({}, self.brief, frames)
        self.assertTrue(story["format_fallback"])
        self.assertEqual(len(story["shots"]), 4)
        self.assertNotIn("cavern", image_prompt(story["shots"][0]))

    def test_token_budget(self):
        class FakeTokenizer:
            model_max_length = 77

            def __call__(self, text, **kwargs):
                return {"input_ids": [0] * (len(text.split()) + 2)}
        prompt = image_prompt({"visual": {"art_medium": "3D render", "subject": "shapes " * 100,
                                          "environment": "forest"}}, FakeTokenizer())
        self.assertLessEqual(len(prompt.split()) + 2, 77)
        self.assertIn("forest", prompt)

    def test_explicit_boundaries(self):
        segments = directed_segments(["Mr. East arrives.", "Another sentence.", "There.", "End."])
        counts = scene_frame_counts("", [{"start": i} for i in range(7)], 7, 24,
                                    total_seconds=7, segments=segments)
        self.assertEqual(counts, [72, 48, 24, 24])

    def test_one_pass_to_video_plan(self):
        old = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            os.chdir(temp)
            try:
                interest_only.save("source_api.json", {"id": "video", "snippet": {
                    "title": "Underground caverns", "description": "A network of tunnels"}})
                interest_only.save("comments_api.json", {"comments": [{"text": "summer 2026", "likes": 5}]})
                self.brief["facts"].append("summer 2026")
                with patch("shorts.plan.generate", side_effect=[json.dumps(self.brief), json.dumps(self.raw)]) as model, \
                     patch("shorts.thumbnail_review.download_source", return_value=(None, "", "")), \
                     patch("shorts.thumbnail_review.download_captures", return_value=[]), \
                     patch("shorts.creative_story.describe", return_value={"capture_1": self.entry}):
                    interest_only.analyze()
                    creative_story.main()
                    scene_thumbnail.plan()
                    creative_video.plan()
                self.assertEqual(model.call_count, 2)
                self.assertNotIn("summer 2026", model.call_args.args[1]["facts"])
                plan = json.loads(Path("output/video_plan.json").read_text())["plan"]
                self.assertEqual(len(plan["scenes"]), 4)
                self.assertEqual(plan["outro_seconds"], 1.5)
                self.assertIn("dark enclosed space", shot_prompt(plan, plan["scenes"][0]))
            finally:
                os.chdir(old)
