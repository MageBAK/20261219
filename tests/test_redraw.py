import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageChops, ImageOps

from shorts import redraw, source_reframe
from shorts.four_shots import ROLES, direction, evidence_lines, observation, profiles, repeats, visual_identifiers
from shorts.plan import source_banner


class RedrawTests(unittest.TestCase):
    def test_guide_is_only_a_crop_even_with_mask_and_ocr(self):
        raw = Image.linear_gradient("L").resize((640, 360)).convert("RGB")
        mask = Image.new("L", raw.size)
        mask.paste(255, (380, 55, 450, 280))
        result, data = source_reframe.reframe(
            raw, foreground_mask=mask, text_objects=[{"bbox": [310, 30, 345, 100]}],
            size=redraw.NATIVE, return_layout=True)
        left, top, right, bottom = data["crop_box"]
        self.assertLessEqual(left, 380)
        self.assertGreaterEqual(right, 450)
        self.assertEqual(data["ocr_overlap"], 0)
        pad = data["headroom_padding_top"]
        self.assertEqual(top, -pad)
        source = Image.new("RGB", (raw.width, raw.height + pad), raw.getpixel((0, 0)))
        source.paste(raw, (0, pad))
        target = ImageOps.fit(source.crop((left, top + pad, right, bottom + pad)), redraw.NATIVE,
                              method=Image.Resampling.LANCZOS)
        self.assertIsNone(ImageChops.difference(result, target).getbbox())

    def test_missed_lower_lettering_is_cropped_out_without_painting(self):
        raw = Image.new("RGB", (480, 270), "navy")
        for x in range(100, 370, 23):
            raw.paste("white", (x, 178, x+15, 204))
        with patch.object(source_reframe, "_letter_band", return_value=[97, 174, 371, 208]):
            _, data = source_reframe.reframe(raw, size=redraw.NATIVE, return_layout=True,
                                            subject_box=[218, 48, 258, 116])
        self.assertEqual(data["ocr_overlap"], 0)
        self.assertLessEqual(data["crop_box"][3], 174)

    def test_missing_selected_frame_never_uses_an_unrelated_source(self):
        source = [("capture_2.png", Image.new("RGB", (640, 360)), {})]
        with tempfile.TemporaryDirectory() as root, patch.object(
                source_reframe, "source_images", return_value=source), patch.object(
                    source_reframe, "audit") as audit:
            with self.assertRaisesRegex(FileNotFoundError, "capture_1"):
                source_reframe.create_scene_frames(root, root, 1, [{"visual_ref": "capture_1"}])
            audit.assert_called_once()
            self.assertEqual(audit.call_args.kwargs["reason"], "requested_visual_ref_unavailable")

    def test_concrete_subject_reaches_prompt_without_dialogue(self):
        view = Image.new("RGB", (240, 120), "navy")
        seen = observation(view, {"physical": "Foreground: black reptilian monster; city buildings"})
        frames, _ = profiles({"capture_1": seen}, visual_identifiers({"title": "Poster Title"}))
        prompt = redraw.redraw_prompt({"visual": frames["capture_1"], "narration": "Fake answer."})
        self.assertTrue(prompt.startswith("black reptilian monster, main subject fully visible"))
        self.assertIn("city buildings", prompt)
        self.assertIn("detailed scales", prompt)
        self.assertNotIn("Fake answer", prompt)
        self.assertNotIn("monster", redraw.redraw_prompt({"visual": {"subject": "white boat"}}))

    def test_story_subject_is_preserved_as_a_shared_prompt_anchor(self):
        prompt = redraw.redraw_prompt({
            "visual": {"subject": "a dark reptilian creature", "environment": "ruined city"},
            "story_subject": "the same giant reptilian monster with broad armored scales",
            "story_environment": "the same ruined coastal city",
            "story_style": "cinematic 3D render",
            "narration": "The creature approaches the damaged harbor."
        })
        self.assertTrue(prompt.startswith(
            "same recurring main subject, consistent appearance: the same giant reptilian monster"))
        self.assertIn("dark reptilian creature", prompt)
        self.assertIn("same story environment: the same ruined coastal city", prompt)

    def test_six_shots_and_independent_cover_use_selected_guides(self):
        received = []
        class Pipeline:
            tokenizer = None
            def __call__(self, **kwargs):
                received.append(kwargs)
                return SimpleNamespace(images=[Image.new("RGB", redraw.NATIVE, "green")])
        scenes = [{"visual_ref": f"capture_{i}", "visual": {"subject": "a red boat"}}
                  for i in [3, 1, 4, 2, 1, 3]]
        sources = [(f"capture_{i}.png", Image.new("RGB", (480, 270), (i*40, 0, 0)), {})
                   for i in range(1, 5)]
        cover_plan = {"shot": {"visual_ref": "capture_3", "visual": {"subject": "a red boat"}}}
        with tempfile.TemporaryDirectory() as root, patch.object(
                source_reframe, "source_images", return_value=sources), patch.object(
                    redraw, "artifact_read", return_value=cover_plan), patch.object(
                    redraw, "load_pipeline", return_value=(Pipeline(), int)) as loader, patch.object(
                        source_reframe, "audit"), patch.object(redraw, "audit"):
            redraw.generate(scenes, root)
            loader.assert_called_once()
            self.assertEqual(len(received), 7)
            self.assertEqual([row["generator"] for row in received[:6]], list(range(43, 49)))
            self.assertEqual(received[-1]["generator"], 7001)
            self.assertIn("distinct cover composition", received[-1]["prompt"])
            images = Path(root)
            for index, (kwargs, red) in enumerate(zip(received[:6], (120, 40, 160, 80, 40, 120), strict=True), 1):
                self.assertEqual(kwargs["image"].getpixel((320, 560)), (red, 0, 0))
                self.assertEqual(kwargs["image"].size, redraw.NATIVE)
                self.assertEqual(kwargs["strength"], .58)
                self.assertEqual(kwargs["num_inference_steps"], 4)
                self.assertEqual(kwargs["guidance_scale"], 0)
                with Image.open(images / f"{index:02}.png") as result:
                    self.assertEqual(result.size, (1080, 1920))
                    self.assertEqual(result.getpixel((100, 250)), (0, 128, 0))
                with Image.open(images / f"scene_native_{index:02}.png") as result:
                    self.assertEqual(result.size, redraw.NATIVE)
            with Image.open(images / "thumbnail_scene.png") as cover:
                self.assertEqual(cover.size, (1080, 1920))
                self.assertEqual(cover.getpixel((100, 250)), (0, 128, 0))
            with Image.open(images / "thumbnail_native.png") as cover:
                self.assertEqual(cover.size, redraw.NATIVE)
            self.assertFalse((images / "07.png").exists())


class NarrativeTests(unittest.TestCase):
    hook = "The Christmas Incident event drops on Christmas Day."
    fact = "TDS must take on a Christmas village turned against them."

    def test_real_answer_replaces_placeholders_and_unsupported_dates(self):
        for line in ["MAIN ANSWER", "KEY DETAIL", "CHRISTMAS INCIDENT", "EARLY JANUARY", ""]:
            banner = source_banner("CHRISTMAS INCIDENT", line, self.hook,
                                   source_title="Christmas Incident Trailer | Tower Defense Simulator")
            self.assertEqual(banner, ("CHRISTMAS INCIDENT", "DROPS CHRISTMAS DAY"))

    def test_evidence_skips_incomplete_clauses_and_promotion(self):
        facts = ["Delve into a story from the distant past; following a certain pumpkin "
                 "lord’s reign of terror, " + self.fact, "Play now https://example.org"]
        self.assertEqual(list(evidence_lines(facts)), [self.fact])

    def test_distinguish_reordered_hook_from_new_evidence(self):
        self.assertTrue(repeats(self.hook, [self.hook]))
        self.assertTrue(repeats("Christmas Day is when the Christmas Incident launches.", [self.hook]))
        self.assertFalse(repeats(self.fact, [self.hook]))

    def test_missing_evidence_is_reported_without_fabricating_narration(self):
        raw = {role: {"visual_ref": "capture_1", "sentence": text}
               for role, text in zip(ROLES, [self.hook, "",
                  "Players face gingerbread men and a familiar robot.",
                  "One viewer cannot wait to fight again."])}
        result = direction(raw, {"key_hook": self.hook, "facts": [self.fact]}, {"capture_1": {}})
        self.assertEqual(result["missing_roles"], [ROLES[1], ROLES[4], ROLES[5]])
        self.assertTrue(result["format_fallback"])
        self.assertEqual(result["repaired_roles"], [])
        self.assertEqual(result["shots"][1]["sentence"], "")
        self.assertNotIn(self.fact, result["narration"])
