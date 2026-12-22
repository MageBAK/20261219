import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from shorts import creative_story, creative_video, interest_only, scene_thumbnail
from shorts.four_shots import (ROLES, _system_fallback, _title_echo, _visual_lines, _viewer_lines,
                                content_view, direction, focus_brief, image_prompt, observation,
                                profiles, story_schema, visual_direction, visual_identifiers)
from shorts.images import shot_prompt
from shorts.progress import artifact_read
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
        self.raw = {r: {"sentence": "The scene reveals a network of tunnels stretching beneath the abandoned city after the final battle.",
                        "visual_ref": "capture_1", "framing": "wide shot", "focus": "subject"}
                    for r in reversed(ROLES)}
        self.raw.update(top_hook_line1="UNDERGROUND JOURNEY", top_hook_line2="CAVERNS REVEALED")

    def test_title_echo_is_removed_from_spoken_fact_pool(self):
        brief = {"key_hook": "Godzilla Save The Earth gets a remaster.",
                 "facts": ["Godzilla Save The Earth - Official Accolade Trailer.",
                           "The remaster brings updated lighting and smoother combat."],
                 "viewer_pulse": ["I hope Godzilla Save The Earth gets remastered."]}
        focus_brief(brief, "Godzilla Save The Earth - Official Accolade Trailer")
        self.assertFalse(any(_title_echo(fact, brief["source_title"]) for fact in brief["facts"]))
        self.assertTrue(brief["viewer_pulse"])

    def test_audience_claim_can_repair_takeaway_without_system_copy(self):
        lines = list(_viewer_lines({"audience_claims": [
            "I hope Godzilla Save The Earth gets remastered."
        ]}))
        self.assertTrue(lines)
        self.assertEqual(len(lines[0].split()), 11)
        self.assertFalse(_system_fallback(lines[0]))
        self.assertTrue(_system_fallback("That is all this source tells us for now."))

    def test_ocr_code_filter_preserves_plain_acronyms(self):
        self.assertIsNone(creative_story.CODE_TOKEN.search("NASA"))
        self.assertIsNone(creative_story.CODE_TOKEN.search("HERO"))
        self.assertIsNotNone(creative_story.CODE_TOKEN.search("SINX6"))

    def test_observation_and_letterbox(self):
        boxed = Image.new("RGB", (160, 120))
        boxed.paste(self.view, (0, 15))
        self.assertEqual(content_view(boxed).size, (160, 90))
        self.assertEqual(content_view(self.view).size, self.view.size)
        self.assertEqual(self.entry["style"]["dominant_colors"], ["red"])
        self.assertIsNone(self.entry["text"]["exact_text"])
        self.assertEqual(observation(self.view, {})["text"]["text_status"], "UNKNOWN")

    def test_physical_phrases_retain_structure_and_materials(self):
        answers = {"style": '{"art_medium":"3d_render","lighting":"no_light","materials":["metal","wood"]}',
                   "physical": "In the foreground, a red figure with raised arms. In the background, a blue tower."}
        names = visual_identifiers({"title": "Trailer | Tower Defense Simulator"})
        frames, _ = profiles({"capture_1": observation(self.view, answers)}, names)
        prompt = image_prompt({"visual": frames["capture_1"]})
        for cue in ("red figure", "blue tower", "metal and wood"):
            self.assertIn(cue, prompt)
        self.assertNotIn("no_light", prompt)

    def test_identical_hook_lines_use_the_observed_topic(self):
        brief = dict(self.brief, conclusion="The Winter Festival opens on the weekend.")
        self.raw["conclusion_hook"]["sentence"] = brief["conclusion"]
        self.raw.update(top_hook_line1="THIS WEEKEND", top_hook_line2="THIS WEEKEND")
        story = direction(self.raw, brief, {"capture_1": {}})
        self.assertEqual(story["top_hook_line1"], "WINTER FESTIVAL")
        self.assertEqual(story["top_hook_line2"], "THIS WEEKEND")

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
        self.assertEqual(story["shots"][0]["sentence"], self.raw["conclusion_hook"]["sentence"])
        self.assertFalse(story["format_fallback"])
        first = story["shots"][0]
        self.assertEqual(first["focus"], "environment")
        prompt = image_prompt(first)
        self.assertTrue(prompt.startswith("wide shot, main subject fully visible, 3D rendered scene, dark enclosed space"))
        self.assertIn("glowing particles", prompt)
        self.assertEqual(shot_prompt({}, dict(first, narration="a clock")), prompt)
        for forbidden in ("yellow", "journey", "2026", "UNKNOWN", "clock", "summer"):
            self.assertNotIn(forbidden, prompt)

    def test_no_platform_or_script_in_render_path(self):
        names = visual_identifiers({"title": "Deepwoken Across The Boundary", "description": "In Roblox"})
        observed = observation(self.view, {
            "style": '{"art_medium":"3d_render","rendering_style":"Deepwoken flat shading",'
                     '"geometry_style":"angular edges","materials":"rough stone"}',
            "physical": '{"subject_count":1,"subject_geometry":"Roblox cubic head",'
                        '"environment":"The Boundary dark cavern"}',
            "text": '{"text_status":"READABLE","exact_text":"Sample Game"}'})
        frames, _ = profiles({"capture_1": observed}, names)
        raw = {"visual_ref": "capture_1", "sentence": "FakeProduct will appear!",
               "visual": {"subject": "unobserved prop"}, "action": "inserting another name",
               "focus": "subject", "framing": "wide shot"}
        shot = visual_direction(raw, {"frames": frames})
        self.assertNotIn("sentence", shot)
        prompt = image_prompt(shot)
        for word in ("deepwoken", "roblox", "boundary", "unobserved", "fakeproduct", "sample game"):
            self.assertNotIn(word, prompt.lower())
        for cue in ("flat shading", "angular edges", "rough stone", "cubic head", "dark cavern"):
            self.assertIn(cue, prompt.lower())

    def test_category_is_editorial_only(self):
        from shorts.category_settings import editorial_direction
        self.assertEqual(len({editorial_direction(k) for k in ("19", "25", "27", "20")}), 4)
        self.assertNotIn("fictional", editorial_direction("20"))
        shot = {"visual": {"subject": "blue shape", "colors": "blue and white"}}
        for k in ("19", "25", "27", "20"):
            self.assertEqual(image_prompt(shot), image_prompt(dict(shot, editorial_direction=editorial_direction(k))))

    def test_legacy_thumbnail_uses_only_observations(self):
        from shorts.style_reference import source_visual
        with patch("shorts.creative_story.describe", return_value={"original": self.entry}) as describe:
            a = source_visual(self.view, {"title": "New game trailer"})
            b = source_visual(self.view, {"title": "Wildlife presentation"})
        self.assertEqual(a, b)
        self.assertEqual(describe.call_args.args[0], [("original", self.view)])
        self.assertNotIn("subject", a)

    def test_repair_never_reads_palette_or_backdrop_and_uses_viewer_claims(self):
        visual_lines = list(_visual_lines({"capture_1": {
            "subject": "a figure wearing red clothes", "environment": "a dark corridor with arches",
            "colors": "blue, cyan and teal", "backdrop": "blue"}}))
        self.assertEqual(visual_lines, [("The frame shows a figure wearing red clothes.", "capture_1"),
                                       ("The background shows a dark corridor with arches.", "capture_1")])
        claims = {"viewer_pulse": ["I cannot wait to fight again.", "Where is the new shop?"]}
        self.assertIn("One viewer says I cannot wait to fight again.", list(_viewer_lines(claims)))
        self.assertIn("One viewer asks where is the new shop.", list(_viewer_lines(claims)))

    def test_role_schema_and_local_recovery(self):
        frames, _ = profiles({})
        self.assertEqual(list(story_schema(frames)["properties"])[2:], list(ROLES))
        story = direction({}, self.brief, frames)
        self.assertTrue(story["format_fallback"])
        self.assertEqual(len(story["shots"]), 6)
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

    def test_observations_use_ranked_refs_and_not_unconfirmed_detector_names(self):
        current = [{"index": i, "image": self.view, "url": ""} for i in (1, 2, 3)]
        analysis = {"text_objects": [], "size": self.view.size,
                    "visual_objects": [{"confidence": .79, "bbox": [10, 5, 125, 84],
                                        "label": "elephant"}]}
        ranked = [(name + ".png", self.view, analysis)
                  for name in ("capture_1", "capture_3", "capture_2", "original_thumbnail")]
        def observe(images):
            return {ref: observation(image, {}) for ref, image in images}
        with patch.object(creative_story, "artifact_read", return_value={"id": "video"}), \
             patch.object(creative_story, "write"), \
             patch("shorts.thumbnail_review.download_source", return_value=(self.view, "", "")), \
             patch("shorts.thumbnail_review.download_captures", return_value=current), \
             patch("shorts.source_reframe.source_images", return_value=ranked), \
             patch.object(creative_story, "describe", side_effect=observe):
            result = creative_story.prepare_visuals()
            refs = ["capture_1", "capture_3", "capture_2"]
            self.assertEqual(list(result["observations"]), [*refs, "original"])
            frames, _ = profiles(result["observations"])
            self.assertEqual(list(frames), refs)
            schema = story_schema(frames)["properties"]["conclusion_hook"]
            self.assertEqual(schema["properties"]["visual_ref"]["enum"], refs)
            self.assertNotIn("elephant", json.dumps(frames))
            ranked.clear()
            with self.assertRaisesRegex(FileNotFoundError, "No usable"):
                creative_story.prepare_visuals()

    def test_one_pass_to_video_plan(self):
        old = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            os.chdir(temp)
            try:
                interest_only.save("source_api.json", {"id": "video", "snippet": {
                    "title": "Underground caverns", "description": "A network of tunnels"}})
                interest_only.save("comments_api.json", {"comments": [{"text": "summer 2026", "likes": 5}]})
                self.brief["facts"].append("summer 2026")
                with patch("shorts.plan.generate", side_effect=[
                         json.dumps(self.brief),
                         json.dumps({"title": "Underground Caverns Reveal Hidden Tunnels",
                                     "banner_line1": "UNDERGROUND CAVERNS",
                                     "banner_line2": "HIDDEN TUNNELS"}),
                         json.dumps(self.raw)]) as model, \
                     patch("shorts.thumbnail_review.download_source", return_value=(None, "", "")), \
                     patch("shorts.thumbnail_review.download_captures", return_value=[
                         {"index": 1, "image": self.view, "url": ""}]), \
                     patch("shorts.source_reframe.source_images", return_value=[
                         ("capture_1.png", self.view, {"text_objects": []})]), \
                     patch("shorts.creative_story.describe", return_value={"capture_1": self.entry}):
                    interest_only.analyze()
                    creative_story.main()
                    scene_thumbnail.plan()
                    creative_video.plan()
                self.assertEqual(model.call_count, 3)
                story_payload = model.call_args.args[1]
                self.assertNotIn("summer 2026", story_payload["facts"])
                self.assertEqual(story_payload["title"], "Underground Caverns Reveal Hidden Tunnels")
                brief = artifact_read("creative_brief.json")
                self.assertEqual(set(brief), {"core_topic", "key_hook", "facts", "visual_context",
                                               "viewer_pulse", "uncertainties"})
                story_report = artifact_read("creative_story.json")
                self.assertEqual(story_report["title"], "Underground Caverns Reveal Hidden Tunnels")
                self.assertEqual(story_report["banner"], {"line1": "UNDERGROUND CAVERNS",
                                                          "line2": "HIDDEN TUNNELS"})
                plan = artifact_read("video_plan.json")["plan"]
                self.assertEqual(len(plan["scenes"]), 6)
                self.assertEqual(plan["outro_seconds"], 3.0)
                self.assertEqual(plan["narration_target_seconds"], 30.0)
                self.assertEqual([seg["text"] for seg in plan["directed_segments"]],
                                 [self.raw[r]["sentence"] for r in ROLES])
                self.assertTrue(all(s["visual_ref"] == "capture_1" for s in plan["scenes"]))
                self.assertEqual([f.name for f in Path(".").glob("*.json")], ["shorts_result.json"])
                self.assertEqual(story_payload["viewer_pulse"], ["summer 2026"])
                self.assertIn("dark enclosed space", shot_prompt(plan, plan["scenes"][0]))
            finally:
                os.chdir(old)
