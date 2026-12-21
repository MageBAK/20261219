import json
import re
import unittest
from unittest.mock import patch
from shorts.universal import (FIELDS, identifiers, frame_evidence, interest_text, normalize_joint,
                              build_universal_sd_prompt, local_highlight_spans, physical_text, STORY_PROMPT, VISION_PROMPT, timing_answer)
from shorts.creative_video import direct_shots
from shorts.images import shot_prompt
from shorts.timing import scene_segments


class FakeTokenizer:
    model_max_length = 77
    def __call__(self, text, **kwargs):
        return {"input_ids": [0] + re.findall(r"[\w]+|[^\w\s]", text) + [1]}


class UniversalTests(unittest.TestCase):
    def profile(self, art, mood, subject, environment):
        return dict(zip(FIELDS, (art, mood, subject, environment)))

    def story(self, profile):
        lines = [
            "The visible shape provides the strongest clue here.",
            "The subject moves closer while the shadows shift.",
            "You notice a striking shape beside the subject.",
            "The setting changes as the figure approaches it.",
            "Now a small movement reveals a surprising detail.",
            "What could happen if the figure moves closer?",
        ]
        return {"visual_profile": profile,"top_hook_line1": "HIDDEN CLUE",
                "top_hook_line2": "VISIBLE SHAPE", "sentences": lines,
                "shots": [{"action": "approaching the observed shape", "focus": "subject",
                           "framing": "medium view", "emphasis": "hidden clue"} for _ in lines]}

    def test_source_names_and_dates_are_removed_before_story(self):
        snippet = {"title":"BITE BY NIGHT - Official Return Trailer",
                   "description":"What's coming to Roblox Bite By Night."}
        names = identifiers(snippet)
        self.assertNotIn("BBN", interest_text("Does BBN return on December 23 at 9:35?", names))
        self.assertNotIn("December", interest_text("Does BBN return on December 23 at 9:35?", names))
        self.assertNotIn("9:35", interest_text("Does BBN return on December 23 at 9:35?", names))
        self.assertEqual(physical_text("Roblox blocky figure in the dark night", names), "blocky figure in the dark night")
        chars = self.profile("blocky plastic 3d figure","dark foggy night with orange fire","square green head, blocky torso","wooden planks and trees")
        ev = frame_evidence({"capture_1":{"description":"Roblox digital clock reads 11:10", "physical":chars}}, names)
        self.assertEqual(ev[0]["physical"], chars)
        self.assertNotIn("Roblox", json.dumps(ev))

    def test_five_genres_use_one_prompt_path_and_keep_observed_tone(self):
        cases = [
            self.profile("blocky plastic 3d toys", "dark foggy night with orange fire", "square green head black outfit", "wood deck pine trees"),
            self.profile("voxel block art", "bright warm sunrise", "cube head blue shirt", "cubic grass stone terrain"),
            self.profile("stylized 3d cartoon", "bright colorful afternoon", "animated figure blue jacket", "grassy hills wooden hut"),
            self.profile("live action film", "tense low key light", "realistic person dark coat", "urban corridor wet pavement"),
            self.profile("2d cel shaded anime", "dramatic sunset warm embers", "spiky dark hair blue jacket", "rocky field orange sky"),
        ]
        for profile in cases:
            with self.subTest(profile=profile):
                story=normalize_joint(self.story(profile), [], ())
                segments=scene_segments(story["narration"])
                plan=direct_shots(story, {}, segments)
                self.assertEqual(plan["visual_profile"],profile)
                self.assertEqual(len(plan["scenes"]),6)
                for s in plan["scenes"]:
                    prompt=shot_prompt(plan,s,FakeTokenizer())
                    self.assertTrue(prompt.startswith(profile["art_medium"]))
                    self.assertIn(profile["lighting_mood"],prompt)
                    self.assertIn(profile["environment"],prompt)
                    self.assertIn(profile["character_appearance"],prompt)
                    self.assertLessEqual(len(FakeTokenizer()(prompt)["input_ids"]),77)
                self.assertTrue(story["sentences"][0].endswith("."))
                self.assertTrue(story["sentences"][-1].endswith("?"))
                self.assertFalse(story["top_hook_line2"].endswith("?"))
                self.assertEqual(len(local_highlight_spans(segments, story["shots"])),6)

    def test_token_budget_keeps_each_field(self):
        profile=self.profile("blocky glossy molded plastic detailed 3d toys with clean beveled geometric surfaces",
                             "dark smoky foggy night with glowing orange fire and tense atmosphere",
                             "square cube head green body black shirt red gloves blue trousers silver shoes",
                             "wooden plank bridge over ground next to dark trees a hut glowing fire")
        prompt=build_universal_sd_prompt(profile,"turning toward the mysterious glowing object on the wooden deck",
                                         "low close angle",tokenizer=FakeTokenizer())
        self.assertLessEqual(len(FakeTokenizer()(prompt)["input_ids"]),77)
        for word in ["blocky","green","turning","wooden","dark"]:
            self.assertIn(word,prompt)

    def test_one_pass_local_completion_no_rejection(self):
        r=normalize_joint({}, [], ())
        self.assertTrue(r["format_recovery"])
        self.assertEqual(len(r["sentences"]),6)
        self.assertEqual(len(r["shots"]),6)
        self.assertTrue(r["sentences"][0].endswith("."))
        self.assertTrue(r["sentences"][-1].endswith("."))
        self.assertEqual(len(r["top_hook_line1"].split()),2)
        self.assertEqual(len(r["top_hook_line2"].split()),2)
        self.assertNotIn("December", normalize_joint({"sentences":["The story returns on December 23 at 9:35."]},[],())["narration"])

    def test_answer_first_contract_and_observation_prompt(self):
        self.assertIn("ANSWER FIRST", STORY_PROMPT)
        self.assertIn("Show that same result in shot 1", STORY_PROMPT)
        self.assertIn("Sentences 2–5 explain", STORY_PROMPT)
        self.assertNotIn("JSON", VISION_PROMPT)
        out = normalize_joint(self.story(self.profile("voxel blocks", "dim red light", "cube head figure", "dark room")), [], ())
        self.assertEqual(out["sentences"][0], "The visible shape provides the strongest clue here.")
        self.assertEqual(out["top_hook_line2"], "VISIBLE SHAPE")
        self.assertEqual(out["shots"][0]["action"], "approaching the observed shape")

    def test_timing_answer_does_not_erase_the_question(self):
        raw = "Release date speculation: December 27th or 23rd at 9:35"
        self.assertIn("Release date speculation", interest_text(raw))
        self.assertNotIn("23rd", interest_text(raw))
        story = normalize_joint({}, [], (), timing_answer(raw))
        self.assertEqual(story["sentences"][0], "These visual clues alone cannot confirm the release date.")
        self.assertEqual(story["top_hook_line1"], "RELEASE DATE")
        self.assertEqual(story["top_hook_line2"], "NOT CONFIRMED")
        self.assertFalse(timing_answer("Why is the character holding a paper?"))

    def test_shared_month_covers_both_day_options_and_keeps_time_intact(self):
        for choices in ("December 27 or 23", "27th or 23rd of December"):
            seed = interest_text("Release date speculation: " + choices + " at 9:35")
            self.assertNotRegex(seed, r"\d")
            self.assertIn("Release date speculation", seed)
        self.assertEqual(interest_text("July 5 or 11:13"), "unconfirmed date or unconfirmed time")

    def test_shared_render_fields_exclude_shot_objects(self):
        from shorts.universal import STORY_SCHEMA
        fields = STORY_SCHEMA["properties"]["visual_profile"]["properties"]
        for key in ("art_medium", "lighting_mood"):
            self.assertNotIn("digital clock with glowing red elements", fields[key]["enum"])
            self.assertTrue(fields[key]["enum"])
        self.assertNotIn("enum", fields["character_appearance"])
        self.assertNotIn("enum", fields["environment"])

    def test_scene_brightness_uses_full_frame_and_requires_consensus(self):
        from PIL import Image
        from shorts.creative_story import midtone
        from shorts.universal import recover_profile
        frame = Image.new("RGB", (320, 240), (14, 14, 14))
        frame.paste("white", (120, 80, 200, 160))
        self.assertEqual(midtone(frame), 14)
        raw = self.profile("3d render", "warm lighting", "green figure", "woodland")
        for values, dark in [([14, 22, 36, 172], True), ([12, 14, 136, 170], False), ([20], False)]:
            evidence = frame_evidence({str(i): {"description": "tree", "midtone": x}
                                       for i, x in enumerate(values)})
            profile = recover_profile(raw, evidence, ())
            self.assertEqual("deep shadows" in profile["lighting_mood"], dark)

    def test_speculation_keeps_visible_clauses_and_only_the_final_question(self):
        raw = self.story(self.profile("3d render", "warm lighting", "green figure", "woodland"))
        raw["sentences"][1:] = [
            "A green figure stands outdoors, no time markers present.",
            "A silver bell swings gently, no date indicators.",
            "A glowing dial shows no numbers or time.",
            "The leaves on the ground have no shine.",
            "Which detail would you check next? The glowing dial.",
        ]
        raw["shots"][3].update(subject="a glowing dial")
        result = normalize_joint(raw, [], (), timing_answer("When is the release date?"))
        self.assertEqual(result["sentences"][1:], [
            "A green figure stands outdoors.", "A silver bell swings gently.",
            "Look closely at the glowing dial.", raw["sentences"][4],
            "Which detail would you check next?",
        ])
        self.assertEqual(len(scene_segments(result["narration"])), 6)
        unchanged = normalize_joint(raw, [], ())
        self.assertEqual(unchanged["sentences"][1:5], raw["sentences"][1:5])

    def test_action_and_framing_keep_distinct_clauses(self):
        p = self.profile("3d render", "warm low light", "bridge", "forest")
        prompt = build_universal_sd_prompt(p, "centered, weathered wood", "wide shot, centered",
                                           "detail", FakeTokenizer(), shot_subject="bridge")
        self.assertEqual(prompt.count("centered"), 1)
        self.assertIn("centered close-up", prompt)
        self.assertIn("weathered wood", prompt)

    def test_subject_view_preserves_context_and_does_not_change_style_frame(self):
        from PIL import Image
        from shorts.creative_story import subject_view
        image = Image.new("RGB", (300, 240))
        image.paste("white", (120, 90, 180, 150))
        crop = subject_view(image)
        self.assertEqual(crop.size, (100, 100))
        self.assertEqual(crop.getbbox(), (20, 20, 80, 80))
        self.assertEqual(image.size, (300, 240))
        for size, box in [((300, 240), None), ((300, 240), (5, 5, 65, 65)),
                          ((300, 240), (110, 90, 111, 91)), ((300, 240), (0, 0, 300, 240))]:
            frame = Image.new("RGB", size)
            if box:
                frame.paste("white", box)
            self.assertIs(subject_view(frame), frame)

    def test_shot_specific_subject_background_without_global_clutter(self):
        p = self.profile("blocky 3d figures", "dim red lighting", "green block figure", "wood bridge and house")
        raw = self.story(p)
        raw["shots"][0].update(subject="single red circular clock", background="plain dark backdrop",
                               action="glowing red rim", focus="detail")
        result = normalize_joint(raw, [], ())
        plan = direct_shots(result, {}, scene_segments(result["narration"]))
        prompt = shot_prompt(plan, plan["scenes"][0], FakeTokenizer())
        self.assertIn("red circular clock", prompt)
        self.assertIn("plain dark backdrop", prompt)
        self.assertNotIn("green block figure", prompt)
        self.assertNotIn("wood bridge", prompt)
        self.assertIn("dim red lighting", prompt)
        self.assertIn("crisp edges", prompt)
        self.assertLessEqual(len(FakeTokenizer()(prompt)["input_ids"]), 77)

    def test_prop_focus_omits_extra_person(self):
        p=self.profile("live action film", "dim red light", "one person in blue coat", "dark room")
        prompt=build_universal_sd_prompt(p,"a red clock on a table","macro closeup","detail")
        self.assertNotIn("person in blue coat", prompt)
        self.assertIn("red clock",prompt)

    def test_subject_appears_once_when_action_and_background_repeat_it(self):
        profile = self.profile("angular matte 3d render", "blue light", "a brass bell", "studio")
        for action, background, expected in [
            ("the silver bell swings gently", "dark wall", "swings gently"),
            ("a bell swings against a dark wall", "a dark wall", "swings"),
            ("silver bell", "the silver bell", "one silver bell"),
        ]:
            with self.subTest(action=action):
                prompt = build_universal_sd_prompt(
                    profile, action, "tight close-up", "detail", FakeTokenizer(),
                    shot_subject="a single silver bell", shot_background=background)
                self.assertIn("one silver bell", prompt)
                self.assertIn(expected, prompt)
                self.assertEqual(prompt.split().count("one"), 1)
                self.assertEqual(prompt.count("bell"), 1)
                self.assertLessEqual(prompt.count("dark wall"), 1)
                self.assertIn("blue light", prompt)

    def test_distinct_action_detail_survives_subject_cleanup(self):
        profile = self.profile("matte 3d render", "blue light", "a brass bell", "studio")
        prompt = build_universal_sd_prompt(
            profile, "a bell-shaped pendant reflects light", "side view", "detail", FakeTokenizer(),
            shot_subject="a silver bell", shot_background="tall grass")
        self.assertIn("bell-shaped pendant reflects light", prompt)
        self.assertNotIn("tall grass", prompt)
        self.assertIn("plain blue backdrop", prompt)

    def test_fragmented_field_cannot_overrun_clip_or_displace_subject(self):
        for medium in ("matte " + "x-" * 100, "x-" * 100):
            profile = self.profile(medium, "blue light", "a silver bell", "studio")
            prompt = build_universal_sd_prompt(profile, "swinging", "side view", tokenizer=FakeTokenizer())
            self.assertLessEqual(len(FakeTokenizer()(prompt)["input_ids"]), 77)
            self.assertIn("silver bell", prompt)
            self.assertIn("blue light", prompt)

    def test_style_observation_fills_only_missing_medium(self):
        from shorts.universal import recover_profile
        evidence = frame_evidence({
            "first": {"description": "silver bell", "style_observation": "unknown"},
            "second": {"style_observation": "Faceted matte surfaces"},
        })
        recovered = recover_profile({"art_medium": "not visible"}, evidence, ())
        self.assertEqual(recovered["art_medium"], "faceted matte surfaces")
        known = recover_profile({"art_medium": "ink on paper"}, evidence, ())
        self.assertEqual(known["art_medium"], "ink on paper")

    def test_evidence_retains_articles_and_withheld_reading(self):
        names = identifiers({"description": "JOIN THE NEWS from The Channel"})
        self.assertNotIn("the", [n.lower() for n in names])
        ev = frame_evidence({"a": {"description": "The reading on the dial is 11:10."}}, names)
        self.assertEqual(ev[0]["description"], "the reading on the dial is an unverified reading")
        self.assertNotIn("11:10", json.dumps(ev))

    def test_isolated_subject_compiler_removes_competing_background_objects(self):
        profile = self.profile("2d cel shading", "high contrast lighting", "white ornament", "stone room")
        prompt = build_universal_sd_prompt(
            profile, "centered, static, clearly visible", "wide shot", "subject", FakeTokenizer(),
            shot_subject="white emblem with black outline",
            shot_background="dark red background with fireplace and brick wall")
        self.assertTrue(prompt.startswith("one white emblem with black outline"))
        self.assertIn("plain dark red backdrop", prompt)
        self.assertNotIn("fireplace", prompt)
        self.assertNotIn("brick", prompt)
        self.assertIn("complete silhouette", prompt)
        self.assertLessEqual(len(FakeTokenizer()(prompt)["input_ids"]), 77)
        figure = build_universal_sd_prompt(profile, "standing on battlefield with weapons",
            "close up", "detail", FakeTokenizer(), shot_subject="yellow figure",
            shot_background="cityscape with stone wall and buildings")
        for word in ("battlefield", "weapons", "cityscape", "buildings"):
            self.assertNotIn(word, figure)
        scene = build_universal_sd_prompt(profile, "flames burning", "wide shot",
            "environment", FakeTokenizer(), shot_subject="fireplace", shot_background="brick wall")
        self.assertIn("brick wall", scene)
        self.assertIn("fireplace", scene)

    def test_cover_art_not_used_as_video_evidence(self):
        e = frame_evidence({"original": {"description": "white symbol over red poster"},
                            "capture_1": {"description": "armored figure in blue light"}})
        self.assertEqual([x["frame"] for x in e], ["capture_1"])
        self.assertEqual(frame_evidence({"original": {"description": "red poster"}})[0]["frame"], "original")

    def test_bare_feature_name_is_not_confirmation(self):
        from shorts.universal import ambiguous_feature_answer
        raw = "SPECIAL ITEM NAME"
        self.assertNotIn(raw, interest_text(raw))
        out = normalize_joint(self.story(self.profile("3d render", "blue light", "silver object", "studio")), [], (),
                              ambiguous_feature_answer(raw))
        self.assertEqual(out["top_hook_line2"], "NOT CONFIRMED")
        self.assertIn("do not confirm", out["sentences"][0])
        self.assertFalse(ambiguous_feature_answer("WHAT IS THE BLUE OBJECT?"))

    def test_sentence_lives_with_its_shot_and_remains_aligned(self):
        from shorts.universal import STORY_SCHEMA
        self.assertNotIn("sentences", STORY_SCHEMA["required"])
        schema = STORY_SCHEMA["properties"]["shots"]
        self.assertEqual((schema["minItems"], schema["maxItems"]), (6, 6))
        self.assertIn("sentence", schema["items"]["required"])
        raw = self.story(self.profile("3d render", "blue light", "silver bell", "studio"))
        for shot, line in zip(raw["shots"], raw.pop("sentences")):
            shot["sentence"] = line
        raw["shots"][2].update(subject="silver bell", sentence="The silver bell glows under the blue light.")
        for gap in (False, True):
            if gap:
                raw["shots"][1]["sentence"] = ""
            out = normalize_joint(raw, [], ())
            self.assertEqual(out["format_recovery"], gap)
            self.assertEqual(len(out["sentences"]), 6)
            scenes = direct_shots(out, {}, scene_segments(out["narration"]))["scenes"]
            self.assertEqual(scenes[2]["shot_subject"], "silver bell")
            self.assertEqual(scenes[2]["narration"], raw["shots"][2]["sentence"])
            self.assertTrue(out["sentences"][-1].endswith("?"))


if __name__=="__main__":
    unittest.main()
