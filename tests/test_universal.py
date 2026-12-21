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


if __name__=="__main__":
    unittest.main()
