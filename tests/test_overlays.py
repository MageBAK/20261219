import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

from shorts import overlays
from shorts.timing import word_times, scene_segments
from shorts.styles import FPS


class OverlayTests(unittest.TestCase):
    sentence = "The hands jump forward with every step."

    @patch("shorts.plan.generate")
    def test_json_phrase_boundaries(self, generate):
        scenes = scene_segments(self.sentence, 1)
        generate.return_value = json.dumps({"highlights": ["jump forward"]})
        spans = overlays.tag_spans(scenes)
        self.assertEqual(spans, [[2, 4]])
        words = word_times(self.sentence, [], 2.8)
        cards = overlays.caption_cards(words, scenes, spans)
        self.assertEqual(cards[0]["lines"], ["THE HANDS", "JUMP FORWARD"])
        self.assertEqual(" ".join(c["text"] for c in cards), self.sentence)
        schema = generate.call_args.kwargs["response_schema"]["properties"]["highlights"]
        self.assertEqual((schema["minItems"], schema["maxItems"]), (1, 1))
        self.assertIn("jump forward", schema["items"]["enum"])
        for bad in ("jumps", "ump", "jump forward with", None, [], "unrelated"):
            generate.return_value = json.dumps({"highlights": [bad]})
            self.assertEqual(overlays.tag_spans(scenes), [[6, 7]])

    @patch("shorts.plan.generate")
    def test_invalid_picks_recover_independently(self, generate):
        text = "Could that clock be hiding a release date? " + self.sentence
        scenes = scene_segments(text, 2)
        generate.return_value = json.dumps({"highlights": ["hide", "jump forward"]})
        self.assertEqual(overlays.tag_spans(scenes), [[7, 8], [10, 12]])
        generate.return_value = json.dumps({"highlights": ["release date", "jump forward"]})
        spans = overlays.tag_spans(scenes)
        self.assertEqual(spans, [[6, 8], [10, 12]])
        cards = overlays.caption_cards(word_times(text, [], 5), scenes, spans)
        self.assertEqual(" ".join(c["text"] for c in cards), text)
        for span in spans:
            self.assertIn(span, [[c["emphasis_start"], c["word_end"]] for c in cards])
        generate.side_effect = OSError
        self.assertEqual(overlays.tag_spans(scenes), [[7, 8], [14, 15]])

    def test_all_emphasis_choices_land_on_yellow_line(self):
        text = ("Could that clock be hiding a release date? Imagine stepping onto the bridge after dark. "
                "The hands jump forward with every step. You freeze, and the ticking stops. "
                "You take one step back, and the hands reverse. What happens if you run to the other side?")
        words = word_times(text, [], 16)
        for scene in scene_segments(text):
            for phrase, span in overlays.emphasis_options(scene).items():
                with self.subTest(phrase=phrase):
                    cards = overlays.caption_cards(words, [scene], [span])
                    self.assertEqual(" ".join(c["text"] for c in cards), scene["text"])
                    self.assertTrue(all(2 <= len(c["text"].split()) <= 4 for c in cards))
                    self.assertIn(span, [[c["emphasis_start"], c["word_end"]] for c in cards])
                    self.assertIn(phrase.upper(), [c["lines"][1].strip(".,!?") for c in cards])

    def test_no_reordering_or_lost_words(self):
        words = word_times(self.sentence, [], 2.8)
        for spans in ([], [[0, 1]], [[1, 3]], [[5, 7]]):
            cards = overlays.caption_cards(words, scene_segments(self.sentence, 1), spans)
            visible = [line for c in cards for line in c["lines"] if line]
            self.assertEqual(" ".join(visible), self.sentence.upper())

    def test_safe_area_and_bounce(self):
        self.assertEqual(overlays.hook_image(["ONE STEP", "REWINDS TIME?"]).size, (960, 300))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "seq"
            cards = [{"lines": ["THE HANDS", "JUMP FORWARD"], "start": 0, "end": 6/FPS}]
            overlays.frame_sequence(root, cards, 7)
            bounds = []
            for i in range(7):
                with Image.open(root / f"{i:06d}.png") as image:
                    self.assertEqual(image.size, (1080, 420))
                    box = image.getchannel("A").point(lambda x: 255 if x > 190 else 0).getbbox()
                    if i == 6:
                        self.assertIsNone(box)
                    else:
                        self.assertTrue(0 < box[0] < box[2] < 1080 and 0 < box[1] < box[3] < 420)
                        bounds.append(box[2] - box[0])
            self.assertLess(bounds[0], bounds[3])
            self.assertGreater(bounds[1], bounds[3])
            self.assertEqual(bounds[3], bounds[5])

    def test_optional_alignment(self):
        words = word_times("One step.", [], 1)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "words.json"
            with patch.dict(os.environ, SHORTS_WHISPER_WORDS=str(file)):
                file.write_text(json.dumps([dict(word=" One", start=.1, end=.35),
                                            dict(word=" step", start=.4, end=.94)]))
                aligned, source = overlays.aligned_words(words, 1)
                self.assertEqual((source, aligned[1]["text"], aligned[1]["start"]), ("whisper", "step.", .4))
                file.write_text("[]")
                self.assertEqual(overlays.aligned_words(words, 1), (words, "tts"))
