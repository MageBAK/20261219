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
    def test_copy_and_tag_boundaries(self, generate):
        scenes = scene_segments(self.sentence, 1)
        generate.return_value = "The hands <hl>jump forward</hl> with every step."
        spans = overlays.tag_spans(scenes)
        self.assertEqual(spans, [[2, 4]])
        words = word_times(self.sentence, [], 2.8)
        cards = overlays.caption_cards(words, scenes, spans)
        self.assertEqual(cards[0]["lines"], ["THE HANDS", "JUMP FORWARD"])
        self.assertEqual(" ".join(c["text"] for c in cards), self.sentence)
        for bad in ("The hands <hl>jump</hl>.", "The hands j<hl>ump</hl> forward with every step.",
                    "The hands <hl>jump forward with</hl> every step."):
            generate.return_value = bad
            self.assertEqual(overlays.tag_spans(scenes), [])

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
