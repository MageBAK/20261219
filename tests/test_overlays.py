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

    def test_one_word_per_event_with_fixed_center_and_rapid_pop(self):
        from shorts.render import active_captions
        self.assertEqual(overlays.hook_image(["ONE STEP", "REWINDS TIME?"]).size, (960, 300))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.ass"
            words = word_times(self.sentence, [], 2.8)
            stream = active_captions(path, words, scene_segments(self.sentence, 1), round(2.8*FPS))
            data = path.read_text()
            events = [e for e in data.splitlines() if e.startswith("Dialogue: 0,")]
            bands = [e for e in data.splitlines() if e.startswith("Dialogue: 1,")]
            self.assertEqual([e.split("}")[-1] for e in events], self.sentence.rstrip(".").upper().split())
            self.assertEqual(len(bands), 16 * len(events))
            self.assertTrue(all(r"\clip(" in band for band in bands))
            for event in events + bands:
                self.assertIn(r"\pos(540,1220)", event)
                self.assertIn(r"\fscx114\fscy134.52\t(0,60,\fscx100\fscy118)", event)
            self.assertIn(",136,", data)
            self.assertIn(",100,118,-1.5,0,1,8,5,5,", data)
            self.assertNotIn(r"\1vc", data)
            self.assertIn(overlays.face(136).getname()[0], data)
            self.assertIn("&HFFFFFF&", data)
            self.assertNotIn("00E6FF", data)
            self.assertEqual(" ".join(w["text"] for w in stream), self.sentence)
            self.assertTrue(all(w["center"] == [540, 1220] for w in stream))
            self.assertTrue(all(a["end_frame"] == b["start_frame"] for a, b in zip(stream, stream[1:])))
            self.assertEqual(stream[-1]["end_frame"], round(2.8*FPS))
            self.assertFalse(list(Path(tmp).glob("*.png")))

    def test_rapid_words_bridge_only_short_pauses_and_stop_before_outro(self):
        from shorts.render import active_captions
        words = [
            {"text": "In", "start": .125, "end": .20},
            {"text": "the", "start": .25, "end": .375},
            {"text": "shop.", "start": .625, "end": .75},
            {"text": "Return!", "start": 1.01, "end": 1.25},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.ass"
            stream = active_captions(path, words, [], 2*FPS)
            self.assertEqual([w["display_text"] for w in stream], ["IN", "THE", "SHOP", "RETURN"])
            self.assertEqual([(w["start_frame"], w["end_frame"]) for w in stream],
                             [(3, 6), (6, 15), (15, 18), (24, 30)])
            self.assertEqual(words[0], {"text": "In", "start": .125, "end": .20})
            self.assertIn("0:00:00.62,0:00:00.75", path.read_text())
            self.assertIn("0:00:01.00,0:00:01.25", path.read_text())

    def test_rapid_word_collision_and_long_names(self):
        from shorts.render import active_captions
        words = [
            {"text": "to", "start": 0., "end": .01},
            {"text": "a", "start": .01, "end": .13},
            {"text": "new", "start": .12, "end": .4},
            {"text": "record-breaking", "start": .4, "end": .6},
            {"text": "internationalization.", "start": .6, "end": 1.5},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.ass"
            tokens = active_captions(path, words, [], FPS)
            self.assertEqual(len(tokens), 5)
            self.assertEqual([w["start_frame"] for w in tokens], [0, 1, 3, 10, 14])
            self.assertTrue(all(a["end_frame"] == b["start_frame"] for a, b in zip(tokens, tokens[1:])))
            self.assertEqual(tokens[-1]["end_frame"], FPS)
            self.assertEqual(tokens[-2]["display_text"], "RECORD-BREAKING")
            self.assertLess(tokens[-1]["font_size"], tokens[2]["font_size"])
            font = overlays.face(100)
            for token in tokens:
                width = token["font_size"] * font.getlength(token["display_text"]) / sum(font.getmetrics())
                self.assertLessEqual(width * 1.15 + 2*7, 880)

    def test_overlay_sequence_reuses_plates_and_has_exclusive_end_frames(self):
        from shorts.render import active_captions
        words = [dict(text="first", start=0, end=4/FPS),
                 dict(text="internationalization", start=4/FPS, end=9/FPS),
                 dict(text="first", start=17/FPS, end=21/FPS)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream = active_captions(root / "words.ass", words, [], 21)
            overlays.word_overlay_sequence(stream, root, 25)
            self.assertEqual(len(list(root.glob("word_*.png"))), 4)
            for index, plate in enumerate(["word_000_pop", "word_000_pop", "word_000", "word_000",
                                           "word_001_pop", "word_001_pop", "word_001", "word_001",
                                           "word_001"] + ["blank"]*8 + ["word_000_pop"]*2 +
                                          ["word_000"]*2 + ["blank"]*4):
                self.assertTrue((root / f"{index:06d}.png").samefile(root / f"{plate}.png"))
            for plate in root.glob("word_*.png"):
                with Image.open(plate) as image:
                    self.assertEqual(image.size, (1080, overlays.WORD_HEIGHT))
                    left, top, right, bottom = image.getbbox()
                    self.assertGreater(left, 80)
                    self.assertLess(right, 1000)
                    self.assertGreater(top, 0)
                    self.assertLess(bottom, image.height)

    def test_caption_text_cannot_insert_ass_commands_or_extra_lines(self):
        from shorts.render import active_captions
        words = [dict(text=r"{\pos(10,20)}You'll return.", start=0., end=.5),
                 dict(text="...", start=.5, end=.65)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.ass"
            tokens = active_captions(path, words, [], FPS)
            self.assertEqual([t["display_text"] for t in tokens], ["YOU'LL", "RETURN"])
            self.assertNotIn(r"\pos(10,20)", path.read_text())
            self.assertEqual(path.read_text().count("Dialogue: 0,"), 2)

    def test_alignment_preserves_names_and_timing(self):
        from shorts.timing import alignment_times
        words = word_times("One multi-token name.", [], 1.2)
        expected = [w["text"] for w in words]
        aligned, mode = alignment_times(words, [0, 1, 4, 5],
                                        [(0, 0), (1, 12), (2, 18), (3, 20), (4, 37)], 1.2)
        self.assertEqual(mode, "whisper_forced")
        self.assertEqual([w["text"] for w in aligned], expected)
        self.assertEqual([w["start"] for w in aligned], [0, .24, .74])
        partial, mode = alignment_times(words, [0, 1, 4, 5], [(0, 0), (4, 37)], 1.2)
        self.assertEqual(mode, "whisper_partial")
        self.assertEqual([w["text"] for w in partial], expected)
        self.assertEqual(partial[1]["end"], partial[2]["start"])
        self.assertEqual(alignment_times(words, [0, 1, 4, 5], [], 1.2), (words, "tts"))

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
