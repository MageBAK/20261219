import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from shorts.source_reframe import (SIZE, _crop_around_object, _scene_object, blur_letterbox, create_scene_frames, frame_quality, reframe)


class SourceReframeTests(unittest.TestCase):
    def test_subject_headroom_is_at_least_28_percent_with_blurred_padding(self):
        source = Image.new("RGB", (1280, 720), "#9A542B")
        frame, layout = reframe(source, subject_box=[480, 35, 800, 500], return_layout=True)
        self.assertEqual(frame.size, SIZE)
        self.assertGreaterEqual(layout["headroom_ratio"], .28)
        self.assertGreater(layout["headroom_padding_top"], 0)

    def test_low_confidence_object_is_ignored(self):
        objects = [{"label": "umbrella", "confidence": .408, "bbox": [900, 20, 1200, 300]}]
        self.assertIsNone(_scene_object(objects, "monster"))

    def test_missing_visual_object_preserves_full_source_with_blur_letterbox(self):
        source = Image.linear_gradient("L").resize((1280, 720)).convert("RGB")
        frame, layout = blur_letterbox(source, return_layout=True)
        self.assertEqual(frame.size, SIZE)
        self.assertEqual(layout["mode"], "blur_letterbox")
        self.assertIsNone(layout["visual_object"])
        self.assertEqual(layout["crop_box"], [0, 0, 1280, 720])

    def test_high_confidence_detector_frames_rank_first(self):
        source = Image.linear_gradient("L").resize((320, 180)).convert("RGB")
        base = {"text_objects": [], "ui_like": False, "text_area_ratio": 0.0}
        low = dict(base, visual_objects=[{"label": "person", "confidence": .52}])
        high = dict(base, visual_objects=[{"label": "person", "confidence": .96}])
        self.assertGreater(frame_quality(source, high)["score"],
                           frame_quality(source, low)["score"])

    def test_reframe_outputs_vertical_full_resolution(self):
        source = Image.new("RGB", (1280, 720), "#9A542B")
        frame = reframe(source, prefer_right=True)
        self.assertEqual(frame.size, SIZE)

    def test_native_portrait_is_not_letterboxed_as_a_small_inset(self):
        source = Image.new("RGB", (720, 1280), "#245078")
        frame = reframe(source)
        self.assertEqual(frame.size, SIZE)
        self.assertGreater(frame.getpixel((540, 100))[1], 60)

    def test_scene_frames_reuse_original_and_captures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (1280, 720), "#8A3020").save(root / "original_thumbnail.png")
            for index in (1, 2, 3):
                Image.new("RGB", (1280, 720), (index * 30, 80, 120)).save(
                    root / f"capture_{index}.png")
            output = root / "video_images"
            specs = [{"visual_ref": ref} for ref in ("original", "capture_1", "capture_2", "capture_3")]
            with patch("shorts.source_reframe.artifact_read", return_value={}), \
                 patch("shorts.source_reframe.artifact_write"):
                records = create_scene_frames(root, output, count=4, scene_specs=specs)
            self.assertEqual(len(records), 4)
            self.assertEqual([p.name for p in sorted(output.glob("*.png"))],
                             ["01.png", "02.png", "03.png", "04.png"])
            for path in output.glob("*.png"):
                with Image.open(path) as image:
                    self.assertEqual(image.size, SIZE)
            self.assertEqual([row["source"] for row in records],
                             ["original_thumbnail.png", "capture_1.png",
                              "capture_2.png", "capture_3.png"])

    def test_letterbox_retains_text_when_no_object_is_detected(self):
        image = Image.new("RGB", (320, 180), "red")
        sources = [("capture_2.png", image, {"text_objects": [{"bbox": [0, 0, 160, 90]}]})]
        with tempfile.TemporaryDirectory() as tmp, patch(
                "shorts.source_reframe.source_images", return_value=sources), patch("shorts.source_reframe.audit"):
            row, = create_scene_frames(tmp, Path(tmp) / "guides", 1, [{"visual_ref": "capture_2"}],
                                       size=(90, 160))
            self.assertEqual(row["layout"]["mode"], "blur_letterbox")
            self.assertEqual(row["layout"]["ocr_overlap"], .25)
            self.assertFalse(row["text_objects_avoided"])

    def test_subject_too_wide_for_a_portrait_window_keeps_the_full_frame(self):
        image = Image.new("RGB", (480, 360), "navy")
        obj = {"label": "figure", "confidence": .79, "bbox": [135, 74, 476, 315]}
        sources = [("capture_1.png", image, {"visual_objects": [obj]})]
        with tempfile.TemporaryDirectory() as tmp, patch(
                "shorts.source_reframe.source_images", return_value=sources), patch("shorts.source_reframe.audit"):
            row, = create_scene_frames(tmp, tmp, 1, [{"visual_ref": "capture_1"}], size=(90, 160))
            self.assertEqual(row["layout"]["mode"], "blur_letterbox")
            self.assertEqual(row["layout"]["crop_box"], [0, 0, 480, 360])
            self.assertTrue(row["text_objects_avoided"])

    def test_scene_pool_interleaves_frames_before_reusing_one(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = Image.new("RGB", (1280, 720), "#6A4930")
            first = {"text_objects": [], "foreground_mask": None, "visual_objects": [
                {"label": "person", "confidence": .9, "bbox": [100, 100, 180, 300]},
                {"label": "car", "confidence": .8, "bbox": [300, 100, 420, 260]}]}
            second = {"text_objects": [], "foreground_mask": None, "visual_objects": [
                {"label": "chair", "confidence": .85, "bbox": [700, 100, 800, 250]}]}
            with patch("shorts.source_reframe.source_images",
                       return_value=[("frame_a.png", image, first), ("frame_b.png", image, second)]):
                records = create_scene_frames(root, root / "frames", count=3)
            self.assertEqual([row["source"] for row in records],
                             ["frame_a.png", "frame_b.png", "frame_a.png"])
            self.assertEqual([row["visual_object"]["label"] for row in records],
                             ["person", "chair", "car"])

    def test_zoom_variants_keep_the_detected_object_inside_crop(self):
        image = Image.new("RGB", (1280, 720), "#6A4930")
        obj = {"bbox": [500, 100, 600, 250]}
        wide, _ = _crop_around_object(image, obj, [], zoom=1.0)
        tight, _ = _crop_around_object(image, obj, [], zoom=1.3)
        self.assertGreater(wide[3] - wide[1], tight[3] - tight[1])
        for box in (wide, tight):
            self.assertLessEqual(box[0], 500)
            self.assertLessEqual(box[1], 100)
            self.assertGreaterEqual(box[2], 600)
            self.assertGreaterEqual(box[3], 250)

    def test_repeated_capture_alternates_wide_close_and_horizontal_flip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = Image.new("RGB", (1280, 720), "#6A4930")
            analysis = {"text_objects": [], "foreground_mask": None,
                       "visual_objects": [{"label": "person", "confidence": .9,
                                           "bbox": [500, 100, 600, 300]}]}
            specs = [{"visual_ref": "capture_3", "source_subject": "person",
                      "visual": {"subject": "person"}, "framing": "wide shot"},
                     {"visual_ref": "capture_3", "source_subject": "person",
                      "visual": {"subject": "person"}, "framing": "close-up"},
                     {"visual_ref": "capture_3", "source_subject": "person",
                      "visual": {"subject": "person"}, "framing": "wide shot"},
                     {"visual_ref": "capture_3", "source_subject": "person",
                      "visual": {"subject": "person"}, "framing": "close-up"}]
            with patch("shorts.source_reframe.source_images",
                       return_value=[("capture_3.png", image, analysis)]):
                records = create_scene_frames(root, root / "frames", count=4, scene_specs=specs)
            layouts = [record["layout"] for record in records]
            self.assertEqual([layout["zoom"] for layout in layouts], [1.0, 1.36, 1.0, 1.36])
            self.assertEqual([layout["horizontal_flip"] for layout in layouts], [False, True, False, True])
            self.assertGreaterEqual(max(layout["zoom"] for layout in layouts) /
                                    min(layout["zoom"] for layout in layouts) - 1, .25)

    def test_missing_source_images_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                create_scene_frames(temp, Path(temp) / "frames", count=4)


if __name__ == "__main__":
    unittest.main()
