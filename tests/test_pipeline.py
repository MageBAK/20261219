import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from shorts.collect import duration_seconds, select
from shorts.plan import OutputTruncatedError, make_plan, validate_plan
from shorts.render import ass_time, captions


class PipelineTests(unittest.TestCase):
    def test_duration(self):
        self.assertEqual(duration_seconds("PT1M5S"), 65)
        self.assertEqual(duration_seconds("PT45S"), 45)
        self.assertEqual(duration_seconds("invalid"), 0)

    def test_selection(self):
        now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
        def item(date, duration, language):
            return {"id": "abcdefghijk", "snippet": {"title": "A new discovery",
                "publishedAt": date, "defaultAudioLanguage": language},
                "contentDetails": {"duration": duration}}
        items = [item("2026-12-18T11:00:00Z", "PT30S", "en"),
                 item("2026-12-19T10:00:00Z", "PT2M", "en"),
                 item("2026-12-19T11:00:00Z", "PT45S", "ko"),
                 item("2026-12-19T11:30:00Z", "PT30S", "en-US")]
        self.assertEqual(select(items, now)["chart_rank"], 4)
        self.assertIsNone(select(items[:3], now))

    def test_plan_validation(self):
        plan = {"title": "A story", "top_hook": "A New Discovery",
                "visual_bible": "A laboratory", "thumbnail": {"subtitle": "NEW DISCOVERY", "prompt": "A lens"},
                "scenes": [{"prompt": "A lens", "motion": "Camera moves"} for _ in range(6)]}
        self.assertEqual(validate_plan(plan), plan)
        plan["scenes"].pop()
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_make_plan_retries_truncated_narration_and_json(self):
        narration = ("A quiet laboratory discovers an unusual signal beneath the ocean. "
                     "Researchers compare readings, then notice the pattern repeats whenever a storm approaches. "
                     "One scientist proposes the signal travels through the seabed rather than air. "
                     "The team builds a test and records the same result again. "
                     "Their finding changes how they monitor the coast, while the source remains unknown. "
                     "The mystery continues, and evidence points toward a hidden connection between weather and the deep sea.")
        self.assertTrue(60 <= len(narration.split()) <= 75)
        plan = {"title": "The Signal Below", "top_hook": "A Hidden Ocean Signal",
                "visual_bible": "Fictional adult researchers in a coastal laboratory",
                "thumbnail": {"subtitle": "OCEAN SIGNAL", "prompt": "A scientist studying a glowing sonar screen"},
                "scenes": [{"prompt": f"Research scene {i} with coastal laboratory details",
                            "motion": "Researchers move naturally"} for i in range(6)],
                "highlight_words": ["signal", "ocean"]}
        with patch("shorts.plan.generate", side_effect=[
                OutputTruncatedError("truncated at 384 tokens"),
                narration,
                OutputTruncatedError("truncated at 1800 tokens"),
                json.dumps(plan)]) as mocked:
            result_narration, result_plan = make_plan({"title": "Ocean signal"})
        self.assertEqual(result_narration, narration)
        self.assertEqual(result_plan["title"], "The Signal Below")
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual([call.args[2] for call in mocked.call_args_list], [384, 512, 1800, 2200])

    def test_caption_file(self):
        self.assertEqual(ass_time(30), "0:00:30.00")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.ass"
            from PIL import ImageFont
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
            with patch("shorts.render.category_font", return_value=font):
                captions("One two three four", path)
            self.assertEqual(path.read_text().count("Dialogue:"), 2)


if __name__ == "__main__":
    unittest.main()
