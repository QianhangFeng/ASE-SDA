import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval_metrics import evaluate_metrics, verify_evaluation_environment


class CaptionMetricTests(unittest.TestCase):
    def test_missing_java_reports_actionable_error(self):
        with (TemporaryDirectory() as temporary,
              patch("tools.coco_caption_scorers.evaluation_home", return_value=Path(temporary)),
              patch("tools.coco_caption_scorers.shutil.which", return_value=None)):
            verify_evaluation_environment.cache_clear()
            try:
                with self.assertRaisesRegex(RuntimeError, r"uv sync --locked|setup_caption_evaluation"):
                    verify_evaluation_environment()
            finally:
                verify_evaluation_environment.cache_clear()

    def test_real_coco_caption_scores(self):
        try:
            verify_evaluation_environment()
        except RuntimeError as error:
            self.skipTest(str(error))

        predictions = [
            {"file_name": "truck.wav", "caption_predicted": "A red truck drives along the road!"},
            {"file_name": "dog.wav", "caption_predicted": "A dog is barking outside."},
        ]
        references = [
            {
                "file_name": "dog.wav",
                "caption_1": "A dog is barking outside.",
                "caption_2": "The dog barks loudly.",
                "caption_3": "A brown dog barks.",
                "caption_4": "A dog is heard barking outdoors.",
                "caption_5": "Outside a dog is barking.",
            },
            {
                "file_name": "truck.wav",
                "caption_1": "A red truck drives along the road.",
                "caption_2": "The red truck goes up the road.",
                "caption_3": "Someone drives a truck.",
                "caption_4": "A big red truck is moving.",
                "caption_5": "A truck drives away quickly.",
            },
        ]
        metrics = evaluate_metrics(predictions, references)
        self.assertEqual(
            set(metrics),
            {"bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l", "cider", "spice", "spider"},
        )
        for name, metric in metrics.items():
            with self.subTest(metric=name):
                self.assertTrue(math.isfinite(metric["score"]))
                self.assertGreater(metric["score"], 0.0)
                self.assertEqual(set(metric["scores"]), {"truck.wav", "dog.wav"})
                self.assertTrue(all(math.isfinite(value) for value in metric["scores"].values()))
        self.assertAlmostEqual(metrics["spider"]["score"],
                               (metrics["cider"]["score"] + metrics["spice"]["score"]) / 2)
        for audio, spider in metrics["spider"]["scores"].items():
            self.assertAlmostEqual(spider, (metrics["cider"]["scores"][audio]
                                           + metrics["spice"]["scores"][audio]) / 2)
        self.assertEqual(predictions[0]["file_name"], "truck.wav")


if __name__ == "__main__":
    unittest.main()
