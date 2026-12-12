import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval_metrics import evaluate_metrics, verify_evaluation_environment
from tools import setup_caption_evaluation as setup
from tools.resource_download import file_digest


def clear_java_overrides():
    return patch.dict(os.environ, {"ASE_SDA_JAVA": "", "SPICE_JAVA": ""})


class CaptionMetricTests(unittest.TestCase):
    def test_missing_java_reports_actionable_error(self):
        with (TemporaryDirectory() as temporary,
              clear_java_overrides(),
              patch("tools.coco_caption_scorers.evaluation_home", return_value=Path(temporary)),
              patch.object(setup.shutil, "which", return_value="system-java") as which):
            verify_evaluation_environment.cache_clear()
            try:
                with self.assertRaisesRegex(RuntimeError, r"Missing Java executable: .*setup_caption_evaluation"):
                    verify_evaluation_environment()
            finally:
                verify_evaluation_environment.cache_clear()
            which.assert_not_called()

    def test_inaccessible_bundled_java_is_not_replaced(self):
        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            java = setup.bundled_java(home)
            java.parent.mkdir(parents=True)
            java.write_bytes(b"existing launcher")
            with (patch.object(setup.subprocess, "run", side_effect=PermissionError("denied")),
                  patch.object(setup, "download_verified") as download):
                with self.assertRaisesRegex(RuntimeError, r"Cannot access or execute Java.*Restore read and execute"):
                    setup.install_java(home, home / "work")
            download.assert_not_called()
            self.assertEqual(java.read_bytes(), b"existing launcher")

    def test_valid_bundled_java_is_discovered_and_reused(self):
        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            java = setup.bundled_java(home)
            java.parent.mkdir(parents=True)
            java.touch()
            version = f'openjdk version "{setup.TEMURIN_VERSION}"\n(build {setup.TEMURIN_VERSION}+{setup.TEMURIN_BUILD})'
            modules = f"java.base@{setup.TEMURIN_VERSION}\njdk.scripting.nashorn@{setup.TEMURIN_VERSION}\n"
            with (clear_java_overrides(),
                  patch.object(setup, "java_probe", side_effect=[version, modules, version, modules]),
                  patch.object(setup, "download_verified") as download):
                self.assertEqual(setup.find_java(home, override=None), str(java.resolve()))
                setup.install_java(home, home / "work")
            download.assert_not_called()

    def test_explicit_java_needs_nashorn_on_modular_jres(self):
        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            java = home / "elsewhere" / setup.bundled_java(home).name
            java.parent.mkdir()
            java.touch()
            with (patch.dict(os.environ, {"ASE_SDA_JAVA": str(java)}),
                  patch.object(setup.shutil, "which") as which,
                  patch.object(setup, "java_probe", side_effect=['openjdk version "11.0.29"', "java.base@11.0.29"])):
                with self.assertRaisesRegex(RuntimeError, r"does not include the Nashorn module"):
                    setup.find_java(home, override=setup.explicit_java())
            which.assert_not_called()

    def test_verification_cache_respects_resource_and_java_overrides(self):
        with (TemporaryDirectory() as temporary,
              patch.dict(os.environ, {"ASE_SDA_EVALUATION_HOME": temporary, "ASE_SDA_JAVA": "first-java"}),
              patch("tools.coco_caption_scorers.wheel_caption_assets", return_value={}),
              patch("tools.coco_caption_scorers.CORENLP_JARS", {}),
              patch("tools.coco_caption_scorers.find_java", side_effect=["first", "second", "third"]) as probe):
            verify_evaluation_environment.cache_clear()
            try:
                initial = verify_evaluation_environment()
                self.assertIs(verify_evaluation_environment(), initial)
                os.environ["ASE_SDA_JAVA"] = "second-java"
                second = verify_evaluation_environment()
                self.assertEqual(second.java, "second")
                os.environ["ASE_SDA_EVALUATION_HOME"] = str(Path(temporary) / "alternative")
                third = verify_evaluation_environment()
                self.assertEqual(third.java, "third")
                self.assertNotEqual(third.spice, second.spice)
            finally:
                verify_evaluation_environment.cache_clear()
            self.assertEqual(probe.call_count, 3)

    def test_spice_repairs_reuse_valid_jars_and_stop_on_denied_access(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            home, coco = root / "managed", root / "wheel"
            source, spice = (directory / "spice/spice-1.0.jar" for directory in (coco, home))
            core = home / "spice/lib/stanford-corenlp.jar"
            for path in (source, spice, core):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"original bytes")
            with (patch.object(setup, "coco_package", return_value=coco),
                  patch.object(setup, "wheel_caption_assets", return_value={"spice/spice-1.0.jar": file_digest(source)}),
                  patch.object(setup, "CORENLP_JARS", {core.name: file_digest(core, "sha1")})):
                self.assertEqual(setup.spice_repairs(home), ([], []))
                spice.write_bytes(b"corrupt copy")
                copies, downloads = setup.spice_repairs(home)
                self.assertEqual((copies, downloads), ([(source, spice)], []))

                def deny_core(path, algorithm):
                    if path == core:
                        raise PermissionError("denied")
                    return file_digest(path, algorithm)

                with patch.object(setup, "file_digest", side_effect=deny_core):
                    with self.assertRaisesRegex(RuntimeError, r"inaccessible: .*stanford-corenlp.jar.*Restore file access"):
                        setup.spice_repairs(home)
            self.assertEqual(spice.read_bytes(), b"corrupt copy")
            work = root / "work"
            work.mkdir()
            with patch.object(setup, "download_verified") as download:
                setup.install_spice(work, copies, downloads)
            download.assert_not_called()
            self.assertEqual(spice.read_bytes(), source.read_bytes())
            self.assertEqual(core.read_bytes(), b"original bytes")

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
