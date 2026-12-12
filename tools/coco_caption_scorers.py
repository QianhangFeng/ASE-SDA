"""COCO caption scorers with portable Java process and resource handling."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np

from tools.setup_caption_evaluation import (
    CORENLP_JARS, SETUP_COMMAND, bundled_java, coco_package, evaluation_home,
    is_bundled_java_version, java_version, matches_digest, wheel_caption_assets,
)


@dataclass(frozen=True)
class EvaluationResources:
    java: str
    tokenizer: Path
    meteor: Path
    paraphrase_table: Path
    spice: Path


@lru_cache(maxsize=2)
def verify_evaluation_environment(*, system_java=False):
    """Fail before training if a full scoring run cannot find its dependencies."""
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.tokenizer.ptbtokenizer import PUNCTUATIONS
    except ImportError as error:
        raise RuntimeError(
            "COCO caption scorers are unavailable. Run uv sync --locked."
        ) from error

    home = evaluation_home()
    explicit_java = os.environ.get("ASE_SDA_JAVA") or os.environ.get("SPICE_JAVA")
    bundled = False
    try:
        if explicit_java:
            java = shutil.which(explicit_java)
        elif not system_java and bundled_java(home).is_file():
            java = str(bundled_java(home))
            bundled = True
        else:
            java = shutil.which("java")
    except OSError as error:
        raise RuntimeError(
            f"Cannot access the Java runtime: {error}. Check permissions or set ASE_SDA_JAVA "
            "to the Java 11 executable."
        ) from error
    if not java:
        raise RuntimeError(
            f"Java 8-14 was not found for caption scoring. Run {SETUP_COMMAND} "
            "or set ASE_SDA_JAVA to the Java 11 executable."
        )
    java = str(Path(java).resolve())
    version = java_version(java)
    if bundled and not is_bundled_java_version(version):
        raise RuntimeError(f"Unexpected bundled Java build at {java}. Run {SETUP_COMMAND} to repair it.")
    major = re.search(r'version\s+"(?:1\.)?(\d+)', version)
    if major is None or not 8 <= int(major.group(1)) <= 14:
        raise RuntimeError(
            f"SPICE needs Java 8-14 for Nashorn, but {java} reports "
            f"{version.splitlines()[:1]}. "
            f"Run {SETUP_COMMAND} or select Java 11 with ASE_SDA_JAVA."
        )

    coco = coco_package()
    spice = home / "spice" / "spice-1.0.jar"
    resources = EvaluationResources(
        java=java,
        tokenizer=coco / "tokenizer" / "stanford-corenlp-3.4.1.jar",
        meteor=coco / "meteor" / "meteor-1.5.jar",
        paraphrase_table=coco / "meteor" / "data" / "paraphrase-en.gz",
        spice=spice,
    )
    needed = {
        (home if relative.startswith("spice/") else coco) / relative: (checksum, "sha256")
        for relative, checksum in wheel_caption_assets().items()
    }
    needed.update({
        spice.parent / "lib" / jar: (checksum, "sha1")
        for jar, checksum in CORENLP_JARS.items()
    })
    problems = []
    for path, (checksum, algorithm) in needed.items():
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif not matches_digest(path, checksum, algorithm):
            problems.append(f"checksum mismatch: {path}")
    if problems:
        raise RuntimeError(
            f"Invalid caption scoring resources: {'; '.join(problems)}. Run {SETUP_COMMAND}. "
            "If a wheel file is affected, run uv sync --locked --reinstall-package pycocoevalcap."
        )
    return resources


def _run_java(command, metric, *, input_text=None):
    try:
        return subprocess.run(
            command, input=input_text, check=True, capture_output=True, encoding="utf-8",
        ).stdout
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or f"Java exited with status {error.returncode}"
        raise RuntimeError(f"{metric} could not run: {detail}\nSee SETUP.md for evaluation setup.") from error
    except OSError as error:
        raise RuntimeError(f"{metric} could not start Java. See SETUP.md for evaluation setup.") from error


def _tokenize(captions, resources):
    from pycocoevalcap.tokenizer.ptbtokenizer import PUNCTUATIONS

    captions_flat = [caption.replace("\n", " ").replace("\r", " ")
                     for entries in captions.values() for caption in entries]
    command = [
        resources.java, "-Dfile.encoding=UTF-8", "-cp", str(resources.tokenizer),
        "edu.stanford.nlp.process.PTBTokenizer", "-preserveLines", "-lowerCase",
    ]
    # The delimiter after the final input also preserves an empty last caption.
    tokens = _run_java(command, "PTB tokenizer", input_text="\n".join(captions_flat) + "\n")
    lines = tokens.split("\n")
    if len(lines) not in (len(captions_flat), len(captions_flat) + 1):
        raise RuntimeError("PTB tokenizer returned a different number of captions than it received.")

    lines = iter(lines)
    return {
        key: [" ".join(word for word in next(lines).rstrip().split(" ") if word not in PUNCTUATIONS)
              for _ in entries]
        for key, entries in captions.items()
    }


def _meteor_scores(references, predictions, resources):
    command = [
        resources.java, "-Dfile.encoding=UTF-8", "-Xmx2G", "-jar", str(resources.meteor),
        "-", "-", "-stdio", "-l", "en", "-norm", "-a", str(resources.paraphrase_table),
    ]
    with TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(
                command, cwd=resources.meteor.parent, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=stderr, encoding="utf-8",
            )
        except OSError as error:
            raise RuntimeError("METEOR could not start Java. See SETUP.md for evaluation setup.") from error

        try:
            statistics = []
            for key, refs in references.items():
                hypothesis = predictions[key][0].replace("|||", "").replace("  ", " ")
                process.stdin.write(" ||| ".join(["SCORE", *refs, hypothesis]) + "\n")
                process.stdin.flush()
                statistic = process.stdout.readline().strip()
                if not statistic:
                    raise ValueError("METEOR did not return alignment statistics.")
                statistics.append(statistic)
            process.stdin.write(" ||| ".join(["EVAL", *statistics]) + "\n")
            process.stdin.flush()
            scores = [float(process.stdout.readline()) for _ in statistics]
            score = float(process.stdout.readline())
        except (OSError, ValueError) as error:
            stderr.seek(0)
            detail = stderr.read().decode("utf-8", errors="replace").strip() or str(error)
            raise RuntimeError(f"METEOR scoring failed: {detail}\nSee SETUP.md for evaluation setup.") from error
        finally:
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
    return score, scores


def _spice_scores(references, predictions, resources):
    # The JAR protocol uses image_id for audio captions as well. Omit -cache:
    # SPICE 1.0's bundled native LMDB library is not portable to all platforms.
    records = [
        {"image_id": key, "test": predictions[key][0], "refs": refs}
        for key, refs in references.items()
    ]
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "input.json"
        target = Path(temporary) / "metrics.json"
        source.write_text(json.dumps(records), encoding="utf-8")
        _run_java(
            [resources.java, "-Dfile.encoding=UTF-8", "-Xmx8G", "-jar", str(resources.spice),
             str(source), "-out", str(target), "-subset", "-silent"],
            "SPICE",
        )
        results = json.loads(target.read_text(encoding="utf-8"))

    by_id = {record["image_id"]: record["scores"] for record in results}
    scores = [
        {
            category: {name: math.nan if value is None else float(value) for name, value in values.items()}
            for category, values in by_id[key].items()
        }
        for key in references
    ]
    return np.mean([score["All"]["f"] for score in scores]), scores


def score_captions(predictions, references, ids):
    """Use the original COCO algorithms and the CIDEr/SPICE mean for SPIDEr."""
    resources = verify_evaluation_environment()
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    ground_truths = _tokenize(dict(zip(ids, references)), resources)
    hypotheses = _tokenize({key: [caption] for key, caption in zip(ids, predictions)}, resources)
    metrics = {}
    per_file_metrics = {key: {"audio_id": key} for key in ids}

    def save(metric, score, scores):
        number = float(score)
        if not math.isfinite(number):
            raise RuntimeError(f"COCO caption scoring produced a non-finite {metric} score.")
        metrics[metric] = number
        for key, sample_score in zip(ids, scores):
            per_file_metrics[key][metric] = sample_score if metric == "SPICE" else float(sample_score)

    bleu, bleu_items = Bleu(4).compute_score(ground_truths, hypotheses)
    for n, (score, items) in enumerate(zip(bleu, bleu_items), start=1):
        save(f"Bleu_{n}", score, items)
    save("METEOR", *_meteor_scores(ground_truths, hypotheses, resources))
    save("ROUGE_L", *Rouge().compute_score(ground_truths, hypotheses))
    save("CIDEr", *Cider().compute_score(ground_truths, hypotheses))
    save("SPICE", *_spice_scores(ground_truths, hypotheses, resources))
    save(
        "SPIDEr",
        (metrics["CIDEr"] + metrics["SPICE"]) / 2,
        [(item["CIDEr"] + float(item["SPICE"]["All"]["f"])) / 2 for item in per_file_metrics.values()],
    )
    return metrics, per_file_metrics
