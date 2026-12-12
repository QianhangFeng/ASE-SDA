"""Optional FENSE extension of the project's standard COCO caption scoring."""

from eval_metrics import (
    check_and_read_csv,
    combine_single_and_per_file_metrics,
    evaluate_metrics,
    evaluate_metrics_from_files,
    evaluate_metrics_from_lists,
    reformat_to_coco,
    write_json,
)

__all__ = ["evaluate_metrics", "new_evaluate_metrics"]


def new_evaluate_metrics(
    prediction_file, reference_file, nb_reference_captions=5, batch_size=32, device="cuda"
):
    """Add FENSE and the fluency-penalized SPIDEr variant for optional analysis."""
    try:
        from fense.evaluator import Evaluator
    except ImportError as error:
        raise RuntimeError(
            "FENSE is an optional research extension; use eval_metrics.evaluate_metrics "
            "for the supported COCO metrics, or see SETUP.md for the optional FENSE source."
        ) from error

    predictions = check_and_read_csv(prediction_file)
    references = check_and_read_csv(reference_file)
    metrics = evaluate_metrics(predictions, references, nb_reference_captions)
    references_by_file = {row["file_name"]: row for row in references}
    evaluator = Evaluator(device=device, batch_size=batch_size)
    fense_scores = []
    penalized = {}
    for row in sorted(predictions, key=lambda row: row["file_name"]):
        filename = row["file_name"]
        caption_references = [references_by_file[filename][f"caption_{i}"]
                              for i in range(1, nb_reference_captions + 1)]
        score, error_probability, _ = evaluator.sentence_score(
            row["caption_predicted"], caption_references, return_error_prob=True,
        )
        has_error = error_probability > evaluator.error_threshold
        fense_scores.append(float(score))
        spider = metrics["spider"]["scores"][filename]
        penalized[filename] = spider - 0.9 * has_error * spider

    metrics["spider_fl"] = {"score": sum(penalized.values()) / len(penalized), "scores": penalized}
    metrics["fense"] = {"score": sum(fense_scores) / len(fense_scores), "scores": fense_scores}
    return metrics
