#!/usr/bin/env python
"""Post-hoc diagnostics: confusion matrix, PR/F1, calibration, residuals,
geometry distributions, qualitative examples, and one HTML report.

Consolidated port of the notebook's post-hoc cells (89-95): predictions+XML
-> tables, IoU-based confusion matrix / precision-recall / F1 threshold
sweep, calibration + bounding-box residuals, dataset/target geometry
distributions, best/worst/false-positive/false-negative qualitative crops,
and a single self-contained ``index.html`` report. All of this is an
auxiliary diagnostic — the primary OSCAR metric remains mNoCoAP (computed by
``scripts/test.py``), and every figure/table produced here says so.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from oscar_pipeline.logging_utils import setup_logger  # noqa: E402
from oscar_pipeline.metrics import (  # noqa: E402
    IOU_THRESHOLD,
    best_f1_result,
    sweep_thresholds,
)
from oscar_pipeline.paths import ProjectPaths  # noqa: E402
from oscar_pipeline.predictions import (  # noqa: E402
    find_image_file,
    load_ground_truth_boxes,
    load_predictions,
    match_detections_to_gt,
)

logger = setup_logger("posthoc_analysis")


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def build_tables(
    predictions_path: Path, image_dir: Path, annotation_dir: Path, test_ids: list[str]
) -> dict[str, pd.DataFrame]:
    all_predictions = load_predictions(predictions_path)
    image_rows, gt_rows, detection_rows = [], [], []

    for image_index, (image_id, detections) in enumerate(zip(test_ids, all_predictions)):
        xml_path = annotation_dir / f"{image_id}.xml"
        gt_boxes = load_ground_truth_boxes(xml_path) if xml_path.exists() else []
        image_path = find_image_file(image_dir, image_id)

        for gt_index, (x1, y1, x2, y2) in enumerate(gt_boxes):
            gt_rows.append(
                {
                    "image_index": image_index, "image_id": image_id, "gt_index": gt_index,
                    "gt_x1": x1, "gt_y1": y1, "gt_x2": x2, "gt_y2": y2,
                    "gt_width": x2 - x1, "gt_height": y2 - y1, "gt_area": (x2 - x1) * (y2 - y1),
                    "gt_center_x": (x1 + x2) / 2, "gt_center_y": (y1 + y2) / 2,
                }
            )

        matches = match_detections_to_gt(detections, gt_boxes)
        for pred_index, match in enumerate(matches):
            x1, y1, x2, y2 = match["box"]
            row = {
                "image_index": image_index, "image_id": image_id, "prediction_index": pred_index,
                "class_id": match["class_id"], "score": match["score"],
                "pred_x1": x1, "pred_y1": y1, "pred_x2": x2, "pred_y2": y2,
                "pred_width": x2 - x1, "pred_height": y2 - y1, "pred_area": (x2 - x1) * (y2 - y1),
                "pred_center_x": (x1 + x2) / 2, "pred_center_y": (y1 + y2) / 2,
                "best_gt_index": match["gt_index"], "best_iou": match["iou"],
            }
            if match["gt_index"] is not None and gt_boxes:
                gx1, gy1, gx2, gy2 = gt_boxes[match["gt_index"]]
                row.update(
                    {
                        "gt_x1": gx1, "gt_y1": gy1, "gt_x2": gx2, "gt_y2": gy2,
                        "gt_width": gx2 - gx1, "gt_height": gy2 - gy1, "gt_area": (gx2 - gx1) * (gy2 - gy1),
                        "center_residual_x": row["pred_center_x"] - (gx1 + gx2) / 2,
                        "center_residual_y": row["pred_center_y"] - (gy1 + gy2) / 2,
                        "width_residual": row["pred_width"] - (gx2 - gx1),
                        "height_residual": row["pred_height"] - (gy2 - gy1),
                    }
                )
            detection_rows.append(row)

        image_rows.append(
            {
                "image_index": image_index, "image_id": image_id,
                "image_path": str(image_path) if image_path else None, "xml_path": str(xml_path),
                "gt_count": len(gt_boxes), "prediction_count": len(matches),
            }
        )

    return {
        "images": pd.DataFrame(image_rows),
        "ground_truth_boxes": pd.DataFrame(gt_rows),
        "detections": pd.DataFrame(detection_rows),
    }


def confusion_matrix_analysis(detections_df: pd.DataFrame, images_df: pd.DataFrame, figures_dir: Path) -> dict:
    detections_by_image: dict[str, list[dict]] = {}
    gt_counts_by_image: dict[str, int] = dict(zip(images_df.image_id, images_df.gt_count))
    for image_id, group in detections_df.groupby("image_id"):
        detections_by_image[image_id] = [
            {"score": r.score, "gt_index": None if pd.isna(r.best_gt_index) else int(r.best_gt_index), "iou": r.best_iou}
            for r in group.itertuples()
        ]
    for image_id in images_df.image_id:
        detections_by_image.setdefault(image_id, [])

    thresholds = np.linspace(0.01, 0.99, 99)
    sweep = sweep_thresholds(detections_by_image, gt_counts_by_image, thresholds, IOU_THRESHOLD)
    threshold_df = pd.DataFrame([r.as_dict() for r in sweep])
    best = best_f1_result(sweep)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(threshold_df.recall, threshold_df.precision)
    ax.scatter([best.recall], [best.precision], color="red", label=f"best F1={best.f1:.3f}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-Recall (auxiliary IoU analysis, not mNoCoAP)")
    ax.legend()
    save_figure(fig, figures_dir / "01_precision_recall_curve.png")
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(threshold_df.threshold, threshold_df.f1)
    ax.axvline(best.threshold, color="orange", linestyle="--")
    ax.set_xlabel("score threshold")
    ax.set_ylabel("F1")
    save_figure(fig, figures_dir / "02_f1_vs_threshold.png")
    plt.close(fig)

    fig, ax = plt.subplots()
    matrix = np.array([[best.tp, best.fn], [best.fp, best.tn]])
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Positive", "Negative"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Positive", "Negative"])
    ax.set_title(f"Confusion matrix @ threshold={best.threshold:.2f}, IoU={IOU_THRESHOLD}")
    save_figure(fig, figures_dir / "03_confusion_matrix.png")
    plt.close(fig)

    return {"threshold_df": threshold_df, "best": best}


def calibration_and_residuals(detections_df: pd.DataFrame, figures_dir: Path, tables_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if detections_df.empty:
        logger.warning("No detections to analyze for calibration/residuals.")
        return

    is_match = (detections_df.best_iou >= IOU_THRESHOLD).astype(int)
    bins = pd.cut(detections_df.score, bins=np.linspace(0, 1, 11), include_lowest=True)
    calibration = (
        pd.DataFrame({"score": detections_df.score, "is_match": is_match, "bin": bins})
        .groupby("bin")
        .agg(mean_score=("score", "mean"), empirical_precision=("is_match", "mean"), count=("is_match", "size"))
        .dropna()
    )
    calibration.to_csv(tables_dir / "calibration_table.csv")

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "--", label="Perfect calibration")
    ax.plot(calibration.mean_score, calibration.empirical_precision, marker="o", label="OSCAR")
    ax.set_xlabel("mean predicted score")
    ax.set_ylabel("empirical precision")
    ax.legend()
    save_figure(fig, figures_dir / "04_calibration_curve.png")
    plt.close(fig)

    matched = detections_df[detections_df.best_iou >= IOU_THRESHOLD].copy()
    if not matched.empty and "center_residual_x" in matched:
        matched["center_error"] = np.sqrt(matched.center_residual_x ** 2 + matched.center_residual_y ** 2)
        matched.to_csv(tables_dir / "matched_detection_residuals.csv", index=False)
        for column, filename in (
            ("center_error", "05_center_error_magnitude.png"),
            ("width_residual", "06_width_residual.png"),
            ("height_residual", "07_height_residual.png"),
        ):
            fig, ax = plt.subplots()
            ax.hist(matched[column].dropna(), bins=30)
            ax.set_xlabel(column)
            save_figure(fig, figures_dir / filename)
            plt.close(fig)


def geometry_distributions(gt_df: pd.DataFrame, figures_dir: Path, tables_dir: Path) -> None:
    if gt_df.empty:
        logger.warning("No ground-truth boxes for geometry distribution analysis.")
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt_df = gt_df.copy()
    gt_df["aspect_ratio"] = gt_df.gt_width / gt_df.gt_height.replace(0, np.nan)
    gt_df.to_csv(tables_dir / "ground_truth_geometry.csv", index=False)

    for column, filename in (
        ("gt_width", "08_width_hist.png"),
        ("gt_height", "09_height_hist.png"),
        ("gt_area", "10_area_hist.png"),
        ("aspect_ratio", "11_aspect_ratio_hist.png"),
    ):
        fig, ax = plt.subplots()
        ax.hist(gt_df[column].dropna(), bins=30)
        ax.set_xlabel(column)
        save_figure(fig, figures_dir / filename)
        plt.close(fig)


def qualitative_examples(
    detections_df: pd.DataFrame, images_df: pd.DataFrame, best_threshold: float, qualitative_dir: Path
) -> pd.DataFrame:
    from PIL import Image, ImageDraw

    qualitative_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    candidates = detections_df[detections_df.score >= best_threshold].drop_duplicates("image_id")

    groups = {
        "best": candidates.sort_values(["best_iou", "score"], ascending=False).head(4),
        "worst": candidates.sort_values(["best_iou", "score"], ascending=[True, False]).head(4),
        "false_positive": candidates[candidates.best_iou < IOU_THRESHOLD].sort_values("score", ascending=False).head(4),
    }

    for group_name, subset in groups.items():
        for rank, row in enumerate(subset.itertuples(), start=1):
            image_path = images_df.loc[images_df.image_id == row.image_id, "image_path"].iloc[0]
            if not image_path or not Path(image_path).exists():
                continue
            with Image.open(image_path) as im:
                im = im.convert("RGB")
                draw = ImageDraw.Draw(im)
                draw.rectangle([row.pred_x1, row.pred_y1, row.pred_x2, row.pred_y2], outline="red", width=2)
                out_path = qualitative_dir / f"{group_name}_{rank:02d}_{row.image_id}.png"
                im.save(out_path)
            rows.append(
                {"group": group_name, "rank": rank, "image_id": row.image_id, "score": row.score, "best_iou": row.best_iou, "path": str(out_path)}
            )
    return pd.DataFrame(rows)


def write_html_report(
    out_path: Path, model_summary: pd.DataFrame, dataset_summary: pd.DataFrame, figures_dir: Path, qualitative_dir: Path
) -> None:
    def image_grid(directory: Path, relative: str) -> str:
        if not directory.exists():
            return "<p>No figures.</p>"
        cards = []
        for image_path in sorted(directory.glob("*.png")):
            cards.append(
                f'<figure><img src="{relative}/{html.escape(image_path.name)}" style="max-width:100%">'
                f"<figcaption>{html.escape(image_path.stem)}</figcaption></figure>"
            )
        return f'<div class="grid">{"".join(cards)}</div>'

    body = f"""
<style>
body {{ font-family: Arial, sans-serif; margin: 2rem; }}
table {{ border-collapse: collapse; margin-bottom: 2rem; }}
td, th {{ border: 1px solid #ccc; padding: 4px 8px; }}
.note {{ background: #fff3cd; padding: 1rem; border-radius: 4px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 1rem; }}
figure {{ margin: 0; }}
</style>
<h1>OSCAR SIRST-V2 Post-hoc Analysis</h1>
<div class="note">The IoU-based confusion matrix and residual analyses are auxiliary
diagnostics. The primary OSCAR evaluation metric remains mNoCoAP (see scripts/test.py output).</div>
<h2>Model summary</h2>
{model_summary.to_html(index=False)}
<h2>Dataset summary</h2>
{dataset_summary.to_html(index=False)}
<h2>Figures</h2>
{image_grid(figures_dir, "figures")}
<h2>Qualitative examples</h2>
{image_grid(qualitative_dir, "qualitative")}
"""
    out_path.write_text(body, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="predictions.pkl from scripts/test.py")
    parser.add_argument("--test-split", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--annotation-dir", required=True)
    parser.add_argument("--run-name", default="final")
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    figures_dir = paths.visualization_dir / args.run_name / "figures"
    qualitative_dir = paths.visualization_dir / args.run_name / "qualitative"
    tables_dir = paths.report_dir / args.run_name / "posthoc"
    tables_dir.mkdir(parents=True, exist_ok=True)

    test_ids = Path(args.test_split).read_text(encoding="utf-8").split()
    tables = build_tables(Path(args.predictions), Path(args.image_dir), Path(args.annotation_dir), test_ids)
    for name, df in tables.items():
        df.to_csv(tables_dir / f"{name}.csv", index=False)

    cm_result = confusion_matrix_analysis(tables["detections"], tables["images"], figures_dir)
    calibration_and_residuals(tables["detections"], figures_dir, tables_dir)
    geometry_distributions(tables["ground_truth_boxes"], figures_dir, tables_dir)
    qualitative_df = qualitative_examples(
        tables["detections"], tables["images"], cm_result["best"].threshold, qualitative_dir
    )
    qualitative_df.to_csv(tables_dir / "qualitative_examples.csv", index=False)

    best = cm_result["best"]
    model_summary = pd.DataFrame(
        {
            "metric": ["Best score threshold", "Precision", "Recall", "F1", "True positives", "False positives", "False negatives"],
            "value": [best.threshold, best.precision, best.recall, best.f1, best.tp, best.fp, best.fn],
        }
    )
    dataset_summary = pd.DataFrame(
        {
            "metric": ["Test image count", "Ground-truth target count", "Raw prediction count"],
            "value": [len(tables["images"]), len(tables["ground_truth_boxes"]), len(tables["detections"])],
        }
    )
    model_summary.to_csv(tables_dir / "model_summary.csv", index=False)
    dataset_summary.to_csv(tables_dir / "dataset_summary.csv", index=False)

    write_html_report(
        paths.visualization_dir / args.run_name / "index.html", model_summary, dataset_summary, figures_dir, qualitative_dir
    )

    summary = {
        "figure_count": len(list(figures_dir.glob("*.png"))),
        "qualitative_count": len(qualitative_df),
        "table_count": len(list(tables_dir.glob("*.csv"))),
        "best_threshold": best.threshold,
        "precision": best.precision,
        "recall": best.recall,
        "f1": best.f1,
    }
    (tables_dir / "posthoc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Post-hoc analysis complete: %s", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
