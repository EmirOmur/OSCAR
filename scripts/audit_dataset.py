#!/usr/bin/env python
"""Dataset audit + leakage detection (spec section 11).

Ported from the notebook's ``sirstv2_leakage_audit.py`` (image indexing,
byte/pixel/perceptual-hash duplicate detection, filename-sequence heuristic)
and EXTENDED with annotation validation the original notebook never did:
missing/corrupt XML, invalid bboxes, zero/negative-area bboxes. See
migration_report.md for exactly which parts are ported vs. new.

Outputs (under ``--out``):
    dataset_audit.json   - per-sample audit summary + pass/fail verdict
    dataset_audit.csv    - flattened per-sample audit rows
    leakage_report.json  - cross-split duplicate/overlap summary
    split_hashes.json    - per-split image hashes + one combined hash per
                            split (used as CheckpointMetadata.dataset_split_hash)

``scripts/train.py`` refuses to start training unless ``dataset_audit.json``
exists and its ``"passed"`` field is ``true`` (spec: "Audit başarılı olmadan
training başlamasın"), unless ``--skip-audit-check`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline.logging_utils import setup_logger  # noqa: E402

logger = setup_logger("audit_dataset")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_ids(path: Path) -> list[str]:
    return Path(path).read_text(encoding="utf-8").split()


def index_images(root: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = defaultdict(list)
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out[p.stem].append(p)
    return out


def resolve(index: dict[str, list[Path]], sample_id: str) -> Path | None:
    found = index.get(sample_id, [])
    return sorted(found, key=lambda p: (len(str(p)), str(p)))[0] if found else None


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pixel_hash(path: Path) -> str:
    import cv2  # type: ignore

    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"Unreadable image: {path}")
    h = hashlib.sha256()
    h.update(str(im.shape).encode())
    h.update(str(im.dtype).encode())
    h.update(im.tobytes())
    return h.hexdigest()


def sequence_key(sample_id: str) -> str:
    key = re.sub(r"([_-])\d+$", "", sample_id)
    key = re.sub(r"\d+$", "", key)
    return key.rstrip("_-")


def validate_xml(xml_path: Path) -> dict:
    """New (not in the original notebook): annotation-level validation."""
    result = {
        "xml_valid": False,
        "bbox_count": 0,
        "invalid_bbox_count": 0,
        "zero_area_bbox_count": 0,
        "error": None,
    }
    try:
        tree = ET.parse(str(xml_path))
    except ET.ParseError as exc:
        result["error"] = f"corrupt_xml: {exc}"
        return result

    root = tree.getroot()
    boxes = root.findall(".//object/bndbox")
    result["bbox_count"] = len(boxes)
    for box in boxes:
        try:
            xmin = float(box.findtext("xmin"))
            ymin = float(box.findtext("ymin"))
            xmax = float(box.findtext("xmax"))
            ymax = float(box.findtext("ymax"))
        except (TypeError, ValueError):
            result["invalid_bbox_count"] += 1
            continue
        if xmax <= xmin or ymax <= ymin:
            result["invalid_bbox_count"] += 1
            continue
        area = (xmax - xmin) * (ymax - ymin)
        if area <= 0:
            result["zero_area_bbox_count"] += 1
    result["xml_valid"] = result["invalid_bbox_count"] == 0 and result["error"] is None
    return result


def write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        return
    fields = sorted({k for r in records for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--annotation-root", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument(
        "--on-error",
        choices=["skip", "fail"],
        default="skip",
        help="skip: log bad samples and continue (default). fail: exit(1) if any errors found.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_ids = {"train": read_ids(args.train), "val": read_ids(args.val), "test": read_ids(args.test)}
    image_index = index_images(args.image_root)

    per_sample_rows: list[dict] = []
    hash_rows: list[dict] = []
    errors: list[dict] = []

    for split, ids in split_ids.items():
        for sample_id in ids:
            row: dict = {"split": split, "id": sample_id}
            image_path = resolve(image_index, sample_id)
            xml_path = Path(args.annotation_root) / f"{sample_id}.xml"

            if image_path is None:
                row["error"] = "missing_image"
                errors.append({"split": split, "id": sample_id, "error": "missing_image"})
                per_sample_rows.append(row)
                continue

            if not xml_path.exists():
                row["error"] = "missing_annotation"
                errors.append(
                    {"split": split, "id": sample_id, "error": f"missing_annotation:{xml_path.name}"}
                )
                per_sample_rows.append(row)
                continue

            xml_info = validate_xml(xml_path)
            row.update(xml_info)
            if xml_info["error"] or xml_info["invalid_bbox_count"] > 0:
                errors.append(
                    {
                        "split": split,
                        "id": sample_id,
                        "error": xml_info["error"] or "invalid_bbox",
                    }
                )

            try:
                byte_sha256 = file_hash(image_path)
                px_hash = pixel_hash(image_path)
                row.update({"path": str(image_path), "byte_sha256": byte_sha256, "pixel_sha256": px_hash})
                hash_rows.append(
                    {
                        "split": split,
                        "id": sample_id,
                        "path": str(image_path),
                        "byte_sha256": byte_sha256,
                        "pixel_sha256": px_hash,
                        "sequence_key": sequence_key(sample_id),
                    }
                )
                try:
                    import imagehash  # type: ignore
                    from PIL import Image  # type: ignore

                    with Image.open(image_path) as im:
                        hash_rows[-1]["phash"] = str(imagehash.phash(im.convert("L")))
                except ImportError:
                    hash_rows[-1]["phash"] = None
            except Exception as exc:  # noqa: BLE001 - a bad image must not crash the audit
                row["error"] = f"unreadable_image: {exc!r}"
                errors.append({"split": split, "id": sample_id, "error": repr(exc)})

            per_sample_rows.append(row)

    # --- cross-split leakage (ported from sirstv2_leakage_audit.py) ---
    by_split: dict[str, list[dict]] = defaultdict(list)
    for row in hash_rows:
        by_split[row["split"]].append(row)

    exact_ids: list[dict] = []
    exact_bytes: list[dict] = []
    exact_pixels: list[dict] = []
    near_duplicates: list[dict] = []
    sequence_matches: list[dict] = []

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        for sample_id in set(split_ids[left]) & set(split_ids[right]):
            exact_ids.append({"left": left, "right": right, "id": sample_id})

        right_by_byte: dict[str, list[dict]] = defaultdict(list)
        right_by_pixel: dict[str, list[dict]] = defaultdict(list)
        right_by_seq: dict[str, list[dict]] = defaultdict(list)
        for row in by_split[right]:
            right_by_byte[row["byte_sha256"]].append(row)
            right_by_pixel[row["pixel_sha256"]].append(row)
            if row["sequence_key"]:
                right_by_seq[row["sequence_key"]].append(row)

        for left_row in by_split[left]:
            for match in right_by_byte.get(left_row["byte_sha256"], []):
                exact_bytes.append(
                    {
                        "split_a": left, "id_a": left_row["id"], "path_a": left_row["path"],
                        "split_b": right, "id_b": match["id"], "path_b": match["path"],
                    }
                )
            for match in right_by_pixel.get(left_row["pixel_sha256"], []):
                exact_pixels.append(
                    {
                        "split_a": left, "id_a": left_row["id"], "path_a": left_row["path"],
                        "split_b": right, "id_b": match["id"], "path_b": match["path"],
                    }
                )
            if left_row["sequence_key"] and left_row["sequence_key"] in right_by_seq:
                for match in right_by_seq[left_row["sequence_key"]]:
                    sequence_matches.append(
                        {
                            "sequence_key": left_row["sequence_key"],
                            "split_a": left, "id_a": left_row["id"],
                            "split_b": right, "id_b": match["id"],
                        }
                    )

            if left_row.get("phash") is not None:
                try:
                    import imagehash  # type: ignore

                    left_hash = imagehash.hex_to_hash(left_row["phash"])
                    for right_row in by_split[right]:
                        if right_row.get("phash") is None:
                            continue
                        distance = left_hash - imagehash.hex_to_hash(right_row["phash"])
                        if distance <= args.phash_threshold:
                            near_duplicates.append(
                                {
                                    "distance": int(distance),
                                    "split_a": left, "id_a": left_row["id"], "path_a": left_row["path"],
                                    "split_b": right, "id_b": right_row["id"], "path_b": right_row["path"],
                                }
                            )
                except ImportError:
                    pass

    near_duplicates.sort(key=lambda r: (r["distance"], r["id_a"], r["id_b"]))

    write_csv(out_dir / "dataset_audit.csv", per_sample_rows)
    write_csv(out_dir / "image_hashes.csv", hash_rows)
    write_csv(out_dir / "exact_id_overlap.csv", exact_ids)
    write_csv(out_dir / "exact_byte_duplicates.csv", exact_bytes)
    write_csv(out_dir / "exact_pixel_duplicates.csv", exact_pixels)
    write_csv(out_dir / "near_duplicates.csv", near_duplicates)
    write_csv(out_dir / "shared_sequence_heuristic.csv", sequence_matches)

    leakage_report = {
        "counts": {k: len(v) for k, v in split_ids.items()},
        "exact_id_overlap_count": len(exact_ids),
        "exact_byte_duplicate_count": len(exact_bytes),
        "exact_pixel_duplicate_count": len(exact_pixels),
        "near_duplicate_count": len(near_duplicates),
        "shared_sequence_heuristic_count": len(sequence_matches),
        "phash_threshold": args.phash_threshold,
        "leakage_free": (
            len(exact_ids) == 0 and len(exact_bytes) == 0 and len(exact_pixels) == 0
        ),
        "warning": "pHash and filename sequence keys are screening heuristics, not proof of leakage.",
    }
    (out_dir / "leakage_report.json").write_text(
        json.dumps(leakage_report, indent=2), encoding="utf-8"
    )

    split_hashes = {}
    for split, rows in by_split.items():
        combined = hashlib.sha256(
            "\n".join(sorted(f"{r['id']}:{r['byte_sha256']}" for r in rows)).encode()
        ).hexdigest()
        split_hashes[split] = {
            "combined_hash": combined,
            "sample_count": len(rows),
            "samples": {r["id"]: r["byte_sha256"] for r in rows},
        }
    (out_dir / "split_hashes.json").write_text(
        json.dumps(split_hashes, indent=2), encoding="utf-8"
    )

    passed = len(errors) == 0
    dataset_audit = {
        "passed": passed,
        "on_error_mode": args.on_error,
        "sample_error_count": len(errors),
        "sample_errors": errors,
        "leakage_free": leakage_report["leakage_free"],
        "counts": leakage_report["counts"],
    }
    (out_dir / "dataset_audit.json").write_text(
        json.dumps(dataset_audit, indent=2), encoding="utf-8"
    )

    logger.info(
        "Audit complete: %d samples, %d errors, leakage_free=%s, passed=%s",
        sum(leakage_report["counts"].values()),
        len(errors),
        leakage_report["leakage_free"],
        passed,
    )

    if args.on_error == "fail" and errors:
        logger.error("Failing fast: %d sample-level errors found.", len(errors))
        return 1
    if not leakage_report["leakage_free"]:
        logger.warning(
            "Exact leakage detected between splits (%d id / %d byte / %d pixel overlaps).",
            len(exact_ids), len(exact_bytes), len(exact_pixels),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
