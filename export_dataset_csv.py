"""Export the regression_sample subset of br-coins into a single CSV file."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image

COIN_LABELS = {"5", "10", "25", "50", "100"}


def _parse_total_value(filename: str) -> int | None:
    prefix = Path(filename).stem.split("_", 1)[0]
    return int(prefix) if prefix.isdigit() else None


def export_regression_sample_csv(root_dir: Path, output_csv: Path) -> None:
    sample_dir = root_dir / "archive" / "regression_sample" / "regression_sample"
    ann_dir = root_dir / "archive" / "COCO_labelme_regression" / "regression"

    if not sample_dir.is_dir():
        raise FileNotFoundError(f"Regression sample directory not found: {sample_dir}")

    image_files = sorted(
        p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    rows: list[dict[str, Any]] = []
    for index, img_path in enumerate(image_files, start=1):
        width: int | None = None
        height: int | None = None
        coin_labels: list[str] = []
        has_finger: bool | str = ""
        ann_rel_path = ""

        json_path = ann_dir / f"{img_path.stem}.json"
        if json_path.is_file():
            ann_rel_path = json_path.relative_to(root_dir).as_posix()
            with json_path.open("r", encoding="utf-8") as f:
                ann_data = json.load(f)
            width = ann_data.get("imageWidth")
            height = ann_data.get("imageHeight")
            has_finger = False
            for shape in ann_data.get("shapes", []):
                label = str(shape.get("label", ""))
                if label in COIN_LABELS:
                    coin_labels.append(label)
                elif label == "finger":
                    has_finger = True

        if width is None or height is None:
            with Image.open(img_path) as im:
                width, height = im.size

        rows.append(
            {
                "image_number": index,
                "filename": img_path.name,
                "image_path": img_path.relative_to(root_dir).as_posix(),
                "width": width,
                "height": height,
                "total_value_centavos": _parse_total_value(img_path.name),
                "coin_count": len(coin_labels) if ann_rel_path else "",
                "coin_labels": ";".join(coin_labels),
                "has_finger": has_finger,
                "annotation_path": ann_rel_path,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_number",
        "filename",
        "image_path",
        "width",
        "height",
        "total_value_centavos",
        "coin_count",
        "coin_labels",
        "has_finger",
        "annotation_path",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} regression_sample images to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export regression_sample images to CSV.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Workspace root containing archive/")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset_csv/regression_sample.csv"),
        help="Output CSV file path",
    )
    args = parser.parse_args()
    export_regression_sample_csv(args.root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
