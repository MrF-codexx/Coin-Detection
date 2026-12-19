"""Simple Coin Detection and Automatic Counting on regression_sample.csv."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

# ==============================================================================
# 1. Configuration & Filtering Thresholds
# ==============================================================================
TARGET_WIDTH = 800
MIN_AREA_PX2 = 1350.0
MAX_AREA_PX2 = 25000.0
MIN_CIRCULARITY = 0.74
BR_COIN_DIAMETERS_MM = {"10c": 20.0, "5c": 22.0, "50c": 23.0, "25c": 25.0, "R$1": 27.0}


# ==============================================================================
# REQUIREMENT 1: Standardize image scale (and optional physical reference object)
# ==============================================================================
def standardize_scale(image: np.ndarray, target_width: int = TARGET_WIDTH) -> tuple[np.ndarray, float]:
    """Resize image to a fixed width while preserving its aspect ratio."""
    h, w = image.shape[:2]
    scale = target_width / float(w)
    resized = cv2.resize(image, (target_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return resized, scale


def detect_coins(
    image: np.ndarray,
    target_width: int = TARGET_WIDTH,
    ref_diameter_mm: float | None = None,
) -> tuple[np.ndarray, list[dict], float | None]:
    """Detect coins, filter false positives, count them, and estimate radius/area."""
    std_img, _ = standardize_scale(image, target_width=target_width)

    # ==========================================================================
    # REQUIREMENT 2: Smoothing, thresholding, and Hough Circle Transform
    # ==========================================================================
    gray = cv2.cvtColor(std_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 6)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ==========================================================================
    # REQUIREMENT 3: Remove false positives with area and circularity rules
    # ==========================================================================
    coins: list[dict] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if area < MIN_AREA_PX2 or area > MAX_AREA_PX2 or perimeter <= 0:
            continue

        circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
        if circularity < MIN_CIRCULARITY:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        coins.append({"x": float(cx), "y": float(cy), "radius_px": float(radius), "area_px2": float(area)})

    # REQUIREMENT 2 (continued): Catch missed coins using Hough Circle Transform
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=45, param1=100, param2=34, minRadius=24, maxRadius=80)
    if circles is not None:
        for x, y, r in circles[0]:
            if all(math.hypot(x - c["x"], y - c["y"]) >= max(r, c["radius_px"]) * 0.85 for c in coins):
                coins.append({"x": float(x), "y": float(y), "radius_px": float(r), "area_px2": math.pi * float(r) ** 2})

    # ==========================================================================
    # REQUIREMENT 1 (cont.), 4 & 5: Calibration, Count, Radius/Area & Denomination
    # ==========================================================================
    coins.sort(key=lambda c: (c["y"], c["x"]))
    mm_per_px = (ref_diameter_mm / (2.0 * max(c["radius_px"] for c in coins))) if (coins and ref_diameter_mm) else None

    for idx, coin in enumerate(coins, start=1):
        coin["id"] = idx
        r_mm = coin["radius_px"] * mm_per_px if mm_per_px else None
        coin["radius_mm"] = round(r_mm, 2) if r_mm is not None else None
        coin["area_mm2"] = round(math.pi * r_mm * r_mm, 2) if r_mm is not None else None
        coin["denomination"] = min(BR_COIN_DIAMETERS_MM, key=lambda k: abs(BR_COIN_DIAMETERS_MM[k] - 2.0 * r_mm)) if r_mm is not None else None

    return std_img, coins, mm_per_px


# ==============================================================================
# Save Output Pictures with Coin Count, Circles, and Estimated Size
# ==============================================================================
def run(csv_path: Path, output_dir: Path, limit: int | None = None, ref_diameter_mm: float | None = None) -> None:
    """Process input images from regression_sample.csv and save annotated output pictures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:limit]

    saved = 0
    for row in rows:
        image = cv2.imread(row["image_path"])
        if image is None:
            continue

        std_img, coins, _ = detect_coins(image, ref_diameter_mm=ref_diameter_mm)
        for c in coins:
            center, r = (int(round(c["x"])), int(round(c["y"]))), int(round(c["radius_px"]))
            cv2.circle(std_img, center, r, (0, 220, 0), 2)
            if c["radius_mm"] is not None:
                label = f"#{c['id']} {c['denomination']} r={c['radius_mm']:.1f}mm A={c['area_mm2']:.0f}mm2"
            else:
                label = f"#{c['id']} r={c['radius_px']:.0f}px A={c['area_px2']:.0f}px2"
            cv2.putText(std_img, label, (max(5, center[0] - r), max(20, center[1] - r - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 40, 0), 1)

        cv2.putText(std_img, f"Total Coins: {len(coins)}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imwrite(str(output_dir / row["filename"]), std_img)
        saved += 1

    print(f"Saved {saved} annotated images to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coin detector for regression_sample.csv.")
    parser.add_argument("--csv", type=Path, default=Path("dataset_csv/regression_sample.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Output_Images"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ref-diameter-mm", type=float, default=None)
    args = parser.parse_args()
    run(args.csv, args.output_dir, args.limit, args.ref_diameter_mm)
