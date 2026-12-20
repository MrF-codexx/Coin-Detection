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
DEFAULT_MM_PER_PX = 0.23


def standardize_scale(image: np.ndarray, target_width: int = TARGET_WIDTH) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = target_width / float(w)
    resized = cv2.resize(image, (target_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return resized, scale


def classify_coin(hsv: np.ndarray, coin: dict, d_mm: float) -> str:
    x, y, rad = int(round(coin["x"])), int(round(coin["y"])), max(2, int(round(coin["radius_px"])))
    m_in = np.zeros(hsv.shape[:2], np.uint8)
    m_out = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(m_in, (x, y), max(1, int(rad * 0.5)), 255, -1)
    cv2.circle(m_out, (x, y), max(1, int(rad * 0.9)), 255, -1)
    cv2.circle(m_out, (x, y), max(1, int(rad * 0.6)), 0, -1)

    in_px = hsv[(m_in == 255) & (hsv[:, :, 2] > 15)]
    out_px = hsv[(m_out == 255) & (hsv[:, :, 2] > 15)]
    if len(in_px) == 0 or len(out_px) == 0:
        return min(BR_COIN_DIAMETERS_MM, key=lambda k: abs(BR_COIN_DIAMETERS_MM[k] - d_mm))

    s_in, s_out = float(np.median(in_px[:, 1])), float(np.median(out_px[:, 1]))
    h_med = float(np.median(np.concatenate([in_px[:, 0], out_px[:, 0]])))

    if d_mm >= 25.8 or (d_mm >= 24.5 and s_out - s_in > 40):
        return "R$1"
    if s_in < 80 and s_out < 80:
        return "50c"
    if h_med <= 13:
        return "5c"
    return "10c" if abs(d_mm - 20.0) <= abs(d_mm - 25.0) else "25c"


def detect_coins(
    image: np.ndarray,
    target_width: int = TARGET_WIDTH,
    ref_diameter_mm: float | None = None,
) -> tuple[np.ndarray, list[dict], float]:
    std_img, _ = standardize_scale(image, target_width=target_width)
    gray = cv2.cvtColor(std_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 6)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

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

    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=45, param1=100, param2=34, minRadius=24, maxRadius=80)
    if circles is not None:
        for x, y, r in circles[0]:
            if all(math.hypot(x - c["x"], y - c["y"]) >= max(r, c["radius_px"]) * 0.85 for c in coins):
                coins.append({"x": float(x), "y": float(y), "radius_px": float(r), "area_px2": math.pi * float(r) ** 2})

    coins.sort(key=lambda c: (c["y"], c["x"]))
    mm_per_px = (ref_diameter_mm / (2.0 * max(c["radius_px"] for c in coins))) if (coins and ref_diameter_mm) else DEFAULT_MM_PER_PX
    hsv = cv2.cvtColor(std_img, cv2.COLOR_BGR2HSV)

    for coin in coins:
        r_mm = coin["radius_px"] * mm_per_px
        coin["radius_mm"] = round(r_mm, 2)
        coin["area_mm2"] = round(math.pi * r_mm * r_mm, 2)
        coin["denomination"] = classify_coin(hsv, coin, 2.0 * r_mm)

    return std_img, coins, mm_per_px


def run(csv_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    saved = 0
    exact_count = 0
    for row in rows:
        image = cv2.imread(row["image_path"])
        if image is None:
            continue

        std_img, coins, _ = detect_coins(image)
        exact_count += int(len(coins) == int(row["coin_count"]))
        for c in coins:
            center, r = (int(round(c["x"])), int(round(c["y"]))), int(round(c["radius_px"]))
            cv2.circle(std_img, center, r, (0, 220, 0), 2)
            label = f"{c['denomination']} r = {c['radius_mm']:.1f}mm A = {c['area_mm2']:.0f}mm2"
            cv2.putText(std_img, label, (max(5, center[0] - r), max(20, center[1] - r - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 40, 0), 1)

        cv2.putText(std_img, f"Total Coins: {len(coins)}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imwrite(str(output_dir / row["filename"]), std_img)
        saved += 1

    print(f"Saved {saved} annotated images to {output_dir}")
    if saved:
        print(f"Count Accuracy: {exact_count}/{saved} ({100 * exact_count / saved:.1f}%)")


run(Path("dataset_csv/regression_sample.csv"), Path("OutputV2_Images"))
