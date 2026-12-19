
import csv
import cv2
import math
from pathlib import Path

# Configuration
TARGET_WIDTH = 800
MIN_AREA = 1350
MAX_AREA = 25000
MIN_CIRCULARITY = 0.74

COIN_DIAMETERS = {
    "10c": 20.0,
    "5c": 22.0,
    "50c": 23.0,
    "25c": 25.0,
    "R$1": 27.0
}


def detect_coins(image, ref_diameter_mm=None):
    # 1. Standardize image size
    h, w = image.shape[:2]
    scale = TARGET_WIDTH / w
    image = cv2.resize(image, (TARGET_WIDTH, round(h * scale)))

    # 2. Preprocessing
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 35, 6
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    # 3. Contour detection and filtering
    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    coins = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)

        if not (MIN_AREA <= area <= MAX_AREA) or perimeter == 0:
            continue

        circularity = 4 * math.pi * area / (perimeter ** 2)

        if circularity < MIN_CIRCULARITY:
            continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)

        coins.append({
            "x": x, "y": y,
            "radius": radius,
            "area": area
        })

    # 4. Hough Circle Transform: find additional coins
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=45,
        param1=100, param2=34,
        minRadius=24, maxRadius=80
    )

    if circles is not None:
        for x, y, r in circles[0]:
            duplicate = any(
                math.hypot(x - c["x"], y - c["y"])
                < max(r, c["radius"]) * 0.85
                for c in coins
            )

            if not duplicate:
                coins.append({
                    "x": x, "y": y,
                    "radius": r,
                    "area": math.pi * r ** 2
                })

    # 5. Sort coins and calculate measurements
    coins.sort(key=lambda c: (c["y"], c["x"]))

    mm_per_px = None
    if coins and ref_diameter_mm is not None:
        largest_radius = max(c["radius"] for c in coins)
        mm_per_px = ref_diameter_mm / (2 * largest_radius)

    for i, coin in enumerate(coins, 1):
        coin["id"] = i
        coin["radius_mm"] = None
        coin["area_mm2"] = None
        coin["denomination"] = None

        if mm_per_px is not None:
            radius_mm = coin["radius"] * mm_per_px
            diameter_mm = 2 * radius_mm

            coin["radius_mm"] = round(radius_mm, 2)
            coin["area_mm2"] = round(math.pi * radius_mm ** 2, 2)

            coin["denomination"] = min(
                COIN_DIAMETERS,
                key=lambda name: abs(COIN_DIAMETERS[name] - diameter_mm)
            )

    return image, coins


def run(csv_path, output_dir, limit=None, ref_diameter_mm=None):
    output_dir.mkdir(parents=True, exist_ok=True)

    with csv_path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if limit is not None:
        rows = rows[:limit]

    saved = 0

    for row in rows:
        image = cv2.imread(row["image_path"])

        if image is None:
            print(f"Could not read: {row['image_path']}")
            continue

        image, coins = detect_coins(image, ref_diameter_mm)

        for coin in coins:
            center = (round(coin["x"]), round(coin["y"]))
            radius = round(coin["radius"])

            cv2.circle(image, center, radius, (0, 220, 0), 2)

            if coin["radius_mm"] is not None:
                label = (
                    f"#{coin['id']} {coin['denomination']} "
                    f"r={coin['radius_mm']}mm "
                    f"A={coin['area_mm2']}mm2"
                )
            else:
                label = (
                    f"#{coin['id']} "
                    f"r={radius}px A={coin['area']:.0f}px2"
                )

            cv2.putText(
                image, label,
                (max(5, center[0] - radius), max(20, center[1] - radius - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (255, 40, 0), 1
            )

        cv2.putText(
            image, f"Total Coins: {len(coins)}",
            (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 0, 255), 2
        )

        output_path = output_dir / row["filename"]

        if cv2.imwrite(str(output_path), image):
            saved += 1

    print(f"Saved {saved} annotated images to {output_dir}")


if __name__ == "__main__":
    run(
        Path("dataset_csv/regression_sample.csv"),
        Path("OutputV2_Images"),
        limit=None,
        ref_diameter_mm=None
    )
