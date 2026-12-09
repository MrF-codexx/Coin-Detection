import os
import cv2

# Input and output folders
input_folder = "Input_Images"
output_folder = "Output_Images"
os.makedirs(output_folder, exist_ok=True)

# Process every image
for filename in os.listdir(input_folder):
    
    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)

    if image is None:
        continue

    # 1. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Reduce noise
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    # 3. Detect coins using Hough Circle Transform
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=30,
        param1=100,
        param2=30,
        minRadius=25,
        maxRadius=80
    )

    # 4. Count and highlight detected coins
    coin_count = 0
    
    if circles is not None:

        circles = circles[0].astype(int)

        coin_count = len(circles)

        for x, y, radius in circles:

            # Highlight each coin
            cv2.circle(
                image,
                (x, y),
                radius,
                (0, 255, 0),
                3
            )

    # 5. Display total number of coins
    cv2.putText(
        image,
        f"Total Coins: {coin_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # 6. Save processed image
    output_path = os.path.join(output_folder, filename)

    cv2.imwrite(output_path, image)

    print(f"{filename}: {coin_count} coins detected")

print("All images processed successfully!")