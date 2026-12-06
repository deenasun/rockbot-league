"""Click on an image to read its HSV colors and get a suggested range for config/field.local.yaml.

Usage: python scripts/ball_hsv.py path/to/frame.png

Click several spots on the ball (lit side, shadowed side, edge). Each click prints the
median HSV of a 5x5 patch. Press any key or close the window to print a suggested range.
"""

import sys

import cv2
import numpy as np

PAD = np.array([5, 30, 30])  # how far to widen the range past the clicked values
LIMITS = np.array([179, 255, 255])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    image = cv2.imread(sys.argv[1])
    if image is None:
        sys.exit(f"Can't read {sys.argv[1]}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    samples = []

    def on_click(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        patch = hsv[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3].reshape(-1, 3)
        value = np.median(patch, axis=0).astype(int)
        samples.append(value)
        print(f"({x}, {y}): H={value[0]} S={value[1]} V={value[2]}")
        cv2.circle(image, (x, y), 3, (0, 255, 0), -1)
        cv2.imshow(window, image)

    window = "click the ball, then press any key"
    cv2.imshow(window, image)
    cv2.setMouseCallback(window, on_click)
    while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(50) != -1:
            break
    cv2.destroyAllWindows()

    if not samples:
        return
    samples = np.array(samples)
    lower = np.clip(samples.min(axis=0) - PAD, 0, LIMITS)
    upper = np.clip(samples.max(axis=0) + PAD, 0, LIMITS)
    upper[1:] = 255  # brighter and more vivid than the samples still counts as the ball
    print("\nSuggested range:")
    print(f"  lower: [{', '.join(map(str, lower))}]")
    print(f"  upper: [{', '.join(map(str, upper))}]")
    if samples[:, 0].max() - samples[:, 0].min() > 90:
        print("  The hues span both ends of 0-179, so the color is red and wraps around 0.")
        print("  Set lower hue above upper hue (e.g. lower 170, upper 10) instead.")


if __name__ == "__main__":
    main()
