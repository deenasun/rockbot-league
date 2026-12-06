"""Pick the HSV color ranges for the ball and the goal patches, and check what the tracker sees.

Get a frame first: in rqt_image_view, use the save button while the camera is running.
The project's .venv has OpenCV without window support, so clicking needs the workstation's
own Python; the other modes work with any Python.

1. Read colors by clicking (workstation Python):
       /usr/bin/python3 scripts/color_hsv.py frame.png
   Click several spots on ONE object (the ball, or both goal patches), then press any key.

   Or without a window:
       python scripts/color_hsv.py frame.png --grid
   writes frame_grid.png with pixel coordinates drawn on it. Read where the object is, then:
       python scripts/color_hsv.py frame.png --at 312,240 305,251 320,236

   Either way it prints each spot's HSV and a suggested range. Paste the range under
   `ball:` or `goal:` in config/field.local.yaml. Run it once for the ball and once for the goal.

2. Check the result with the tracker's own detection (.venv Python):
       python scripts/color_hsv.py frame.png --check config/field.local.yaml
   Prints which ArUco tags it finds and how many ball and goal blobs match, and writes
   frame_check.png with them marked. The tracker needs all four corner tags, the robot tag,
   exactly one ball blob and exactly two goal blobs.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

PAD = np.array([5, 30, 30])  # how far to widen the range past the sampled values
LIMITS = np.array([179, 255, 255])
GRID = 50  # pixels between grid lines


def sample(hsv, x, y):
    patch = hsv[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3].reshape(-1, 3)
    value = np.median(patch, axis=0).astype(int)
    print(f"({x}, {y}): H={value[0]} S={value[1]} V={value[2]}")
    return value


def write_grid(image, path):
    out = image.copy()
    h, w = out.shape[:2]
    for x in range(0, w, GRID):
        cv2.line(out, (x, 0), (x, h - 1), (255, 255, 255), 1)
        cv2.putText(out, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    for y in range(GRID, h, GRID):
        cv2.line(out, (0, y), (w - 1, y), (255, 255, 255), 1)
        cv2.putText(out, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    cv2.imwrite(str(path), out)
    print(f"Wrote {path}. Grid lines are every {GRID} px; x across the top, y down the left side.")


def click(image, hsv):
    samples = []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            samples.append(sample(hsv, x, y))
            cv2.circle(image, (x, y), 3, (0, 255, 0), -1)
            cv2.imshow(window, image)

    window = "click the object, then press any key"
    try:
        cv2.imshow(window, image)
    except cv2.error:
        raise SystemExit(
            "This OpenCV can't open windows. Run it with the workstation's Python instead:\n"
            "  /usr/bin/python3 scripts/color_hsv.py IMAGE\n"
            "or without a window: add --grid, then --at X,Y ..."
        ) from None
    cv2.setMouseCallback(window, on_click)
    while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(50) != -1:
            break
    cv2.destroyAllWindows()
    return samples


def suggest(samples):
    samples = np.array(samples)
    lower = np.clip(samples.min(axis=0) - PAD, 0, LIMITS)
    upper = np.clip(samples.max(axis=0) + PAD, 0, LIMITS)
    upper[1:] = 255  # brighter and more vivid than the samples still counts
    print("\nSuggested range:")
    print(f"  lower: [{', '.join(map(str, lower))}]")
    print(f"  upper: [{', '.join(map(str, upper))}]")
    if samples[:, 0].max() - samples[:, 0].min() > 90:
        print("  The hues span both ends of 0-179, so the color is red and wraps around 0.")
        print("  Set lower hue above upper hue (e.g. lower 170, upper 10) instead.")


def check(image, config_path, out_path):
    from rockbot_core.config import load_config
    from rockbot_core.perception import ColorRange, color_blobs

    cfg = load_config(config_path)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["tags"]["dictionary"]))
    detector = cv2.aruco.ArucoDetector(dictionary)
    h, w = image.shape[:2]
    if [w, h] != list(cfg["camera"]["image_size"]):
        print(
            f"PROBLEM: the frame is {w}x{h} but the calibration is for {cfg['camera']['image_size']}."
        )
    if cfg["camera"]["matrix"] is None:
        print("PROBLEM: no camera calibration in this config; the tracker won't run.")
    else:  # the tracker works on the undistorted image
        k = np.array(cfg["camera"]["matrix"], float)
        d = np.array(cfg["camera"]["distortion"], float)
        edges = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        moved = np.linalg.norm(cv2.undistortPoints(edges[:, None], k, d, P=k)[:, 0] - edges, axis=1)
        print(f"Undistortion moves the image corners by {moved.max():.0f} px.", end=" ")
        if moved.max() > 0.025 * w:  # 15 px at 640 wide
            print("PROBLEM: that's too much for this webcam; redo the camera calibration.")
        else:
            print("ok")
        _, raw_ids, _ = detector.detectMarkers(image)
        image = cv2.undistort(image, k, d)
        print(
            f"Tags found before undistorting: {sorted(int(i) for i in raw_ids.ravel()) if raw_ids is not None else 'none'}"
        )
    out = image.copy()

    corners, ids, _ = detector.detectMarkers(image)
    found = set() if ids is None else {int(i) for i in ids.ravel()}
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(out, corners, ids)
    wanted = {i: "corner" for i in cfg["field"]["corner_ids"]} | {cfg["tags"]["robot_id"]: "robot"}
    print(f"ArUco tags found ({cfg['tags']['dictionary']}): {sorted(found) or 'none'}")
    for tag_id, role in wanted.items():
        print(f"  {role} tag {tag_id}: {'found' if tag_id in found else 'MISSING'}")

    for key, need, color in (("ball", 1, (0, 255, 0)), ("goal", 2, (255, 0, 255))):
        blobs = color_blobs(image, ColorRange.from_dict(cfg[key]))
        verdict = "ok" if len(blobs) == need else f"PROBLEM: the tracker needs exactly {need}"
        print(f"{key}: {len(blobs)} blob(s) match; {verdict}")
        for b in blobs:
            x, y = map(int, b.center)
            print(f"  at ({x}, {y}), {b.area:.0f} px")
            cv2.circle(out, (x, y), 12, color, 2)
            cv2.putText(out, key, (x + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    print("(The tracker also ignores blobs outside the field, so a match outside it is harmless.)")
    cv2.imwrite(str(out_path), out)
    print(f"Wrote {out_path} with the tags, ball and goal matches marked.")


def point(text):
    x, y = (int(v) for v in text.split(","))
    return x, y


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("image", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--grid", action="store_true", help="write a copy with pixel coordinates drawn on it"
    )
    mode.add_argument(
        "--at", nargs="+", type=point, metavar="X,Y", help="pixel coordinates to sample"
    )
    mode.add_argument(
        "--check", type=Path, metavar="CONFIG", help="show what the tracker detects with CONFIG"
    )
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"Can't read {args.image}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = image.shape[:2]

    if args.grid:
        write_grid(image, args.image.with_name(f"{args.image.stem}_grid.png"))
        return
    if args.check:
        check(image, args.check, args.image.with_name(f"{args.image.stem}_check.png"))
        return
    if args.at:
        bad = [(x, y) for x, y in args.at if not (0 <= x < w and 0 <= y < h)]
        if bad:
            raise SystemExit(f"Outside the {w}x{h} image: {bad}")
        samples = [sample(hsv, x, y) for x, y in args.at]
    else:
        samples = click(image, hsv)
    if samples:
        suggest(samples)


if __name__ == "__main__":
    main()
