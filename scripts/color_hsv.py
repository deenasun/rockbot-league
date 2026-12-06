"""Pick the color ranges for the ball and the goal patches, and check what the tracker finds.

Start from a frame of the field saved with the save button in rqt_image_view.

Pick a color by clicking on it:
    python scripts/color_hsv.py frame.png
Click several spots on one object: the ball, or both goal patches. Press any key or close the
window to finish. It prints each spot's HSV values and a suggested range. Add --save ball or
--save goal to write that range into config/field.local.yaml (or the file given with --config).

On a Mac, the .venv's OpenCV can open the window. On the lab workstation it can't, so run the
script with the workstation's own Python there: /usr/bin/python3 scripts/color_hsv.py frame.png

Pick a color without a window:
    python scripts/color_hsv.py frame.png --grid
writes frame_grid.png with pixel coordinates drawn on it. Find the object, then sample it:
    python scripts/color_hsv.py frame.png --at 312,240 305,251 320,236

Check what the tracker finds (needs the .venv):
    python scripts/color_hsv.py frame.png --check config/field.local.yaml
It lists the ArUco tags it finds and how many ball and goal shapes match, and writes
frame_check.png with them marked. The tracker needs all four corner tags, the robot tag, exactly
one ball and exactly two goal patches.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

PAD = np.array([5, 30, 30])  # how far to widen the range past the sampled values
LIMITS = np.array([179, 255, 255])
MAX_WINDOW_WIDTH = 1280  # shrink bigger images to fit on screen


def sample(hsv, x, y):
    patch = hsv[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3].reshape(-1, 3)
    value = np.median(patch, axis=0).astype(int)
    print(f"({x}, {y}): H={value[0]} S={value[1]} V={value[2]}")
    return value


def write_grid(image, path):
    out = image.copy()
    h, w = out.shape[:2]
    step = 50 if w <= 800 else 100
    size, thick = (0.35, 1) if w <= 800 else (0.8, 2)
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h - 1), (255, 255, 255), 1)
        cv2.putText(out, str(x), (x + 2, int(30 * size)), 0, size, (255, 255, 255), thick)
    for y in range(step, h, step):
        cv2.line(out, (0, y), (w - 1, y), (255, 255, 255), 1)
        cv2.putText(out, str(y), (2, y - 3), 0, size, (255, 255, 255), thick)
    cv2.imwrite(str(path), out)
    print(f"Wrote {path}. Lines are every {step} px: x across the top, y down the left side.")


def click_opencv(image, hsv):
    scale = min(1.0, MAX_WINDOW_WIDTH / image.shape[1])
    shown = cv2.resize(image, None, fx=scale, fy=scale)
    window = "click the object, then press any key"
    cv2.imshow(window, shown)  # raises cv2.error if this OpenCV has no window support
    samples = []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            samples.append(sample(hsv, int(x / scale), int(y / scale)))
            cv2.circle(shown, (x, y), 4, (0, 255, 0), -1)
            cv2.imshow(window, shown)

    cv2.setMouseCallback(window, on_click)
    while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(50) != -1:
            break
    cv2.destroyAllWindows()
    return samples


def click(image, hsv):
    try:
        return click_opencv(image, hsv)
    except cv2.error:
        raise SystemExit(
            "This OpenCV can't open windows. On the lab workstation, use its own Python:\n"
            "  /usr/bin/python3 scripts/color_hsv.py IMAGE\n"
            "Or skip the window: add --grid, then --at X,Y ..."
        ) from None


def suggest(samples):
    samples = np.array(samples)
    lower = np.clip(samples.min(axis=0) - PAD, 0, LIMITS)
    upper = np.clip(samples.max(axis=0) + PAD, 0, LIMITS)
    upper[1:] = 255  # brighter and more vivid than the samples still counts
    print("\nSuggested range:")
    print(f"  lower: [{', '.join(map(str, lower))}]")
    print(f"  upper: [{', '.join(map(str, upper))}]")
    if samples[:, 0].max() - samples[:, 0].min() > 90:
        print("  The hues are at both ends of 0-179, so the color is red, which wraps around 0.")
        print("  Set the lower hue above the upper hue instead, e.g. lower 170 and upper 10.")
        return None
    return lower, upper


def save(config_path, key, lower, upper):
    import yaml

    if not config_path.exists():
        raise SystemExit(f"{config_path} doesn't exist; run lab_setup.sh steps 3 and 4 first.")
    cfg = yaml.safe_load(config_path.read_text())
    cfg[key]["lower"] = [int(v) for v in lower]
    cfg[key]["upper"] = [int(v) for v in upper]
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Saved under {key}: in {config_path}.")


def check(image, config_path, out_path):
    from rockbot_core.config import load_config
    from rockbot_core.perception import ColorRange, color_blobs

    cfg = load_config(config_path)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["tags"]["dictionary"]))
    detector = cv2.aruco.ArucoDetector(dictionary)
    h, w = image.shape[:2]
    size = list(cfg["camera"]["image_size"])
    if [w, h] != size:
        print(f"PROBLEM: the frame is {w}x{h} but the calibration is for {size[0]}x{size[1]}.")
    if cfg["camera"]["matrix"] is None:
        print("PROBLEM: this config has no camera calibration, so the tracker won't run.")
    else:  # the tracker looks for everything in the undistorted image
        k = np.array(cfg["camera"]["matrix"], float)
        d = np.array(cfg["camera"]["distortion"], float)
        _, raw_ids, _ = detector.detectMarkers(image)
        raw = sorted(int(i) for i in raw_ids.ravel()) if raw_ids is not None else "none"
        print(f"Tags found before undistorting: {raw}")
        image = cv2.undistort(image, k, d)
    out = image.copy()
    mark = max(1, w // 640)

    corners, ids, _ = detector.detectMarkers(image)
    found = set() if ids is None else {int(i) for i in ids.ravel()}
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(out, corners, ids)
    wanted = {i: "corner" for i in cfg["field"]["corner_ids"]} | {cfg["tags"]["robot_id"]: "robot"}
    print(f"Tags found after undistorting ({cfg['tags']['dictionary']}): {sorted(found) or 'none'}")
    for tag_id, role in wanted.items():
        print(f"  {role} tag {tag_id}: {'found' if tag_id in found else 'MISSING'}")

    for key, need, color in (("ball", 1, (0, 255, 0)), ("goal", 2, (255, 0, 255))):
        blobs = color_blobs(image, ColorRange.from_dict(cfg[key]))
        verdict = "ok" if len(blobs) == need else f"PROBLEM: the tracker needs exactly {need}"
        print(f"{key}: {len(blobs)} match(es); {verdict}")
        for b in blobs:
            x, y = map(int, b.center)
            print(f"  at ({x}, {y}), {b.area:.0f} px")
            cv2.circle(out, (x, y), 12 * mark, color, 2 * mark)
            cv2.putText(out, key, (x + 14 * mark, y), 0, 0.4 * mark, color, mark)
    print("(The tracker ignores matches outside the field, so those are harmless.)")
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
        "--check", type=Path, metavar="CONFIG", help="show what the tracker finds with CONFIG"
    )
    parser.add_argument(
        "--save", choices=("ball", "goal"), help="write the suggested range into the config"
    )
    parser.add_argument("--config", type=Path, default=Path("config/field.local.yaml"))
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
    if not samples:
        raise SystemExit("No spots picked.")
    picked = suggest(samples)
    if args.save and picked:
        save(args.config, args.save, *picked)


if __name__ == "__main__":
    main()
