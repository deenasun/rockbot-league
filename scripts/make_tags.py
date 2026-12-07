"""Make print-ready PDFs of the ArUco tags in a field config, at an exact physical size.

    python scripts/make_tags.py                       # tags from config/field.yaml -> aruco_tags/
    python scripts/make_tags.py --robot-ids 4 5 6     # robot tags for several lab robots
    python scripts/make_tags.py --size 100 --robot-size 80 --config config/field.local.yaml

Each tag gets its own US Letter page, and all_tags.pdf has every page. The size is the side of
the black square, in mm. Print at 100% ("Actual size") with "fit to page" turned off, then check
the 100 mm line on the page with a ruler.

The tags are drawn as vector shapes, so the size is exact at any printer resolution. The word TOP
marks the pattern's top edge, which the tracker treats as the robot's front (see mounting_yaw in
docs/lab-runbook.md). Corner tags can face any way.
"""

import argparse
from pathlib import Path

import cv2
import yaml

PAGE_W, PAGE_H = 612, 792  # US Letter, in points (1/72 inch)
MM = 72 / 25.4


def tag_cells(dictionary, tag_id):
    """The tag's pattern as rows of 0/1 cells, including its black edge; 1 is black."""
    n = dictionary.markerSize + 2
    image = cv2.aruco.generateImageMarker(dictionary, tag_id, n, borderBits=1)
    return [[1 if v < 128 else 0 for v in row] for row in image]


def page(cells, tag_id, dict_name, size_mm, role):
    n = len(cells)
    side = size_mm * MM
    cell = side / n
    x0 = (PAGE_W - side) / 2
    y0 = PAGE_H - 108 - side  # PDF y runs up from the bottom of the page
    # All black cells go in one path filled once, so viewers don't draw seams between them.
    ops = ["0 g"]
    for r, row in enumerate(cells):
        for c, black in enumerate(row):
            if black:
                y = y0 + (n - 1 - r) * cell
                ops.append(f"{x0 + c * cell:.3f} {y:.3f} {cell:.3f} {cell:.3f} re")
    ops.append("f")
    margin = 20 * MM  # cut line: keep at least this much white around the black square
    ops.append(
        f"0.6 G 0.5 w [4 3] 0 d {x0 - margin:.3f} {y0 - margin:.3f} "
        f"{side + 2 * margin:.3f} {side + 2 * margin:.3f} re S [] 0 d"
    )
    lines = [
        (f"ArUco {dict_name}, ID {tag_id} ({role})", 14),
        (
            f"Black square: {size_mm:g} mm per side. Cut on the dashed line to keep a white border.",
            10,
        ),
        ("Print at 100% (Actual size), with fit to page turned off.", 10),
    ]
    text_y = y0 - margin - 28
    ops.append("BT")
    for text, size in lines:
        width = len(text) * size * 0.5  # rough centering for Helvetica
        ops.append(f"/F1 {size} Tf 1 0 0 1 {(PAGE_W - width) / 2:.1f} {text_y:.1f} Tm ({text}) Tj")
        text_y -= size + 8
    ops.append(f"/F1 11 Tf 1 0 0 1 {PAGE_W / 2 - 12:.1f} {y0 + side + margin + 8:.1f} Tm (TOP) Tj")
    ops.append("ET")
    # A 100 mm line with end ticks, to check the print scale with a ruler.
    bar_y = text_y - 24
    left, right = (PAGE_W - 100 * MM) / 2, (PAGE_W + 100 * MM) / 2
    ops.append(f"0 G 1 w {left:.3f} {bar_y:.3f} m {right:.3f} {bar_y:.3f} l S")
    for x in (left, right):
        ops.append(f"{x:.3f} {bar_y - 6:.3f} m {x:.3f} {bar_y + 6:.3f} l S")
    ops.append(
        f"BT /F1 10 Tf 1 0 0 1 {PAGE_W / 2 - 92:.1f} {bar_y - 20:.1f} Tm "
        "(This line should measure exactly 100 mm.) Tj ET"
    )
    return "\n".join(ops).encode()


def write_pdf(path, contents):
    """Write a minimal PDF with one page per content stream and the built-in Helvetica font."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    kids = []
    for stream in contents:
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Contents %d 0 R "
            b"/Resources << /Font << /F1 3 0 R >> >> >>" % (PAGE_W, PAGE_H, len(objects))
        )
        kids.append(len(objects))
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(b"%d 0 R" % k for k in kids),
        len(kids),
    )
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    path.write_bytes(bytes(out))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path("config/field.yaml"))
    parser.add_argument("--output", type=Path, default=Path("aruco_tags"))
    parser.add_argument("--size", type=float, default=100, help="corner tag size in mm")
    parser.add_argument("--robot-size", type=float, default=80, help="robot tag size in mm")
    parser.add_argument(
        "--robot-ids",
        type=int,
        nargs="+",
        help="robot tag IDs to make (default: the config's robot_id and defender_id)",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dict_name = cfg["tags"]["dictionary"]
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    tags = [(i, args.size, "field corner") for i in cfg["field"]["corner_ids"]]
    robots = args.robot_ids or [cfg["tags"]["robot_id"], cfg["tags"].get("defender_id")]
    tags += [(i, args.robot_size, "robot") for i in robots if i is not None]
    taken = [i for i, _, _ in tags]
    if len(set(taken)) != len(taken):
        raise SystemExit(f"A robot tag ID is also a corner tag ID: {taken}")

    args.output.mkdir(parents=True, exist_ok=True)
    pages = []
    for tag_id, size, role in tags:
        pages.append(page(tag_cells(dictionary, tag_id), tag_id, dict_name, size, role))
        write_pdf(args.output / f"tag_{tag_id}_{role.split()[-1]}.pdf", [pages[-1]])
        print(f"tag {tag_id} ({role}): {size:g} mm")
    write_pdf(args.output / "all_tags.pdf", pages)
    print(f"Wrote {len(pages)} tags to {args.output}/, plus all_tags.pdf with every page.")


if __name__ == "__main__":
    main()
