#!/usr/bin/env python3
"""Generate synthetic checkerboard PNGs for CalibCore integration tests.

OpenCV expects pattern size (cols, rows) = inner corner counts (width x height).
For --cols 9 --rows 6 this is 10x7 squares.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as e:
    print(
        "ERROR: Need opencv-python and numpy (e.g. pip install opencv-python-headless numpy)",
        file=sys.stderr,
    )
    raise SystemExit(2) from e


def make_board_squares(inner_cols: int, inner_rows: int, square_px: int) -> np.ndarray:
    """Grayscale chessboard, uint8."""
    sx = inner_cols + 1
    sy = inner_rows + 1
    h = sy * square_px
    w = sx * square_px
    img = np.full((h, w), 255, dtype=np.uint8)
    for i in range(sy):
        for j in range(sx):
            if (i + j) % 2 == 0:
                y0, x0 = i * square_px, j * square_px
                img[y0 : y0 + square_px, x0 : x0 + square_px] = 0
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path)
    p.add_argument(
        "--count",
        type=int,
        default=12,
        help="Number of PNGs (>= 10 for checkerboard quality gate)",
    )
    p.add_argument("--cols", type=int, default=9, help="Inner corner columns")
    p.add_argument("--rows", type=int, default=6, help="Inner corner rows")
    p.add_argument("--square-px", type=int, default=55)
    args = p.parse_args()

    if args.count < 10:
        print(
            "count should be >= 10 for CheckerboardTargetDetector quality gate",
            file=sys.stderr,
        )
        raise SystemExit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    core = make_board_squares(args.cols, args.rows, args.square_px)
    margin = 120
    bh, bw = core.shape[:2]
    h, w = bh + 2 * margin, bw + 2 * margin
    board = np.full((h, w), 255, dtype=np.uint8)
    board[margin : margin + bh, margin : margin + bw] = core
    center = (w / 2.0, h / 2.0)

    for i in range(args.count):
        colored = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
        angle = (i - args.count / 2) * 0.35
        scale = 1.0 + (i % 3) * 0.008
        rot = cv2.getRotationMatrix2D(center, angle, scale)
        rot[0, 2] += float((i % 7) - 3) * 0.8
        rot[1, 2] += float(((i // 4) % 7) - 3) * 0.8
        warped = cv2.warpAffine(colored, rot, (w, h), borderValue=(255, 255, 255))
        warped = cv2.GaussianBlur(warped, (3, 3), 0)
        out_path = args.out_dir / f"frame_{i:03d}.png"
        if not cv2.imwrite(str(out_path), warped):
            print(f"Failed to write {out_path}", file=sys.stderr)
            raise SystemExit(1)

    print(f"Wrote {args.count} images to {args.out_dir}")


if __name__ == "__main__":
    main()
