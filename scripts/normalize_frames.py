#!/usr/bin/env python3
"""Stabilize and retime the original PNG sequence.

Usage: python scripts/normalize_frames.py ORIGINAL_DIR OUTPUT_DIR
Requires numpy and opencv-python-headless. Use a separate input directory;
the source frames can be extracted from the parent commit with git archive.
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def main(source, destination):
    paths = sorted(source.glob('*.png'))
    if len(paths) != 97 or source.resolve() == destination.resolve():
        raise ValueError('Expected 97 input PNGs in a separate source directory')
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    if any(im is None or im.shape != (677, 1080, 3) for im in images):
        raise ValueError('Expected 1080x677 RGB input frames')
    # Some inputs contain a one-pixel capture border. Do not let it move
    # into the image during stabilization.
    for im in images:
        im[0, :] = im[1, :]
        im[:, 0] = im[:, 1]
    height, width = images[0].shape[:2]
    focal = 800.0
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in images]
    yaw = [0.0]
    vertical = [0.0]
    for a, b in zip(gray, gray[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(a, b, window)
        yaw.append(yaw[-1] + math.atan(-dx / focal))
        vertical.append(vertical[-1] + dy)
    yaw = np.asarray(yaw)
    vertical = np.asarray(vertical)
    if np.any(np.diff(yaw) <= 0):
        raise ValueError('Input trajectory is not a strictly rightward pan')

    cx, cy = (width - 1) / 2, (height - 1) / 2
    k = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.]])
    kinv = np.linalg.inv(k)
    mask = np.full((height, width), 255, np.uint8)
    # A fixed central crop removes uncovered edges for the whole sequence;
    # resize back to the original dimensions, with a constant field of view.
    crop_w, crop_h = 864, 541
    x0, y0 = (width - crop_w) // 2, (height - crop_h) // 2
    destination.mkdir(parents=True, exist_ok=True)
    for frame in range(len(paths)):
        u = frame / (len(paths) - 1)
        target = yaw[-1] * (0.5 - 0.5 * math.cos(math.pi * u))
        idx = max(0, min(int(np.searchsorted(yaw, target)) - 1, len(paths) - 2))
        alpha = np.clip((target - yaw[idx]) / (yaw[idx + 1] - yaw[idx]), 0, 1)
        out = np.zeros((height, width, 3), np.float32)
        coverage = np.zeros((height, width), np.float32)
        for i, weight in ((idx, 1 - alpha), (idx + 1, alpha)):
            if weight < 1e-10:
                continue
            theta = -(target - yaw[i])
            phi = math.atan(vertical[i] / focal)
            ct, st, cp, sp = math.cos(theta), math.sin(theta), math.cos(phi), math.sin(phi)
            ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
            rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            homography = k @ ry @ rx @ kinv
            warped = cv2.warpPerspective(images[i], homography, (width, height), flags=cv2.INTER_LINEAR)
            valid = cv2.warpPerspective(mask, homography, (width, height), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
            w = valid * weight
            out += warped.astype(np.float32) * w[:, :, None]
            coverage += w
        region = np.s_[y0:y0 + crop_h, x0:x0 + crop_w]
        if np.any(coverage[region] < 0.999):
            raise ValueError(f'Frame {frame + 1} has insufficient source coverage in crop')
        cropped = out[region] / coverage[region][:, :, None]
        result = cv2.resize(np.clip(cropped, 0, 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_LINEAR)
        if not cv2.imwrite(str(destination / paths[frame].name), result):
            raise IOError(f'Failed to write frame {frame + 1}')
    print(f'Wrote {len(paths)} stabilized frames; estimated pan {math.degrees(yaw[-1]):.1f} degrees')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python scripts/normalize_frames.py ORIGINAL_DIR OUTPUT_DIR')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
