# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""Score the meeting benchmark. Run: uv run experiments/face-masking/score.py SAMPLE_FOLDER"""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


def targets(image):
    rgb = np.asarray(image.convert('RGB'), dtype=np.int16)

    def rectangles(color):
        mask = np.max(np.abs(rgb - color), axis=2) <= 10
        regions, _ = ndimage.label(mask)
        boxes = []
        for y, x in ndimage.find_objects(regions):
            if min(x.stop - x.start, y.stop - y.start) >= 8 and mask[y, x].mean() >= .95:
                boxes.append((x.start, y.start, x.stop, y.stop))
        return sorted(boxes)

    return rectangles((255, 38, 0)), rectangles((0, 249, 0))


def area(box):
    x, y, r, b = box
    return (r - x) * (b - y)


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (area(a) + area(b) - intersection)


def evaluate(red, green, boxes, size):
    """Half-open pixel bounds. Match red first, then award bonus on unused predictions."""
    matrix = np.array([[iou(t, p) for p in boxes] for t in red + green])
    available = list(range(len(boxes)))
    covered = np.zeros(size[::-1], dtype=bool)
    primary = np.zeros_like(covered)
    painted = 0
    off_target = []
    for index, (x, y, r, b) in enumerate(boxes):
        covered[y:b, x:r] = True
        if matrix[:len(red), index].any():
            primary[y:b, x:r] = True
            painted += area(boxes[index])
        elif not matrix[:, index].any():
            off_target.append(index)

    def match(labels, offset, minimum: float = 0.0):
        weights = matrix[offset:offset + len(labels), available]
        weights[weights < minimum] = 0
        rows, cols = linear_sum_assignment(weights, maximize=True)
        pairs = {int(i): available[j] for i, j in zip(rows, cols) if weights[i, j] > 0}
        result = []
        for i, (x, y, r, b) in enumerate(labels):
            j = pairs.get(i)
            if j is not None:
                available.remove(j)
            result.append(dict(target=[x, y, r, b], prediction=j,
                               iou=float(matrix[offset+i, j]) if j is not None else 0,
                               coverage=float(covered[y:b, x:r].mean())))
        return result

    required = match(red, 0)
    optional = match(green, len(red), minimum=.5)
    base = 100 * sum(m['iou'] for m in required) / len(red)
    bonus = 10 * sum(m['iou'] for m in optional) / max(1, len(green))
    # Green-only boxes never incur deductions. Count each redundant pixel write once.
    overlap = 10 * (1 - np.count_nonzero(primary) / painted) if painted else 0
    penalty = len(off_target)
    return dict(rubric='meeting-v2', score=base + bonus - overlap - penalty, base=base, bonus=bonus,
                overlap_penalty=overlap, off_target_penalty=penalty, off_target=off_target,
                red=required, green=optional, predictions=boxes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    source = args.folder / 'meeting-group.jpg'
    markup = args.folder / 'meeting-scoring-base.png'
    with Image.open(markup) as image, Image.open(source) as original:
        if image.size != original.size:
            parser.error('Annotation and source dimensions differ')
        red, green = targets(image)
        if (len(red), len(green)) != (9, 9):
            parser.error(f'Expected 9 red and 9 green; found {len(red)} and {len(green)}')
    command = ['cargo', 'test', '--locked', '-p', 'bleach-cli', '--bin', 'bleach',
               'dump_scoring_boxes', '--', '--ignored', '--nocapture']
    run = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], text=True,
                         env=dict(os.environ, BLEACH_SCORE_IMAGE=str(source.resolve())),
                         stdout=subprocess.PIPE)
    if run.returncode:
        raise SystemExit(run.stdout)
    line, = [s for s in run.stdout.splitlines() if s.startswith('FACE_BOXES=')]
    report = evaluate(red, green, json.loads(line.partition('=')[2]), image.size)
    report['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, markup)}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
