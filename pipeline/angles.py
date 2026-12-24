"""Estimate a smooth horizontal turn from multiple silhouette cross sections."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def profiles(root):
    profiles = []
    for f in sorted((root / "masks").glob("*.png")):
        mask = np.asarray(Image.open(f)) > 127
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        top, bot = ys.min(), ys.max()
        idx = (np.linspace(0.05, 0.963, 63) * (bot - top) + top).astype(int)
        rows = mask[idx[:, None] + np.arange(-4, 5)]
        left = np.median(rows.argmax(2), 1)
        right = w - np.median(rows[:, :, ::-1].argmax(2), 1)
        center = (left + right - w) / 2
        radii = (right - left) / 2
        profiles.append((int(f.stem), top, bot, center, radii))
    frames, top, bot, c, r = map(np.array, zip(*profiles))
    return frames, top, bot, c, r


def describe(rows):
    frames, top, bot, c, r = rows
    print(
        "frame  top bottom   head   arm    hip   knee   shin   foot   headR   armR  hipR kneeR shinR footR"
    )
    idx = [5, 16, 29, 42, 52, 61]
    for i, fr in enumerate(frames):
        print(
            " ".join(f"{v:5.0f}" for v in [fr, top[i], bot[i], *c[i, idx], *r[i, idx]])
        )


def fit(root, rows, marks, direction, count, save):
    frames, top, bot, c, r = rows
    idx = (frames >= marks[0]) & (frames <= marks[-1])
    frames = frames[idx]
    c = c[idx]
    r = r[idx]
    n = len(frames)
    # The projected center of each section is approximately a sinusoid. The span
    # repeats at 180 degrees. Include weak higher harmonics for asymmetry.
    init = np.interp(frames, marks, np.arange(5) * 90.0)
    angles = init.copy()
    D = np.diff(np.eye(n), n=2, axis=0)
    penalty = D.T @ D
    ref = np.array([np.where(frames == m)[0][0] for m in marks])
    prior = np.full(n, 0.005)
    prior[ref] = [2.0, 0.13, 0.12, 0.13, 2.0]
    for itr in range(65):
        a = np.deg2rad(angles)
        grad = np.zeros(n)
        norm = np.zeros(n)
        for target, orders, reg in [
            (c, [1, 3], [0.0005, 0.08]),
            (r, [2, 4, 6], [0.001, 0.038, 0.12]),
        ]:
            t = a[:, None] * np.array(orders)
            U = np.column_stack([np.ones(n), np.cos(t), np.sin(t)])
            V = (
                np.column_stack([np.zeros(n), -np.sin(t) * orders, np.cos(t) * orders])
                * np.pi
                / 180
            )
            mat = U.T @ U + np.diag([0, *reg, *reg]) * n
            coef = np.linalg.solve(mat, U.T @ target)
            err = target - U @ coef
            J = V @ coef
            weight = 1 / np.sqrt(1 + (err / 6.0) ** 2)
            grad += (weight * err * J).mean(1)
            norm += (weight * J * J).mean(1)
        damp = 0.045
        A = np.diag(norm + prior + damp) + 1.4 * penalty
        ang = np.linalg.solve(A, (norm + damp) * angles + grad + prior * init)
        ang = np.maximum.accumulate(ang)
        angles = np.clip(ang, 0, 360)
        angles[0] = 0
        angles[-1] = 360
    sel = [0]
    for angle in np.arange(1, count) * 360 / count:
        j = int(np.argmin(abs(angles - angle)))
        if j > sel[-1] and angles[j] - angles[sel[-1]] > 2 and angles[j] < 357.8:
            sel.append(j)
    dist = np.min(abs(angles[:, None] - angles[sel][None, :]), 1)
    valid = []
    for a in [18, 44, 71, 113, 196, 251, 300, 341]:
        avail = [
            i
            for i in range(n)
            if i not in sel + valid
            and dist[i] > 1.5
            and abs(angles[i] - a) < 10
            and angles[i] < 358
        ]
        if avail:
            valid.append(min(avail, key=lambda j: abs(angles[j] - a)))
    extra = [
        i
        for i in range(n)
        if i not in sel + valid and dist[i] > 1.25 and angles[i] < 358
    ]

    def group(ids):
        return [
            dict(frame=int(frames[i]), yaw=float(direction * angles[i])) for i in ids
        ]

    for i in range(n):
        print(
            "%3d %s %6.2f %6.2f %5.1f"
            % (
                frames[i],
                "T" if i in sel else "V" if i in valid else "+" if i in extra else " ",
                init[i],
                angles[i],
                angles[i] - angles[max(0, i - 1)],
            )
        )
    gap = np.diff(np.r_[angles[sel], 360]).max()
    print(
        "marks",
        angles[ref].round(2),
        "max gap",
        round(gap, 2),
        "train,valid,extra",
        len(sel),
        len(valid),
        len(extra),
    )
    if save:
        (root / "timing.json").write_text(
            json.dumps(list(zip(frames.tolist(), angles.tolist())))
        )
        if gap > 25 or len(valid) < 4:
            raise ValueError("Poor turn coverage")
        data = dict(
            training=group(sel),
            validation=group(valid),
            extra=group(extra),
            marks=marks,
        )
        (root / "angles.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--marks", nargs=5, type=int)
    p.add_argument("--direction", type=int, choices=(-1, 1), default=1)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    rows = profiles(args.root)
    if args.marks:
        fit(rows=rows, **vars(args))
    else:
        describe(rows)
