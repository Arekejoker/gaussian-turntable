"""Evaluate the same eight held-out video frames at unmodified extrinsics and intrinsics."""

import sys

import cv2 as cv
import numpy as np
import plyio as pk
import torch
from shared import H, W, bgr, dest, hold, no, qa, raster, read, root, write

eyes = {
    18: [(442, 283), (498, 268)],
    28: [(493, 284), (537, 272)],
    35: [(556, 276)],
    94: [(355, 269)],
    106: [(380, 284), (422, 266)],
}
lips = {18: (481, 332), 28: (514, 337), 35: (529, 338), 94: (371, 332), 106: (422, 328)}
hands = {
    18: (275, 464),
    28: (436, 464),
    35: (556, 464),
    45: (707, 464),
    94: (165, 472),
    106: (150, 467),
}


# These annotated pixel locations apply only to the distributed orbit.
if not read(root.parent / "input.json")["reference"]:
    eyes, lips, hands = {}, {}, {}


def features(img):
    g = cv.cvtColor(img, cv.COLOR_BGR2GRAY).astype("f")
    return abs(g - cv.GaussianBlur(g, (7, 7), 1.15))


def metric(v, out, alpha, src, mask):
    i = no(v)
    diff = cv.absdiff(out, src).astype("f").mean(2)
    fg = mask > 0.5
    pred = alpha > 0.5
    inside = cv.erode(np.uint8(mask > 0.8), np.ones((9, 9), "uint8")) > 0
    res = dict(
        iou=float((fg & pred).sum() / (fg | pred).sum()),
        inside=float(diff[inside].mean()),
    )
    for y, y1, part in [(65, 375, "head"), (375, 960, "body"), (960, 1700, "legs")]:
        res[part] = float(diff[y:y1][inside[y:y1]].mean())
    if i in eyes:
        high = features(out)
        truth = features(src)

        def mean(t, pts, dx=19, dy=13):
            return float(
                np.mean(
                    [t[y - dy : y + dy + 1, x - dx : x + dx + 1].mean() for x, y in pts]
                )
            )

        res.update(
            eye=mean(diff, eyes[i]),
            eye_contrast_ratio=mean(high, eyes[i]) / mean(truth, eyes[i]),
            mouth=mean(diff, [lips[i]], 23, 14),
        )
    if i in hands:
        x, y = hands[i]
        res["ornament_and_hands"] = float(diff[y - 64 : y + 64, x - 98 : x + 98].mean())
    return res


def get_params(stage):
    if stage not in {"balanced/epoch36", "balanced/texture16"}:
        raise ValueError("Unknown checkpoint")
    return torch.load(root / (stage + ".pt"), map_location="cpu", weights_only=True)


def model_of(stage):
    if stage == "final":
        return pk.params(dest / "model.ply")
    cp = get_params(stage)
    m = {k: v.cuda() for k, v in cp.items()}
    return dict(
        means=m["means"],
        quats=m["quats"],
        scales=m["scales"].exp(),
        opacities=m["opacities"].sigmoid(),
        colors=torch.cat([m["sh0"], m["shN"]], 1),
        sh_degree=3,
    )


def panel(name, model):
    scores = {}
    bodies = []
    details = []
    orbs = []
    for v in hold:
        i = no(v)
        mask = cv.imread(v["mask"], 0).astype("f") / 255
        src = np.uint8(
            cv.imread(v["image"]) * mask[..., None]
            + 122.4 * (1 - mask[..., None])
            + 0.5
        )
        if model is None:
            im = src
        else:
            rgb, a = raster(model, np.linalg.inv(v["c2w"]), v["K"], W, H)
            im = bgr(rgb)
            scores[i] = metric(v, im, a.cpu().numpy(), src, mask)
        bodies.append(cv.resize(im, (216, 432), interpolation=cv.INTER_AREA))
        if i in eyes:
            x = int(np.mean([z[0] for z in eyes[i]]))
            details.append(im[195:372, x - 122 : x + 122])
        if i in hands:
            x, y = hands[i]
            orbs.append(im[y - 73 : y + 73, x - 122 : x + 122])
    summary = {
        k: float(np.mean([r[k] for r in scores.values() if k in r]))
        for k in sorted({k for row in scores.values() for k in row})
    }
    label = name.replace("/", "-")
    cv.imwrite(
        str(qa / (label + "-body.png")),
        np.vstack([np.hstack(bodies[:4]), np.hstack(bodies[4:])]),
    )
    for tag, tiles in [("eyes", details), ("hands", orbs)]:
        if tiles:
            cv.imwrite(str(qa / (label + "-" + tag + ".png")), np.vstack(tiles))
    if model is not None:
        result = dict(
            stage=name, points=len(model["means"]), metrics=summary, frames=scores
        )
        write(qa / (label + "-validation.json"), result)
        print(name, len(model["means"]), {k: round(v, 4) for k, v in summary.items()})
        return result


if __name__ == "__main__":
    with torch.no_grad():
        for stage in sys.argv[1:]:
            panel(stage, model_of(stage) if stage != "source" else None)
