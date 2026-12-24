"""Balance rigid reprojections, dense correspondence and unmodified source frames."""

import argparse
import time

import cv2 as cv
import joint
import numpy as np
import torch
from fit import loss, split
from shared import data, no, pre, pre_params, read, root, sha, training, write
from torch.nn import functional as F


def targets(views):
    items = joint.observations(views, constrained=True)
    for o, v in zip(items, views):
        assert no(v) == o["frame"]
        im, mask = data(v)
        x0, x1, y0, y1 = torch.load(
            root / "observations" / f"{no(v):03}.pt",
            map_location="cpu",
            weights_only=True,
        )["crop"]
        m = mask[y0:y1, x0:x1, None]
        rgb = im[y0:y1, x0:x1].contiguous()
        gray = rgb.mean(2)
        variation = (gray - F.avg_pool2d(gray[None, None], 5, 1, 2)[0, 0]).abs() * m[
            :, :, 0
        ]
        detail = F.avg_pool2d(variation[None, None], 7, 1, 3)[0, 0]
        o["native"] = dict(
            frame=no(v),
            mask=((m - 0.18) / 0.64).clamp_(0, 1).contiguous(),
            rgb=rgb,
            weight=1 + (detail[..., None] * 19).clamp(0, 1.3),
            E=o["E"],
            K=o["K"],
            width=o["width"],
            height=o["height"],
        )
    return items


def refine(args):
    t = time.time()
    torch.manual_seed(732)
    np.random.seed(732)
    cv.setNumThreads(5)
    views = training()
    assert read(root / "alignment.json")["input_sha"] == sha(pre)
    obs = targets(views)
    f = root / args.run
    f.mkdir(exist_ok=True)
    print("timing load", round(time.time() - t, 1))
    p = split(pre_params(), obs, args.split)
    p["opacities"].clamp_(max=2.5)
    p["shN"] *= 0.975
    p = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in p.items()})
    rates = {
        "means": 0.000019,
        "scales": 0.004,
        "quats": 0.0024,
        "opacities": 0.057,
        "sh0": 0.009,
        "shN": 0.0026,
    }
    opt = torch.optim.Adam(
        [dict(params=[p[k]], lr=v) for k, v in rates.items()], eps=1e-12, fused=True
    )
    schedule = torch.optim.lr_scheduler.ExponentialLR(
        opt, 0.08 ** (1 / (len(views) * args.epochs))
    )
    visits = {no(v): 0 for v in views}
    native = dict(visits)
    phase = torch.randperm(len(views)).tolist()
    for epoch in range(1, args.epochs + 1):
        total = 0
        for j in torch.randperm(len(obs)).tolist():
            o = obs[j]
            visits[o["frame"]] += 1
            # One unmodified image out of every three visits for every camera; stagger angular coverage.
            if (phase[j] + epoch) % 3 == 0:
                o = o["native"]
                native[o["frame"]] += 1
            err, _ = loss(p, o, finest=epoch > args.epochs * 0.45)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
            schedule.step()
            total += err.detach()
            with torch.no_grad():
                p["scales"].clamp_(-9.45, -4.22)
        assert torch.isfinite(total)
        if epoch % 2 == 0 or epoch == 1:
            print(
                "epoch",
                epoch,
                round(float(total) / len(views), 6),
                "time",
                round(time.time() - t, 1),
            )
        if epoch in {args.epochs // 2, args.epochs}:
            cp = {k: v.detach().cpu() for k, v in p.items()}
            assert all(torch.isfinite(v).all() for v in cp.values())
            torch.save(cp, f / f"epoch{epoch}.pt")
            write(
                f / f"epoch{epoch}.json",
                dict(
                    source=str(pre),
                    input_sha=sha(pre),
                    views=visits,
                    native=native,
                    epochs=epoch,
                    steps=epoch * len(views),
                    rates=rates,
                    split=args.split,
                    points=len(cp["means"]),
                    seed=732,
                ),
            )
    print("complete", round(time.time() - t, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="balanced")
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--split", type=int, default=125000)
    refine(parser.parse_args())
