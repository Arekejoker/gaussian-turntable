"""Freeze point centers after splitting and optimize texture from the full-body orbit."""

import align
import fit
import torch
from shared import (
    T,
    data,
    grid,
    no,
    project_camera,
    raster,
    resample,
    root,
    training,
    write,
)
from torch.nn import functional as F
from validate import get_params, model_of


def target(v, m):
    im, mask = data(v)
    x0, x1, y0, y1 = torch.load(
        root / "observations" / f"{no(v):03}.pt", weights_only=True, map_location="cpu"
    )["crop"]
    h, w = y1 - y0, x1 - x0
    E, K = project_camera(v)
    K[0, 2] -= x0
    K[1, 2] -= y0
    im = im[y0:y1, x0:x1]
    mask = mask[y0:y1, x0:x1, None]
    pred, alpha = raster(m, E.cpu().numpy(), K.cpu().numpy(), w, h)
    a = alpha[..., None]
    ref = torch.cat([pred, a * 0.72], -1)
    raw = torch.cat([im * mask + 0.48 * (1 - mask), mask * 0.72], -1)
    flow = align.solve(ref, raw)
    with torch.no_grad():
        px = flow[0].permute(1, 2, 0)
        unit = grid(h, w)
        scale = T([2 / w, 2 / h])
        reverse = resample(flow[1:2], (unit + px * scale)[None])[0].permute(1, 2, 0)
        err = (reverse + px).norm(dim=-1, keepdim=True)
        length = px.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        uv = unit + px * (7 * torch.tanh(length / 7) / length) * scale
        feed = torch.cat([im, mask], -1)
        sample = (
            resample(feed.permute(2, 0, 1)[None], uv[None], "bicubic")[0]
            .permute(1, 2, 0)
            .clamp(0.0, 1.0)
        )
        signal = sample[:, :, :3].mean(-1, True)

        def box(g, k):
            return F.avg_pool2d(g.permute(2, 0, 1)[None], k, 1, k // 2)[0].permute(
                1, 2, 0
            )

        texture = box((signal - box(signal, 7)).abs(), 9)
        aligned = sample[:, :, 3:4]
        # Discount uncertain contour correspondence. Prioritize naturally sharp observations.
        certainty = 1.0 / (1.0 + (err / 1.3) ** 2 + (length / 7) ** 2)
        wt = (0.18 + 0.82 * certainty) * (
            1.0 + (texture * 42).clamp(0, 4) * a * aligned
        )
        o = dict(
            frame=no(v),
            E=E,
            K=K,
            width=w,
            height=h,
            weight=wt,
            rgb=sample[:, :, :3].contiguous(),
            mask=((aligned - 0.14) / 0.72).clamp(0, 1),
        )
        return o


def run():
    name = "balanced/epoch36"
    views = training()
    torch.manual_seed(563)
    m = model_of(name)
    obs = []
    for i, v in enumerate(views):
        obs.append(target(v, m))
        if i % 20 == 0:
            print(i, "observations ready", flush=True)
    del m
    p = {k: v.cuda() for k, v in get_params(name).items()}
    p = fit.split(p, obs, 56000)
    rates = {
        "sh0": 0.009,
        "shN": 0.0016,
        "scales": 0.0023,
        "opacities": 0.022,
        "quats": 0.0014,
    }
    p = {k: torch.nn.Parameter(v, requires_grad=k in rates) for k, v in p.items()}
    opt = torch.optim.Adam(
        [dict(params=[p[k]], lr=rate) for k, rate in rates.items()],
        eps=1.0e-12,
        fused=True,
    )
    epochs = 16
    sched = torch.optim.lr_scheduler.ExponentialLR(
        opt, 0.12 ** (1 / (len(obs) * epochs))
    )
    visits = {no(v): 0 for v in views}
    for ep in range(1, epochs + 1):
        loss = 0
        for i in torch.randperm(len(obs)).tolist():
            o = obs[i]
            visits[o["frame"]] += 1
            err, _ = fit.loss(p, o, finest=True)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
            sched.step()
            loss += err.detach()
            with torch.no_grad():
                p["scales"].clamp_(-9.5, -4.25)
        assert torch.isfinite(loss)
        print(ep, "loss", float(loss) / len(obs), flush=True)
        if ep in (8, 16):
            path = root / "balanced" / f"texture{ep}"
            torch.save(
                {k: v.detach().cpu() for k, v in p.items()}, path.with_suffix(".pt")
            )
            write(
                path.with_suffix(".json"),
                dict(
                    source=name,
                    steps=len(views) * ep,
                    views=visits,
                    epochs=ep,
                    points=len(p["means"]),
                    rates=rates,
                ),
            )


if __name__ == "__main__":
    run()
