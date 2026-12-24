"""Estimate a nonuniform orbit for the full-length video, before any RGB fitting."""

import hull as b
from hull import Image, json, np, torch
from torch.nn.functional import max_pool2d

root = b.root
t = b.work
f, pitch, dx = json.loads((t / "choice.json").read_text())
torch.ones(1, device="cuda")
data = json.loads((root / "angles.json").read_text())
data["training"][0]["frame"] = 0
sequence = sorted(data["training"] + data["extra"], key=lambda v: v["frame"])
base = np.array([s["frame"] for s in data["training"]])
frames = np.array([s["frame"] for s in sequence])
fixed = np.array([v["yaw"] for v in sequence])
assert len(np.unique(frames)) == len(sequence) and not set(frames) & {
    s["frame"] for s in data["validation"]
}
ids = np.searchsorted(frames, base)
b.H, b.W = 896, 448
W, H = b.W, b.H
b.dx = dx / 2
masks = np.stack(
    [np.asarray(Image.open(b.files(s)["mask"]))[1::2, 1::2] > 127 for s in sequence]
)
M = torch.as_tensor(masks.reshape(len(sequence), -1), device="cuda")
b.n = len(ids)
b.M = M[ids]
b.ii = torch.arange(b.n, device="cuda")[:, None]


def cloud(angles):
    b.Rt = b.gpu(b.rotations(angles[ids], pitch))
    axes = [
        torch.arange(-d, d + 1, 2, device="cuda", dtype=torch.float32)
        for d in (216, 448, 216)
    ]
    blocks = []
    xyz = torch.cartesian_prod(*axes)
    for block in xyz.split(52000):
        uv, z, valid = b.projection(block, f / 2)
        blocks.append((b.M[b.ii, uv] & valid).sum(0) >= b.n - 4)
    inside = torch.cat(blocks).view(1, 1, *(len(v) for v in axes))
    surface = inside & (torch.nn.functional.max_pool3d((~inside).float(), 3, 1, 1) > 0)
    return xyz[surface.reshape(-1)]


def score(angles, pts):
    vals = []
    for j in range(0, len(sequence), 14):
        a = angles[j : j + 14]
        b.Rt = b.gpu(b.rotations(a, pitch))
        uv, z, valid = b.projection(pts, f / 2)
        m = M[j : j + 14]
        hit = torch.zeros_like(m)
        hit[b.ii[: len(a)], uv] = True
        hit = max_pool2d(hit.view(-1, 1, H, W).float(), 3, 1, 1).view(len(a), -1) > 0
        vals.append(((m & hit).sum(1) / (m | hit).sum(1)).cpu().numpy())
    return np.hstack(vals)


cur = fixed.copy()
D = np.diff(np.eye(len(cur)), 2, axis=0)
for j in range(3):
    pts = cloud(cur)
    offsets = np.arange(-6, 7) * (0.5 if j == 0 else 0.32)
    scores = np.array([score(cur + x, pts) for x in offsets])
    prior = cur - fixed
    best = (scores - 0.00022 * (prior[None, :] + offsets[:, None]) ** 2).argmax(axis=0)
    target = cur + offsets[best]
    target[0] = 0
    Q = np.eye(len(cur))
    Q[0, 0] = 80
    new = np.linalg.solve(Q + 0.55 * D.T @ D, Q @ target)
    new -= new[0]
    assert np.diff(new).min() > 0.1
    a0 = np.mean(scores[6])
    a1 = np.mean(score(new, pts))
    print(
        "iter",
        j,
        "IoU",
        a0,
        a1,
        "max shift",
        np.max(abs(new - fixed)),
        "gap",
        np.diff(np.r_[new, 360]).max(),
    )
    if a1 <= a0:
        break
    cur = new
for s, y in zip(sequence, cur):
    s["yaw"] = float(y)
for s in data["validation"]:
    s["yaw"] = float(np.interp(s["frame"], frames, cur))
(root / "refined.json").write_text(json.dumps(data, indent=2))
(t / "fit.json").write_text(
    json.dumps(
        dict(
            frames=frames.tolist(),
            initial=fixed.tolist(),
            final=cur.tolist(),
            score=score(cur, cloud(cur)).tolist(),
        ),
        indent=2,
    )
)
print(len(frames), len(data["validation"]), "degree range", cur[0], cur[-1])
