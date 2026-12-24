import plyio as pk
import torch
from gsplat.exporter import export_splats
from prune import prune
from shared import hold, initial, pre, read, training

views = training()
counts = read(initial / "samples.json")
assert set(counts) == {v["image"] for v in views}
assert set(counts.values()) == {34}
cp = torch.load(initial / "params_3331.pt", weights_only=True, map_location="cpu")
with torch.no_grad():
    p = prune(cp, views)
    export_splats(**p, format="ply", save_to=str(pre))
    m = pk.params(pre)
    assert torch.equal(p["means"], m["means"])
    print(len(p["means"]), "points,", len(views), "cameras;", len(hold), "held out")
