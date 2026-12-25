"""Regression checks for interrupted stages and safe offline exports."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import export_html, reconstruct


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def stage(self, name, steps, source_steps):
        dest = self.root / "turntable" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "settings.json").write_text(
            json.dumps(dict(steps=steps, source_steps=source_steps))
        )
        for file in ("dataset.json", "samples.json", f"params_{steps - 1}.pt"):
            (dest / file).write_bytes(b"test")
        return dest

    def test_resume(self):
        base = self.root / "turntable/base"
        base.mkdir(parents=True)
        (base / "person.ply").touch()
        for aligned, dense, expected in [
            (1200, 0, ["aligned", "dense"]),
            (2400, 1666, ["dense"]),
            (2400, 3332, []),
        ]:
            self.stage("aligned", aligned, 6000)
            if dense:
                self.stage("dense", dense, 2400)
            with patch.object(reconstruct, "run") as run:
                reconstruct.train(self.root)
                self.assertEqual([c.args[3].name for c in run.call_args_list], expected)

    def test_reject_incomplete_output(self):
        dest = self.stage("dense", 3332, 2400)
        (dest / "params_3331.pt").unlink()
        with self.assertRaises(ValueError):
            reconstruct.registration_complete(dest, 3332, 2400)

    def test_protect_inputs(self):
        model, config = self.root / "model.ply", self.root / "view.json"
        model.write_bytes(b"original")
        config.write_text("{}")
        alias = self.root / "alias"
        alias.symlink_to(model)
        link = self.root / "link"
        link.hardlink_to(config)
        for path in (model, config, alias, link):
            with self.assertRaisesRegex(ValueError, "overwrite"):
                export_html.build(model, config, path, "test")
        self.assertEqual(model.read_bytes(), b"original")
        self.assertEqual(config.read_text(), "{}")

    def test_camera(self):
        config = self.root / "view.json"
        original = json.loads((export_html.ROOT / "records/view.json").read_text())
        with patch.object(
            export_html, "count_vertices", return_value=original["gaussians"]
        ):
            for bad in ([0, "camera", 0], [0, 1], [0, 0, float("inf")]):
                config.write_text(json.dumps(dict(original, center=bad)))
                with self.assertRaises(ValueError):
                    export_html.camera_pose(self.root / "model.ply", config)
        self.assertIn(r"\u003c", export_html.html_start("test", {"label": "x<y"}))


if __name__ == "__main__":
    unittest.main()
