"""Tests only use disposable synthetic archives."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import portable as p, demo_runtime as boot


class DemoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.raw = self.root / "data/raw/osv5m"
        self.park = self.root / "data/GeoAI-Review-Train-01-04"
        self.demo = self.root / "bundle"
        self.project = self.root / "source"
        self.raw.mkdir(parents=True)
        self.files = {}
        for i in range(6):
            name = p.relative(i)
            file = self.raw / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(bytes([i]) * 16)
            self.files[name] = dict(bytes=16, sha256=p.digest(file))
        self.test = self.raw / "images/test/04.zip"
        self.test.parent.mkdir()
        self.test.write_bytes(b"test archive")
        for folder in (self.project, self.demo):
            for name in (p.LAYERS, "models/osv5m/pytorch_model.bin", "models/street/yolox_s.onnx"):
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
        self.enterContext(
            patch.multiple(p, RAW=self.raw, PARK=self.park, ROOT=self.project, FILES=self.files)
        )
        self.check = self.enterContext(patch.object(p, "check"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_park_restore(self):
        p.move_archives(self.demo)
        self.check.assert_called_once_with(self.demo)
        self.assertEqual(
            sorted(f.name for f in self.park.iterdir()), ["01.zip", "02.zip", "03.zip", "04.zip"]
        )
        self.assertEqual(self.test.read_bytes(), b"test archive")
        for i in (0, 5):
            self.assertTrue((self.raw / p.relative(i)).is_file())
        p.move_archives(self.demo, restore=True)
        self.assertEqual(p.plan_moves(restore=True), [])
        self.assertEqual(len(p.plan_moves()), 4)

    def test_corruption_blocks_all_moves(self):
        (self.raw / p.relative(4)).write_bytes(b"x" * 16)
        with self.assertRaises(ValueError):
            p.move_archives(self.demo)
        self.assertFalse(self.park.exists())
        self.assertTrue((self.raw / p.relative(1)).is_file())

    def test_conflict_and_stale_export(self):
        self.park.mkdir()
        target = self.park / "03.zip"
        target.write_bytes(b"private")
        with self.assertRaises(ValueError):
            p.move_archives(self.demo)
        self.assertEqual(target.read_bytes(), b"private")
        (self.demo / p.LAYERS).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "different weights"):
            p.move_archives(self.demo)
        self.assertTrue((self.raw / p.relative(2)).is_file())

    def test_failed_demo_blocks_park_but_allows_restore(self):
        p.move_archives(self.demo)
        self.check.side_effect = RuntimeError("demo failure")
        p.move_archives(self.demo, restore=True)
        with self.assertRaises(RuntimeError):
            p.move_archives(self.demo)
        self.assertEqual(len(p.plan_moves()), 4)

    def test_rollback(self):
        rename = Path.rename

        def interrupt(src, dst):
            if dst.name == "03.zip":
                raise PermissionError("file busy")
            return rename(src, dst)

        with patch.object(Path, "rename", interrupt), self.assertRaises(PermissionError):
            p.move_archives(self.demo)
        self.assertEqual(len(p.plan_moves()), 4)
        self.assertEqual(p.plan_moves(restore=True), [])

    def test_existing_folder_preserved(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            p.build(self.demo)
        self.assertTrue((self.demo / p.LAYERS).is_file())

    def test_windows_launchers(self):
        with patch.object(p, "WINDOWS", True):
            p.launchers(self.demo)
        start = (self.demo / "Start GeoAI.cmd").read_bytes()
        check = (self.demo / "Check GeoAI.cmd").read_bytes()
        self.assertIn(b'"%~dp0runtime\\python.exe" -I -B -S', start)
        self.assertNotIn(b"--check", start)
        self.assertIn(b"--check", check)
        self.assertNotIn(b"uv run", start)

    def test_manifest_damage(self):
        (self.demo / "bundle.json").write_text(
            json.dumps({"version": 1, "files": {p.LAYERS: "incorrect"}})
        )
        with self.assertRaisesRegex(ValueError, "Changed or missing"):
            boot.verify(self.demo, self.demo)

    def test_compare(self):
        a = dict(epoch=2, objects=["car"], original=[4.0, 179.99999], tuned=[42.0, 60.0])
        boot.compare(a, dict(a, original=[4.0, -179.99999]))
        with self.assertRaises(ValueError):
            boot.compare(a, dict(a, tuned=[40.0, 60.0]))
        with self.assertRaises(ValueError):
            boot.compare(a, dict(a, epoch=1))

    def test_browser_opens_after_successful_startup_only(self):
        import asyncio
        from types import SimpleNamespace
        import uvicorn

        def run(server):
            self.assertEqual(server.config.host, "127.0.0.1")
            self.assertEqual(server.config.port, 0)
            asyncio.run(server.startup())

        async def startup(server, sockets=None):
            server.servers = [
                SimpleNamespace(sockets=[SimpleNamespace(getsockname=lambda: ("127.0.0.1", 54321))])
            ]
            server.started = True

        with (
            patch("ml.inference.engine.models", return_value=(None, object(), 2)),
            patch.object(uvicorn.Server, "run", run),
            patch.object(uvicorn.Server, "startup", startup),
            patch("webbrowser.open") as opened,
        ):
            boot.launch()
            opened.assert_called_once_with("http://127.0.0.1:54321/")
            opened.reset_mock()
            with patch.object(uvicorn.Server, "startup"):
                boot.launch()
            opened.assert_not_called()

    def test_upload_only_export(self):
        from backend.app import explorer

        with patch.object(explorer, "PHOTOS", self.root / "missing.zip"):
            self.assertEqual(p.examples(self.demo), ([], None, None))
        self.assertFalse((self.demo / "demo-data").exists())
