from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from zipfile import ZipFile

import httpx

from backend.app import explorer


class Structure(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.assets = []

    def handle_starttag(self, tag, attrs):
        info = dict(attrs)
        if "id" in info:
            self.ids.append(info["id"])
        if tag == "script":
            self.assets.append(info["src"])
        if tag == "link" and info.get("rel") == "stylesheet":
            self.assets.append(info["href"])


class ExplorerTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=explorer.app), base_url="http://127.0.0.1:8011"
        )
        explorer.available.cache_clear()

    async def asyncTearDown(self):
        explorer.available.cache_clear()
        await self.http.aclose()

    async def test_shell(self):
        page = await self.http.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("frame-ancestors 'none'", page.headers["content-security-policy"])
        shell = Structure()
        shell.feed(page.text)
        self.assertEqual(len(shell.ids), len(set(shell.ids)))
        self.assertEqual(len(shell.assets), 3)
        for path in shell.assets + ["/earth.svg", "/health"]:
            self.assertTrue(path.startswith("/"))
            self.assertEqual((await self.http.get(path)).status_code, 200)

    async def test_local_only(self):
        self.assertEqual(
            (await self.http.get("/", headers={"host": "example.test"})).status_code, 400
        )
        res = await self.http.post(
            "/predict",
            headers={"Origin": "https://example.test", "content-type": "image/jpeg"},
            content=b"image",
        )
        self.assertEqual(res.status_code, 403)
        self.assertEqual((await self.http.get("/ui/explorer.py")).status_code, 404)
        self.assertEqual((await self.http.get("/examples/other")).status_code, 404)

    async def test_no_dataset_required(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(explorer, "PHOTOS", Path(tmp) / "absent.zip"),
        ):
            self.assertEqual((await self.http.get("/examples")).json(), [])
            self.assertEqual((await self.http.get("/examples/desert")).status_code, 404)
            with patch.object(explorer.studio, "infer", return_value={"ok": True}) as infer:
                res = await self.http.post(
                    "/predict?objects=true&text=true",
                    headers={"content-type": "image/png"},
                    content=b"mock",
                )
                self.assertTrue(res.json()["ok"])
                infer.assert_called_once_with(bytearray(b"mock"), True, True)

    async def test_allowlisted_example(self):
        with TemporaryDirectory() as tmp, patch.object(explorer, "PHOTOS", Path(tmp) / "test.zip"):
            with ZipFile(explorer.PHOTOS, "w") as z:
                z.writestr(explorer.SAMPLES["street"], b"image")
                z.writestr("other.jpg", b"unlisted")
            self.assertEqual((await self.http.get("/examples")).json(), ["street"])
            self.assertEqual((await self.http.get("/examples/street")).content, b"image")
            self.assertEqual((await self.http.get("/examples/other.jpg")).status_code, 404)
