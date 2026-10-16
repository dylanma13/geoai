from io import BytesIO
import unittest
from unittest.mock import patch

import httpx
from PIL import Image

from backend.app import studio


class StudioTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=studio.app), base_url="http://127.0.0.1:8011"
        )
        out = BytesIO()
        Image.new("RGB", (90, 50)).save(out, "PNG")
        self.photo = out.getvalue()
        self.headers = {"content-type": "image/png", "origin": "http://127.0.0.1:8011"}

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_local_resources(self):
        for page in ("/", "/earth.svg", "/globe.js", "/health"):
            self.assertEqual((await self.client.get(page)).status_code, 200)
        self.assertEqual(
            (await self.client.get("/", headers={"host": "example.org"})).status_code, 400
        )

    async def test_health_distinguishes_heads_from_reference_models(self):
        with patch.object(studio.engine, "has_reference_models", return_value=False):
            response = await self.client.get("/health")
        self.assertFalse(response.json()["references_present"])
        self.assertIn("export_present", response.json())

    async def test_reject(self):
        for headers, status in [
            ({"origin": "http://example.org"}, 403),
            ({"content-type": "text/html"}, 415),
        ]:
            response = await self.client.post(
                "/predict", content=self.photo, headers=self.headers | headers
            )
            self.assertEqual(response.status_code, status)
        for body, status in [(b"", 400), (b"invalid", 422)]:
            response = await self.client.post("/predict", content=body, headers=self.headers)
            self.assertEqual(response.status_code, status)
        with patch.object(studio, "limit", 2):
            response = await self.client.post("/predict", content=self.photo, headers=self.headers)
            self.assertEqual(response.status_code, 413)
        self.assertFalse(studio.gate.locked())

    async def test_optional_failure_still_returns_coordinates(self):
        with (
            patch.object(studio, "ready", return_value=True),
            patch.object(studio.engine, "locate", return_value={"original": {"places": [1]}}),
            patch.object(studio, "detector", side_effect=ValueError()),
            patch.object(studio, "inspect_signs", return_value={"language": {"name": "Uncertain"}}),
        ):
            response = await self.client.post(
                "/predict?text=true&objects=true", content=self.photo, headers=self.headers
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["warnings"]), 1)
        self.assertIn("signs", response.json())
        self.assertEqual(response.json()["original"]["places"], [1])
