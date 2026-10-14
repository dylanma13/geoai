import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image
import httpx

from backend.app.main import app
from ml.inference.locations import candidate, distance


def jpeg():
    image = Image.new("RGB", (80, 50))
    out = BytesIO()
    tags = Image.Exif()
    tags[274] = 6
    image.save(out, "JPEG", exif=tags)
    return out.getvalue()


class PredictionTest(unittest.IsolatedAsyncioTestCase):
    async def post(self, body, kind="image/jpeg"):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post("/predict", content=body, headers={"content-type": kind})

    async def test_reject_invalid(self):
        self.assertEqual((await self.post(b"")).status_code, 400)
        self.assertEqual((await self.post(b"hello")).status_code, 422)
        self.assertEqual((await self.post(b"hello", "text/html")).status_code, 415)
        with patch("backend.app.main.limit", 5):
            self.assertEqual((await self.post(b"123456")).status_code, 413)

    async def test_missing_weights(self):
        with patch("backend.app.main.ready", return_value=False):
            self.assertEqual((await self.post(jpeg())).status_code, 503)

    def test_geo(self):
        self.assertLess(distance(0, 179.9, 0, -179.9), 23)
        self.assertEqual(candidate(35.68, 139.70)["place_country"], "Japan")

    async def test_orientation_and_output(self):
        def guess(image):
            self.assertEqual(image.size, (50, 80))
            return {"default": "balanced", "balanced": {"places": [candidate(35.68, 139.70)]}}

        with (
            patch("backend.app.main.ready", return_value=True),
            patch("ml.inference.engine.locate") as model,
        ):
            model.side_effect = guess
            r = await self.post(jpeg())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["model"], "balanced")
        self.assertEqual(r.json()["candidates"][0]["longitude"], 139.70)
