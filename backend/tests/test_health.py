import unittest

import httpx

from backend.app.main import app


class TestAPI(unittest.IsolatedAsyncioTestCase):
    async def test_health(self):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["service"], "GeoAI")
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["packages"]["fastapi"])
        self.assertTrue(body["packages"]["pillow"])
