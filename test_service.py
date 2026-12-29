import unittest

from fastapi.testclient import TestClient

from service import create


class Stub:
    def route(self, s):
        if s == "fail":
            raise ValueError(s)
        return "review", "risk"


class CheckAPI(unittest.TestCase):
    def test_api(self):
        with TestClient(create(Stub)) as c:
            self.assertTrue(c.get("/health").json()["ready"])
            for text in ("", "가" * 201):
                self.assertEqual(c.post("/route", json={"text": text}).status_code, 422)
            self.assertEqual(c.post("/route", json={"text": "fail"}).status_code, 503)
            self.assertEqual(
                c.post("/route", json={"text": "테스트"}).json()["label"], "review"
            )
            self.assertEqual(
                c.get("/metrics").json()["counts"], {"errors": 1, "ok": 1, "review": 1}
            )
