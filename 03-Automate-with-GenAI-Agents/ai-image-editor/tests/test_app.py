"""Run:  python -m unittest discover -s tests -v"""
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from app import create_app  # noqa: E402
from app.captioning import HeuristicCaptioner  # noqa: E402
from app.editing import parse_instruction  # noqa: E402

SAMPLES = ROOT / "samples"


def make_app(tmp):
    return create_app({"DATA_DIR": Path(tmp), "TESTING": True})


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.app = make_app(self.tmp)
        self.c = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def upload(self, name, caption=""):
        data = {"file": (io.BytesIO((SAMPLES / name).read_bytes()), name)}
        if caption:
            data["caption"] = caption
        r = self.c.post("/api/images", data=data, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        return r.get_json()["uploaded"][0]

    def seed_all(self):
        return {p.stem: self.upload(p.name) for p in sorted(SAMPLES.glob("*.jpg"))}


class SearchTests(Base):
    def test_natural_language_queries_rank_the_right_image_first(self):
        ids = self.seed_all()
        expect = {"sunset": "sunset_over_hills", "mountain": "mountain_peaks", "ocean": "beach_ocean_waves",
                  "green trees": "green_forest_trees", "stars at night": "starry_night_sky", "sand dunes": "desert_sand_dunes",
                  "dusk": "sunset_over_hills", "mountian": "mountain_peaks"}      # last one is a typo
        for query, stem in expect.items():
            res = self.c.get("/api/search", query_string={"q": query}).get_json()["results"]
            self.assertTrue(res, f"no results for {query!r}")
            self.assertEqual(res[0]["id"], ids[stem]["id"], f"{query!r} -> {res[0]['name']}")

    def test_user_caption_changes_search_results(self):
        a = self.upload("desert_sand_dunes.jpg")
        self.c.patch(f"/api/images/{a['id']}", json={"caption": "my cat Pixel sleeping"})
        res = self.c.get("/api/search?q=cat").get_json()["results"]
        self.assertEqual(res[0]["id"], a["id"])

    def test_search_validation(self):
        self.assertEqual(self.c.get("/api/search?q=").status_code, 422)
        self.assertEqual(self.c.get("/api/search?q=sun&k=500").status_code, 422)
        self.assertEqual(self.c.get("/api/search?q=sun&k=abc").status_code, 422)

    def test_scores_are_between_zero_and_one(self):
        self.seed_all()
        for r in self.c.get("/api/search?q=sunset").get_json()["results"]:
            self.assertTrue(0 <= r["score"] <= 1)

    def test_deleted_image_leaves_the_index(self):
        a = self.upload("sunset_over_hills.jpg")
        self.assertEqual(self.c.delete(f"/api/images/{a['id']}").status_code, 204)
        self.assertEqual(self.c.get("/api/search?q=sunset").get_json()["count"], 0)

    def test_index_survives_restart_and_self_heals(self):
        ids = self.seed_all()
        app2 = make_app(self.tmp)                      # simulate restart
        res = app2.test_client().get("/api/search?q=mountain").get_json()["results"]
        self.assertEqual(res[0]["id"], ids["mountain_peaks"]["id"])
        (Path(self.tmp) / "vectors.json").write_text("{broken json")   # corrupt the index
        app3 = make_app(self.tmp)                      # must rebuild, not crash
        res = app3.test_client().get("/api/search?q=sunset").get_json()["results"]
        self.assertEqual(res[0]["id"], ids["sunset_over_hills"]["id"])


class VersionTests(Base):
    def test_every_edit_creates_a_version_and_restore_is_non_destructive(self):
        a = self.upload("beach_ocean_waves.jpg")
        r = self.c.post(f"/api/images/{a['id']}/edit", json={"operations": [{"op": "grayscale"}]})
        self.assertEqual(r.status_code, 201)
        img = r.get_json()
        self.assertEqual(img["current_version"], 2)
        r = self.c.post(f"/api/images/{a['id']}/edit", json={"operations": [{"op": "rotate", "params": {"degrees": 90}}]})
        self.assertEqual((r.get_json()["width"], r.get_json()["height"]), (320, 480))
        r = self.c.post(f"/api/images/{a['id']}/restore", json={"version": 1})
        img = r.get_json()
        self.assertEqual(img["current_version"], 4)
        self.assertEqual(len(img["versions"]), 4)       # nothing was deleted
        self.assertEqual((img["width"], img["height"]), (480, 320))
        old = self.c.get(f"/api/images/{a['id']}/file?v=2")
        self.assertEqual(old.status_code, 200)

    def test_edit_updates_caption_and_search(self):
        a = self.upload("sunset_over_hills.jpg")
        r = self.c.post(f"/api/images/{a['id']}/edit", json={"operations": [{"op": "grayscale"}]}).get_json()
        self.assertIn("grayscale", r["caption"])
        res = self.c.get("/api/search?q=black and white").get_json()["results"]
        self.assertEqual(res[0]["id"], a["id"])

    def test_text_command(self):
        a = self.upload("green_forest_trees.jpg")
        r = self.c.post(f"/api/images/{a['id']}/edit-text", json={"instruction": "make it warmer and sharper"})
        self.assertEqual(r.status_code, 201)
        ops = [o["op"] for o in r.get_json()["interpreted"]["operations"]]
        self.assertEqual(ops, ["warm", "sharpen"])   # parser reports rules in rule order
        self.assertEqual(r.get_json()["image"]["current_version"], 2)

    def test_parser(self):
        ops, _ = parse_instruction("Make it brighter and black and white, then rotate left")
        self.assertEqual([o["op"] for o in ops], ["brightness", "grayscale", "rotate"])
        self.assertEqual(ops[2]["params"]["degrees"], -90)

    def test_state_persists_on_disk(self):
        a = self.upload("desert_sand_dunes.jpg")
        self.c.post(f"/api/images/{a['id']}/edit", json={"operations": [{"op": "sepia"}]})
        app2 = make_app(self.tmp)
        got = app2.test_client().get(f"/api/images/{a['id']}").get_json()
        self.assertEqual(got["current_version"], 2)
        self.assertEqual(got["versions"][0]["op"], "sepia")


class ErrorTests(Base):
    def err(self, resp, status, code):
        self.assertEqual(resp.status_code, status, resp.get_data(as_text=True))
        body = resp.get_json()["error"]
        self.assertEqual(body["code"], code)
        self.assertTrue(body["message"])
        return body

    def test_unknown_image(self):
        self.err(self.c.get("/api/images/img_nope"), 404, "not_found")
        self.err(self.c.post("/api/images/img_nope/edit", json={"operations": [{"op": "grayscale"}]}), 404, "not_found")

    def test_bad_uploads(self):
        r = self.c.post("/api/images", data={"file": (io.BytesIO(b"hello"), "notes.txt")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 422)
        r = self.c.post("/api/images", data={"file": (io.BytesIO(b"not an image"), "fake.png")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 422)
        self.assertIn("not a readable image", r.get_json()["error"]["message"])
        self.assertEqual(self.c.post("/api/images").status_code, 422)

    def test_mixed_upload_is_partial_success(self):
        good = (io.BytesIO((SAMPLES / "mountain_peaks.jpg").read_bytes()), "ok.jpg")
        bad = (io.BytesIO(b"zzz"), "bad.jpg")
        r = self.c.post("/api/images", data={"file": [good, bad]}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 201)
        body = r.get_json()
        self.assertEqual((len(body["uploaded"]), len(body["failed"])), (1, 1))

    def test_too_large_upload(self):
        small = create_app({"DATA_DIR": Path(self.tmp) / "x", "TESTING": True, "MAX_UPLOAD_MB": 0})
        small.extensions["image_service"].cfg.MAX_UPLOAD_MB = 0
        r = small.test_client().post("/api/images", data={"file": (io.BytesIO((SAMPLES / "mountain_peaks.jpg").read_bytes()), "a.jpg")},
                                     content_type="multipart/form-data")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.get_json()["error"]["details"]["failed"][0]["code"], "payload_too_large")

    def test_edit_validation(self):
        a = self.upload("mountain_peaks.jpg")
        url = f"/api/images/{a['id']}/edit"
        self.err(self.c.post(url, json={"operations": [{"op": "explode"}]}), 422, "validation_error")
        self.err(self.c.post(url, json={"operations": [{"op": "brightness", "params": {"factor": 99}}]}), 422, "validation_error")
        self.err(self.c.post(url, json={"operations": [{"op": "brightness", "params": {"factor": "x"}}]}), 422, "validation_error")
        self.err(self.c.post(url, json={}), 422, "validation_error")
        self.err(self.c.post(url, data="not json", content_type="text/plain"), 422, "validation_error")
        self.err(self.c.post(f"{url}-text", json={"instruction": "do the thing"}), 422, "validation_error")
        self.err(self.c.post(f"/api/images/{a['id']}/restore", json={"version": 99}), 404, "not_found")
        # failed edits must not create versions
        self.assertEqual(self.c.get(f"/api/images/{a['id']}").get_json()["current_version"], 1)

    def test_missing_file_on_disk_is_a_clean_error(self):
        a = self.upload("mountain_peaks.jpg")
        (Path(self.tmp) / "images" / a["id"] / "v1.png").unlink()
        self.err(self.c.get(f"/api/images/{a['id']}/file"), 404, "not_found")
        self.err(self.c.post(f"/api/images/{a['id']}/edit", json={"operations": [{"op": "grayscale"}]}), 404, "not_found")

    def test_corrupt_record_is_skipped_not_fatal(self):
        a = self.upload("mountain_peaks.jpg")
        b = self.upload("desert_sand_dunes.jpg")
        (Path(self.tmp) / "images" / a["id"] / "meta.json").write_text("{oops")
        app2 = make_app(self.tmp)
        ids = [i["id"] for i in app2.test_client().get("/api/images").get_json()["images"]]
        self.assertEqual(ids, [b["id"]])

    def test_unknown_route_and_method_return_json(self):
        self.err(self.c.get("/api/nothing"), 404, "not_found")
        self.err(self.c.put("/api/images"), 405, "method_not_allowed")

    def test_unexpected_exception_is_hidden_from_client(self):
        svc = self.app.extensions["image_service"]
        svc.library.list = lambda: (_ for _ in ()).throw(RuntimeError("secret internals"))
        self.app.config["PROPAGATE_EXCEPTIONS"] = False
        r = self.c.get("/api/images")
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("secret", r.get_data(as_text=True))
        self.assertIn("request_id", r.get_json()["error"])

    def test_indexing_failure_does_not_lose_the_upload(self):
        svc = self.app.extensions["image_service"]
        svc.index.store.upsert = lambda *a: (_ for _ in ()).throw(OSError("disk full"))
        a = self.upload("mountain_peaks.jpg")
        self.assertFalse(a["indexed"])
        self.assertEqual(len(self.c.get("/api/images").get_json()["images"]), 1)


class MiscTests(Base):
    def test_health_and_reindex(self):
        self.seed_all()
        h = self.c.get("/api/health").get_json()
        self.assertEqual((h["status"], h["images"]), ("ok", 6))
        r = self.c.post("/api/reindex").get_json()
        self.assertEqual(r["images"], 6)

    def test_captioner_is_sensible(self):
        cap = HeuristicCaptioner()
        self.assertIn("sunset", cap.caption(Image.open(SAMPLES / "sunset_over_hills.jpg")))
        self.assertIn("mountain", cap.caption(Image.open(SAMPLES / "mountain_peaks.jpg")))

    def test_ui_served(self):
        r = self.c.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Lightbench", r.data)
        self.assertEqual(self.c.get("/static/app.js").status_code, 200)


if __name__ == "__main__":
    unittest.main()
