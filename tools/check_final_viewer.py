"""Smoke-check the shipped Dorm5 release with the Python standard library."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import Request, urlopen


BUNDLE = Path(__file__).resolve().parents[1] / "통합파일"
ASSETS = "/pipeline-assets/"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(256 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


@contextmanager
def running_demo(entry):
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as log:
        ready = Path(tmp) / "ready.json"
        args = [sys.executable, "-B", entry, "--port", "0", "--ready", ready]
        with subprocess.Popen(args, stdout=log, stderr=log) as server:
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if server.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read().decode(errors="replace"))
                    try:
                        url = read_json(ready)["url"]
                        break
                    except (FileNotFoundError, json.JSONDecodeError):
                        time.sleep(0.05)
                else:
                    raise TimeoutError("Demo did not report its local address")
                yield url
            finally:
                if server.poll() is None:
                    server.terminate()


class FinalViewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = read_json(BUNDLE / "RELEASE.json")
        cls.records = read_json(BUNDLE / "MANIFEST.json")["files"]
        cls.files = {r["path"]: r for r in cls.records}

    def test_distribution(self):
        self.assertEqual(len(self.files), len(self.records), "duplicate manifest entry")
        for name, record in self.files.items():
            path = BUNDLE / name
            self.assertTrue(path.resolve().is_relative_to(BUNDLE), name)
            self.assertEqual(path.stat().st_size, record["bytes"], name)
            with path.open("rb") as src:
                self.assertEqual(sha256(src), record["sha256"], name)

    def test_pipeline_version(self):
        cli = BUNDLE / self.release["full_pipeline_entry"]
        output = subprocess.check_output([sys.executable, "-B", cli, "--version"],
                                         text=True, timeout=10)
        self.assertEqual(output.strip(), self.release["verification"]["version"])

    def test_portable_demo(self):
        with running_demo(BUNDLE / self.release["portable_viewer_entry"]) as base:
            with urlopen(base + "/release.json", timeout=10) as response:
                release = json.load(response)
            self.assertEqual(release, self.release)
            self.assertEqual(release["version"], release["viewer_revision"]["version"])
            with urlopen(base + "/api/pipeline", timeout=10) as response:
                manifest = json.load(response)
            self.assertEqual(manifest, read_json(BUNDLE / "demo/manifest.json"))
            self.check_http_assets(base, manifest)
            self.check_views(base, manifest)

    def check_http_assets(self, base, manifest):
        routes = {ASSETS + name: "demo/" + name for name in manifest["assets"]}
        app = "code/apps/autotour360/"
        routes.update({"/" + name: app + name for name in self.release["demo"]["app_assets"]})
        routes["/"] = app + "pipeline.html"
        for route, name in routes.items():
            with self.subTest(route=route):
                record = self.files[name]
                method = "HEAD" if name.endswith(".bin") else "GET"
                with urlopen(Request(base + route, method=method), timeout=10) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(int(response.headers["Content-Length"]), record["bytes"])
                    if method == "GET":
                        self.assertEqual(sha256(response), record["sha256"])

    def check_views(self, base, manifest):
        capture, = manifest["captures"]
        self.assertEqual(capture["id"], "dorm5")
        order = capture["tour_order"]
        views = capture["views"]
        self.assertEqual(len(views), 10)
        self.assertEqual(len(set(order)), 10)
        self.assertCountEqual(order, [view["id"] for view in views])
        assets = {ASSETS + name for name in manifest["assets"]}
        image_hashes = set()
        image_types = (
            ("image", "display-images", "output_sha256"),
            ("original_image", "dorm5/images", "original_sha256"),
        )
        for view in views:
            for key, folder, digest in image_types:
                route = view[key]
                self.assertIn(route, assets, view["id"])
                self.assertEqual(route, f"{ASSETS}{folder}/{view['id']}.png")
                actual = self.files["demo/" + route[len(ASSETS):]]["sha256"]
                self.assertEqual(actual, view["image_provenance"][digest], route)
                image_hashes.add(actual)
            self.assertIn(view["thumbnail"], assets)
        self.assertEqual(len(image_hashes), 20, "each stop needs distinct cleaned and original images")

        overlay_url = manifest["keypoint_changes"]["url"]
        self.assertIn(overlay_url, assets)
        with urlopen(base + overlay_url, timeout=10) as response:
            overlay = json.load(response)
        overlays = overlay["captures"]["dorm5"]["views"]
        self.assertCountEqual([view["viewpoint_id"] for view in overlays], order)
        locations = []
        for view in overlays:
            point = view["viewpoint_id"]
            stop = order.index(point) + 1
            for item in view["items"]:
                self.assertEqual(item["correspondence"]["status"], "supported", point)
                self.assertEqual(item["frame_binding"]["selected_viewpoint_id"], point)
                self.assertEqual(item["frame_binding"]["current_anchor_id"], f"dorm5-K{stop:02d}")
                self.assertTrue(item["angular_samples"], point)
                locations.append((stop, item["id"]))
        self.assertCountEqual(locations, [(6, "CH-01"), (9, "CH-02")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
