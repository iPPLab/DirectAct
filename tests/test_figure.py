"""Keep the README animation tied to the paper figure and reported results."""
import hashlib
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


MEDIA = Path(__file__).resolve().parents[1] / "docs/media"


class PaperFigureTest(unittest.TestCase):
    def test_highlights_link_to_unmodified_full_demo(self):
        record = json.loads((MEDIA / "web-provenance.json").read_text())
        preview, full = record["loop_preview"], record["full_video"]
        for item in (preview, full):
            data = (MEDIA / item["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])
        self.assertEqual((full["width"], full["height"]), (1920, 1080))
        self.assertEqual((preview["width"], preview["height"]), (1280, 720))
        self.assertEqual(preview["sampling_fps"], 30)
        self.assertAlmostEqual(preview["duration_ms"], 20000, delta=50)
        self.assertLess(preview["bytes"], 10 * 1024**2)
        self.assertEqual(full["sha256"], record["video_source"]["sha256"])
        self.assertEqual(full["frame_count"], 4882)
        clips = preview["source_intervals_seconds"]
        self.assertEqual(list(clips), ["bracket", "insertion", "basket", "stacking"])
        for pair in clips.values():
            self.assertEqual(set(pair), {"FlowMatching", "DirectAct"})
            for start, end in pair.values():
                self.assertAlmostEqual(end - start, 5)
                self.assertGreaterEqual(start, 0)
                self.assertLessEqual(end, full["container_duration_seconds"])
        for file, prefix in (("README.md", "docs/"), ("README_zh.md", "docs/"), ("docs/DEMO.md", "")):
            page = (MEDIA.parents[1] / file).read_text()
            self.assertIn(f"]({prefix}media/{preview['file']})]({prefix}media/{full['file']})", page)

    def test_source_and_web_dimensions(self):
        spec = json.loads((MEDIA / "specs/method-animation.json").read_text())
        source = (MEDIA / spec["source"]).read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(), spec["source_sha256"])
        still = ET.parse(MEDIA / "method-web.svg").getroot()
        self.assertEqual(still.get("viewBox"), f"0 0 {spec['width']} {spec['height']}")
        for item in json.loads((MEDIA / "provenance.json").read_text())["figures"]:
            digest = hashlib.sha256((MEDIA / item["file"]).read_bytes()).hexdigest()
            self.assertEqual(digest, item["source_sha256"])

    def test_paper_bars_and_labels(self):
        paper = ET.parse(MEDIA / "specs/figure1-source.svg").getroot()
        still = ET.parse(MEDIA / "method-web.svg").getroot()
        results = json.loads((MEDIA / "web-results.json").read_text())
        timing = {row["setting"]: row for row in results["latency"]}
        success = {row["method"]: row for row in results["success"]}
        # Use the legend to find the twelve filled bars, excluding the
        # background outlines used during the reveal.
        keys = ("x", "y", "width", "height")
        bars = [node for node in still if node.get("width") == "48"
                and node.get("fill") in (paper[308].get("fill"), paper[310].get("fill"))]
        self.assertEqual(len(bars), 12)
        for i, (name, metric) in enumerate([
            ("RoboTwin", "robotwin_average"), ("LIBERO", "libero"), ("Franka", "franka")
        ]):
            base = 321 + i * 11
            values = [success[m][metric] for m in ("FlowMatching", "DirectAct")]
            values.extend(timing[name][m + "_expert_ms"] for m in ("fm", "directact"))
            for j, offset in enumerate((0, 2, 5, 7)):
                original, rendered = paper[base + offset], bars[4 * i + j]
                self.assertEqual(original.get("fill"), rendered.get("fill"))
                for key in keys:
                    self.assertAlmostEqual(float(original.get(key)), float(rendered.get(key)))
                self.assertEqual(paper[base + offset + 1].text, f"{values[j]:.2f}")
