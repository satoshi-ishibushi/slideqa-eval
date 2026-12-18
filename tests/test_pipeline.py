import csv
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import yaml

from src import infer, evaluate, analyze, common


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cfg = yaml.safe_load(Path("config/eval.yaml").read_text())
        self.cfg["dataset"].update(jsonl=str(root/"*.jsonl"), image_root=str(root))
        self.cfg["output"] = str(root/"runs")
        self.names = self.cfg["selected"]
        self.file = root/"qa.jsonl"
        if os.getenv("QA_FIXTURE"):
            self.file.write_bytes(Path(os.environ["QA_FIXTURE"]).read_bytes())
        else:
            rows = [dict(slide_id="s", image_path="../../../../dataset/p/slide.png",
                         qa_id=str(i), question=f"question {i}", answer="A", level=f"L{i}",
                         main_category=dict(category_id="CU", subcategory_id="CU-02"),
                         dependent_qa_ids=[str(i+1)] if i < 4 else []) for i in range(1, 5)]
            self.file.write_text(analyze.lines(rows))
        self.rows = list(map(json.loads, self.file.read_text().splitlines()))
        for row in self.rows:
            img = common.resolve_image(self.cfg["dataset"], self.file, row["image_path"])
            img.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32)).save(img)
        env = patch.dict(os.environ, SLURM_PROCID="0", SLURM_NTASKS="1")
        env.start()
        self.addCleanup(env.stop)

    def shards(self, fn, size):
        for rank in reversed(range(size)):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(size)):
                fn(self.cfg, self.names)

    @patch("src.evaluate.client")
    @patch("src.infer.load")
    def test_pipeline(self, load, client):
        load.return_value.return_value = ("Ａ。", False)
        def parse(**kw):
            verdict = kw["text_format"](correct=True, reason="test")
            return SimpleNamespace(status="completed", output_parsed=verdict,
                                   model="mock", id="mock")
        api = client.return_value.responses.parse
        api.side_effect = parse
        with self.assertRaises(FileNotFoundError):
            evaluate.run(self.cfg, self.names)
        self.shards(infer.run, 4)
        self.shards(infer.run, 2)
        self.assertEqual(load.return_value.call_count, 3 * len(self.rows))
        self.shards(evaluate.run, 3)
        self.shards(evaluate.run, 1)
        expected = sum(r["level"] in ("L1", "L2") for r in self.rows)
        self.assertEqual(api.call_count, 3 * expected)
        analyze.run(self.cfg, self.names)
        root = Path(self.cfg["output"])
        with (root/"summary.csv").open() as f:
            totals = [x for x in csv.DictReader(f) if x["axis"] == "overall"]
        self.assertEqual(len(totals), 3)
        for x in totals:
            self.assertEqual(int(x["n"]), len(self.rows))
            self.assertEqual(int(x["correct"]), expected)
        details = (root/self.names[0]/"details.jsonl").read_text().splitlines()
        self.assertIn("any_fail", {json.loads(x)["dependencies"] for x in details})
        self.cfg["inference"]["max_new_tokens"] += 1
        with self.assertRaises(FileNotFoundError):
            analyze.run(self.cfg, self.names)

    def test_duplicate(self):
        self.file.write_text(analyze.lines(self.rows * 2))
        with self.assertRaisesRegex(ValueError, "duplicate QA"):
            common.dataset(self.cfg)

    def test_metrics(self):
        row = dict(level="L4", answer="2分の1")
        pred = dict(prediction="２分の１。", hit_limit=False)
        options = self.cfg["evaluation"]
        score = evaluate.grade(options, row, pred)
        self.assertFalse(score["correct"])
        self.assertEqual(analyze.failure({**row, **pred, **score}), "format_only_candidate")
        options["levels"]["L4"] = "normalized"
        self.assertTrue(evaluate.grade(options, row, pred)["correct"])

    def test_missing_dependency(self):
        row = dict(slide_id="s", image="p", dependent_qa_ids=["x"])
        self.assertEqual(analyze.dependencies(row, {}), "missing")
        self.assertEqual(analyze.dependencies(row, {("s", "p", "x"): True}), "all_pass")

    def test_escape(self):
        with self.assertRaises(ValueError):
            common.resolve_image(self.cfg["dataset"], self.file, "../other.png")
