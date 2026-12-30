from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from purs.cli import build_parser


class CommandTests(unittest.TestCase):
    def test_fingerprint_uses_saved_recognition_vocabulary(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            train, test = base / "fit.csv", base / "apply.csv"
            train.write_text("name,smiles\na,CC\n", encoding="utf8")
            test.write_text("name,smiles\nb,CCO\n", encoding="utf8")
            args = parser.parse_args(["recognize", "--input-csv", str(train), "--strict",
                                      "--output-dir", str(base / "train")])
            with redirect_stdout(io.StringIO()):
                args.handler(args)
            args = parser.parse_args(["fingerprint", "--input-csv", str(test),
                                      "--output-dir", str(base / "test"),
                                      "--vocabulary", str(base / "train" / "vocabulary.json"),
                                      "--unknown", "report"])
            output = io.StringIO()
            with redirect_stdout(output):
                args.handler(args)
            self.assertIn("Samples containing unknown units: 1", output.getvalue())
            self.assertIn("Zero fingerprints: 1", output.getvalue())

    def test_graph_preparation_is_explicitly_labelled(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / "input.csv"
            path.write_text("sample_id,smiles,ue\na,CC,0.5\nb,CN,1.2\n", encoding="utf8")
            args = parser.parse_args(["graph", "build", "--input-csv", str(path), "--strict",
                                      "--output-dir", str(base / "graph"),
                                      "--target-column", "ue", "--target-unit", "cm2/V/s"])
            with redirect_stdout(io.StringIO()):
                args.handler(args)
            args = parser.parse_args(["graph", "train", "--config",
                                      str(base / "graph" / "pu_mpnn_prepare.yaml")])
            output = io.StringIO()
            with redirect_stdout(output):
                args.handler(args)
            self.assertIn("Mode: command_only", output.getvalue())
            self.assertIn("Operation: prepare_only", output.getvalue())
            self.assertNotIn("Training completed.", output.getvalue())
