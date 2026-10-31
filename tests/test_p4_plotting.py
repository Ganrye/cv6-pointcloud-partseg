"""P4 plot checks use temporary synthetic exports, never formal result folders."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import plot_p4_cases as plotting


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class P4PlotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="p4_plot_test_")
        self.root = Path(self.temporary.name)
        self.identity = "02691156/synthetic-test-only"
        self.points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        self.truth = np.array([0, 0, 1, 1], dtype=np.int32)
        self.first = self.make_evaluation("XYZ", False, np.array([0, 0, 0, 1], dtype=np.int32))
        self.second = self.make_evaluation("Normals", True, self.truth.copy())
        self.case = {"case_id": "TEST01", "object_id": self.identity,
                     "category": "Airplane", "selection_role": "synthetic_test_only"}
        self.cases = self.root / "synthetic_cases.csv"
        write_csv(self.cases, [self.case])

    def tearDown(self):
        self.temporary.cleanup()

    def make_evaluation(self, name, normal, prediction):
        directory = self.root / name
        export = directory / "all_predictions"
        export.mkdir(parents=True)
        np.savez_compressed(export / "000000.npz", points=self.points, truth=self.truth, prediction=prediction)
        sampling = {"method": "synthetic-test", "seed": 42, "npoints": 4, "replace": True}
        config = {"status": "completed", "phase": "test", "legacy_checkpoint": False,
                  "checkpoint": {"selection_split": "val", "sha256": "test-only"}, "eval_sampling": sampling,
                  "args": {"normal": normal, "num_votes": 1},
                  "data": {"membership_sha256": {"test": "synthetic-test-split"}}}
        metrics = {"run_id": name, "eval_sampling": sampling, "checkpoint_sha256": "test-only"}
        for filename, value in (("config.json", config), ("metrics.json", metrics)):
            (directory / filename).write_text(json.dumps(value), encoding="utf-8")
        write_csv(export / "manifest.csv", [{"object_id": self.identity, "category": "Airplane", "file": "000000.npz"}])
        result = plotting.part_metrics(self.truth, prediction, plotting.PARTS["Airplane"])
        write_csv(directory / "per_shape.csv", [{"object_id": self.identity, "category": "Airplane",
                  "points": 4, "accuracy": result["accuracy"], "iou": result["shape_iou"]}])
        return directory

    def load_pair(self):
        return plotting.load_evaluation(self.first), plotting.load_evaluation(self.second)

    def test_double_absence_and_missing_part_conventions(self):
        result = plotting.part_metrics(self.truth, np.array([0, 0, 0, 1]), [0, 1, 2])
        self.assertAlmostEqual(result["shape_iou"], 13 / 18)
        self.assertEqual(result["parts"][2]["iou"], 1.0)
        result = plotting.part_metrics(self.truth, np.array([0, 0, 2, 1]), [0, 1, 2])
        self.assertEqual(result["parts"][2]["iou"], 0.0)

    def test_integer_and_legal_label_checks(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            plotting.part_metrics(self.truth.astype(float), self.truth, [0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "illegal part"):
            plotting.part_metrics(self.truth, np.array([0, 0, 49, 1]), [0, 1, 2, 3])

    def test_reject_changed_point_order(self):
        file = self.second / "all_predictions/000000.npz"
        np.savez_compressed(file, points=self.points[::-1], truth=self.truth, prediction=self.truth)
        first, second = self.load_pair()
        with self.assertRaisesRegex(ValueError, "not exactly aligned"):
            plotting.prepare_case(self.case, first, second)

    def test_reject_recorded_score_mismatch(self):
        file = self.first / "per_shape.csv"
        rows = plotting.read_csv(file)
        rows[0]["iou"] = 1.0
        write_csv(file, rows)
        first, second = self.load_pair()
        with self.assertRaisesRegex(ValueError, "recorded iou"):
            plotting.prepare_case(self.case, first, second)

    def test_reject_inconsistent_checkpoint_provenance(self):
        path = self.first / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        metrics["checkpoint_sha256"] = "different-checkpoint"
        path.write_text(json.dumps(metrics), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Checkpoint hashes differ"):
            plotting.load_evaluation(self.first)

    def test_reject_manifest_path_escape(self):
        first, _ = self.load_pair()
        first["manifest"][self.identity]["file"] = "../../outside.npz"
        with self.assertRaisesRegex(ValueError, "escapes"):
            plotting.load_prediction(first, self.identity, "Airplane")

    def test_reject_differing_protocol(self):
        first, second = self.load_pair()
        second["sampling"] = {**second["sampling"], "seed": 7}
        with self.assertRaisesRegex(ValueError, "sampling protocols"):
            plotting.validate_protocol(first, second)
        first, second = self.load_pair()
        second["config"]["args"]["num_votes"] = 3
        with self.assertRaisesRegex(ValueError, "num_votes"):
            plotting.validate_protocol(first, second)

    def test_reject_duplicate_case_ids_and_no_partial_output(self):
        write_csv(self.cases, [self.case, self.case])
        output = self.root / "output"
        with self.assertRaisesRegex(ValueError, "duplicate case_id"):
            plotting.render_cases(self.first, self.second, self.cases, output, dpi=72)
        self.assertFalse(output.exists())

    def test_end_to_end_png_and_record_are_real_outputs(self):
        output = self.root / "temporary_synthetic_output"
        manifest = plotting.render_cases(self.first, self.second, self.cases, output, dpi=72)
        image = output / "TEST01_Airplane_comparison.png"
        self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        pixels = plotting.plt.imread(image)
        self.assertEqual(pixels.shape[:2], (612, 1224))
        self.assertTrue(manifest["checks"]["exact_point_and_gt_alignment"])
        record = manifest["cases"][0]
        self.assertEqual(record["image_sha256"], plotting.file_sha256(image))
        self.assertEqual(len(record["drawing"]["views"]), 2)
        self.assertGreater(record["delta_iou_pp"], 0)
        self.assertEqual(record["changes"]["wrong_to_right"], 1)
        self.assertEqual(len(plotting.read_csv(output / "rendered_cases.csv")), 1)
        with self.assertRaises(FileExistsError):
            plotting.render_cases(self.first, self.second, self.cases, output, dpi=72)

    def test_single_view_slide_dimensions_and_metadata(self):
        output = self.root / "temporary_synthetic_slide"
        manifest = plotting.render_cases(self.first, self.second, self.cases, output,
                                         dpi=72, single_view=True)
        image = output / "TEST01_Airplane_comparison.png"
        self.assertEqual(plotting.plt.imread(image).shape[:2], (306, 1224))
        drawing = manifest["cases"][0]["drawing"]
        self.assertEqual(len(drawing["views"]), 1)
        self.assertEqual(drawing["figure_inches"], [17, 4.25])

    def test_compact_strip_and_caption_requirement(self):
        output = self.root / "temporary_synthetic_compact"
        manifest = plotting.render_cases(self.first, self.second, self.cases, output,
                                         dpi=72, single_view=True, compact=True)
        pixels = plotting.plt.imread(output / "TEST01_Airplane_comparison.png")
        self.assertAlmostEqual(pixels.shape[1] / pixels.shape[0], 17 / 2.55, delta=0.05)
        drawing = manifest["cases"][0]["drawing"]
        self.assertTrue(drawing["compact"])
        self.assertFalse(drawing["caption_in_image"])
        self.assertTrue(drawing["caption_requirement"])
        self.assertEqual(manifest["renderer_sha256"], plotting.file_sha256(Path(plotting.__file__)))

    def test_compact_rejects_two_view_request(self):
        with self.assertRaisesRegex(ValueError, "single-view"):
            plotting.render_cases(self.first, self.second, self.cases,
                                  self.root / "never_created", compact=True)

    def test_custom_preselected_basis_is_preserved(self):
        basis = "Preselected by category and file order before inference; Chair display selected by category"
        case = {**self.case, "selection_role": "preselected_file_order", "selection_basis": basis}
        first, second = self.load_pair()
        prepared = plotting.prepare_case(case, first, second)
        self.assertEqual(prepared["selection_basis"], basis)
        self.assertEqual(prepared["frozen_selection_role"], "preselected_file_order")


if __name__ == "__main__":
    unittest.main()
