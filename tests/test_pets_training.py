import io
import json
import tempfile
import tokenize
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from coursework.pets_training.data import audit_catalog, inspect_pair, load_catalog, make_plans
from coursework.pets_training.runner import load_config
from coursework.pets_training.segmentation import (
    confusion, evaluate, mask_to_segments, materialize_split, paired_bootstrap,
    perturb, prepare_yolo, rasterize_segments, scores, semantic_prediction,
)


ROOT = Path(__file__).resolve().parents[1]


class ArrayTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class PetsTraining(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rows = []
        for index in range(44):
            image, mask = self.pair(f"r{index}", index, 1 + index % 2)
            rows.append({"id": f"r{index}", "image_path": image, "mask_path": mask,
                         "split": "test" if index >= 40 else "validation" if index >= 36 else "train", "duplicate_group": f"series_{index // 2}",
                         "class_id": 1 + index % 2})
        self.original = self.root / "original.csv"
        pd.DataFrame(rows).to_csv(self.original, index=False)
        human = []
        for index in range(2):
            image, mask = self.pair(f"h{index}", 100 + index, 1 + index % 2)
            human.append({"id": f"h{index}", "image_path": image, "mask_path": mask,
                          "group_id": f"human_{index}", "parent_ids": "[]"})
        self.manual = self.root / "manual.csv"
        pd.DataFrame(human).to_csv(self.manual, index=False)
        synthetic = []
        for index in range(7):
            image, mask = self.pair(f"s{index}", 200 + index, 1 + index % 2)
            synthetic.append({"id": f"s{index}", "image_path": image, "mask_path": mask,
                              "group_id": f"synthetic_{index}", "parent_ids": '["r0"]' if index == 0 else "[]"})
        image, mask = self.pair("test_child", 300, 1)
        synthetic.append({"id": "test_child", "image_path": image, "mask_path": mask,
                          "group_id": "test_child", "parent_ids": '["r40"]'})
        self.synthetic = self.root / "synthetic.csv"
        pd.DataFrame(synthetic).to_csv(self.synthetic, index=False)

    def tearDown(self):
        self.temporary.cleanup()

    def pair(self, name, seed, label):
        rgb = np.random.default_rng(seed).integers(0, 256, (24, 24, 3), dtype=np.uint8)
        mask = np.zeros((24, 24), dtype=np.uint8)
        mask[4:20, 4:20] = label
        mask[:2] = 255
        image_path, mask_path = self.root / f"{name}.jpg", self.root / f"{name}_mask.png"
        Image.fromarray(rgb).save(image_path)
        Image.fromarray(mask).save(mask_path)
        return image_path.name, mask_path.name

    def catalog(self):
        return load_catalog(self.root, self.original, self.manual, self.synthetic)

    def test_lineage_test_protection_and_five_variants(self):
        audited = audit_catalog(self.catalog(), self.root / "audit", phash_threshold=-1)
        self.assertEqual(audited.set_index("id").loc["test_child", "excluded_reason"], "linked_to_test")
        self.assertEqual(audited.set_index("id").loc["s0", "group"], audited.set_index("id").loc["r0", "group"])
        plan = make_plans(audited, self.root / "plans", n_splits=2, seed=42)
        self.assertEqual(len(plan), 10)
        self.assertEqual(set(plan.variant), {"R", "R_H", "R_S", "R_H_S", "R_S_control"})
        for fold in (0, 1):
            folder = self.root / "plans" / f"fold_{fold}"
            original = pd.read_csv(folder / "R.csv")
            human = pd.read_csv(folder / "R_H.csv")
            control = pd.read_csv(folder / "R_S_control.csv")
            all_data = pd.read_csv(folder / "R_H_S.csv")
            pilot_validation = pd.read_csv(self.root / "plans/pilot/inner_validation.csv")
            self.assertFalse(set(all_data.group) & set(pilot_validation.group))
            self.assertEqual(len(human), len(control))
            self.assertEqual(set(original.id), set(human.loc[human.kind.eq("R"), "id"]))
            for name in ("inner_validation.csv", "evaluation.csv"):
                heldout = pd.read_csv(folder / name)
                self.assertFalse(set(all_data.group) & set(heldout.group))
                self.assertFalse(set(heldout.group) & set(pilot_validation.group))
            self.assertNotIn("test_child", set(all_data.id))
            if "s0" in set(all_data.id):
                self.assertIn("r0", set(all_data.id))
        again = make_plans(audited, self.root / "plans_again", n_splits=2, seed=42)
        pd.testing.assert_frame_equal(plan, again)

    def test_unknown_parents_and_cycles_rejected(self):
        frame = pd.read_csv(self.synthetic)
        frame.loc[0, "parent_ids"] = '["unknown"]'
        frame.to_csv(self.synthetic, index=False)
        with self.assertRaisesRegex(ValueError, "неизвестные родители"):
            self.catalog()
        frame.loc[0, "parent_ids"] = '["s1"]'
        frame.loc[1, "parent_ids"] = '["s0"]'
        frame.to_csv(self.synthetic, index=False)
        with self.assertRaisesRegex(ValueError, "Циклические"):
            self.catalog()

    def test_duplicate_extra_excluded_and_missing_files_rejected(self):
        frame = pd.read_csv(self.manual)
        frame.loc[0, "image_path"] = "r0.jpg"
        frame.to_csv(self.manual, index=False)
        audited = audit_catalog(self.catalog(), self.root / "audit", phash_threshold=-1)
        self.assertEqual(audited.set_index("id").loc["h0", "excluded_reason"], "exact_duplicate")
        frame.loc[0, "image_path"] = "missing.jpg"
        frame.to_csv(self.manual, index=False)
        with self.assertRaises(FileNotFoundError):
            self.catalog()

    def test_unspecified_exif_preserves_raw_mask_geometry(self):
        path = self.root / "r0.jpg"
        with Image.open(path) as source:
            rgb = source.convert("RGB")
        metadata = Image.Exif()
        metadata[274] = 0
        rgb.save(path, exif=metadata)
        inspected = inspect_pair(next(self.catalog().itertuples()))
        self.assertEqual(inspected["exif_orientation"], 0)
        metadata[274] = 6
        rgb.save(path, exif=metadata)
        with self.assertRaisesRegex(ValueError, "EXIF"):
            inspect_pair(next(self.catalog().itertuples()))

    def test_mask_conversion_holes_and_ignore_metric(self):
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[4:20, 4:20] = 1
        mask[22:36, 22:36] = 2
        mask[9:12, 9:12] = 0
        mask[:2] = 255
        segments, details = mask_to_segments(mask)
        self.assertEqual(set(label for label, _ in segments), {0, 1})
        self.assertEqual(details["holes_filled"], 1)
        for _, points in segments:
            self.assertGreaterEqual(len(points), 3)
            self.assertTrue(((points >= 0) & (points <= 1)).all())
        rebuilt = rasterize_segments(segments, mask.shape)
        self.assertGreater(scores(confusion(mask, rebuilt))["miou"], 0.8)
        perfect = np.where(mask == 255, 2, mask)
        self.assertEqual(scores(confusion(mask, perfect))["miou"], 1.0)
        self.assertEqual(confusion(mask, perfect).sum(), int((mask != 255).sum()))
        with self.assertRaises(ValueError):
            mask_to_segments(np.array([[3]], dtype=np.uint8))

    def test_export_and_dataset_keep_native_class_mapping(self):
        audited = audit_catalog(self.catalog().iloc[:8], self.root / "audit", phash_threshold=-1)
        prepared = prepare_yolo(audited, self.root / "export")
        data_yaml = materialize_split(prepared, audited.iloc[:4], audited.iloc[4:], self.root / "dataset")
        result = json.loads(data_yaml.read_text())
        self.assertEqual(result["names"], {"0": "cat", "1": "dog"})
        self.assertEqual(len(Path(result["train"]).read_text().splitlines()), 4)
        first = prepared.iloc[0]
        self.assertTrue(Path(first.export_image).is_file())
        self.assertEqual(Path(first.export_label).read_text().split()[0], "0")

    def test_semantic_merging_prefers_confidence_and_empty_predictions(self):
        result = SimpleNamespace(masks=SimpleNamespace(data=ArrayTensor(np.ones((2, 4, 4)))),
                                 boxes=SimpleNamespace(cls=ArrayTensor([0, 1]), conf=ArrayTensor([0.9, 0.5])))
        self.assertTrue((semantic_prediction(result, (4, 4)) == 1).all())
        self.assertFalse(semantic_prediction(SimpleNamespace(masks=None), (4, 4)).any())
        with self.assertRaises(ValueError):
            semantic_prediction(result, (3, 3))

    def test_corruptions_are_paired_and_deterministic(self):
        image = Image.new("RGB", (12, 12), (120, 120, 120))
        a = np.asarray(perturb(image, "noise_25", 42, "same"))
        b = np.asarray(perturb(image, "noise_25", 42, "same"))
        c = np.asarray(perturb(image, "noise_25", 43, "same"))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(perturb(image, "blur_2", 42, "same").size, image.size)

    def test_evaluation_without_training_and_paired_intervals(self):
        calls = []

        class FakeModel:
            names = {0: "cat", 1: "dog"}

            def predict(self, **kwargs):
                calls.append(kwargs)
                return [SimpleNamespace(masks=None)]

        checkpoint = self.root / "fake.pt"
        checkpoint.write_bytes(b"not a trained model; test double")
        frame = self.catalog().iloc[:4].copy()
        frame["group"] = frame.group_id
        settings = {"device": "cpu", "imgsz": 32, "confidence": 0.25, "max_det": 20, "gallery_count": 0}
        output = self.root / "evaluation"
        record = evaluate(checkpoint, frame, output, settings, model_factory=lambda _: FakeModel())
        self.assertEqual(record["images"], 4)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(call["retina_masks"] for call in calls))
        evaluate(checkpoint, frame, output, settings, model_factory=lambda _: self.fail("Кеш не использован"))
        interval = paired_bootstrap(output / "per_image.csv", output / "per_image.csv", samples=50)
        self.assertEqual(interval["delta_miou"], 0.0)
        self.assertEqual(interval["ci95"], [0.0, 0.0])
        changed = pd.read_csv(output / "per_image.csv")
        changed.loc[0, "group"] = "other"
        changed.to_csv(self.root / "changed.csv", index=False)
        with self.assertRaises(ValueError):
            paired_bootstrap(output / "per_image.csv", self.root / "changed.csv", samples=50)

    def test_training_is_from_scratch_and_notebook_code_has_no_comments(self):
        config = load_config(ROOT / "configs/pets_training.json")
        self.assertEqual(config["model"], "yolo26n-seg.yaml")
        self.assertIs(config["train"]["pretrained"], False)
        self.assertIs(config["train"]["amp"], False)
        for name in ("07_pets_training.ipynb", "08_text_training.ipynb"):
            notebook = json.loads((ROOT / "notebooks" / name).read_text())
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = cell["source"]
                compile(source, name, "exec")
                comments = [token for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.COMMENT]
                self.assertFalse(comments)
                self.assertIsNone(cell["execution_count"])
                self.assertFalse(cell["outputs"])


if __name__ == "__main__":
    unittest.main()
