import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from coursework.text_training import classification_scores, macro_f1_matrix, text_bootstrap
from coursework.text_training_data import encode, load_text_catalog, normalized, plan_text, tokens, vocabulary, perturb_text


ROOT = Path(__file__).resolve().parents[1]


class TextTraining(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rows = []
        for index in range(64):
            text = f"A {'wonderful' if index % 2 else 'terrible'} review number {index}."
            rows.append({"id": f"r{index}", "text": text, "normalized": normalized(text),
                         "label": index % 2, "source": "amazon", "split": "test" if index >= 60 else "validation" if index >= 56 else "train"})
        self.original = self.root / "original.csv"
        pd.DataFrame(rows).to_csv(self.original, index=False)
        self.manual, self.synthetic = self.root / "manual.csv", self.root / "synthetic.csv"
        human = [{"id": f"h{index}", "text": f"Entirely new hand labelled phrase {index}.", "label": index % 2,
                  "source": "amazon", "group_id": f"h{index}", "parent_ids": "[]"} for index in range(2)]
        synthetic = [{"id": f"s{index}", "text": f"Fresh synthetic enriched wording {index}.", "label": index % 2,
                      "source": "amazon", "group_id": f"s{index}", "parent_ids": '["r0"]' if index == 0 else "[]"}
                     for index in range(8)]
        synthetic.append({"id": "test_child", "text": "A test derived rewritten phrase.", "label": 1,
                          "source": "amazon", "group_id": "test_child", "parent_ids": '["r60"]'})
        pd.DataFrame(human).to_csv(self.manual, index=False)
        pd.DataFrame(synthetic).to_csv(self.synthetic, index=False)
        self.config = json.loads((ROOT / "configs/text_training.json").read_text())

    def tearDown(self):
        self.temporary.cleanup()

    def test_folds_no_leakage_and_vocabulary_fitted_only_on_common_r(self):
        catalog = load_text_catalog(self.original, self.manual, self.synthetic)
        self.assertEqual(catalog.set_index("id").loc["test_child", "excluded_reason"], "linked_to_test")
        plan = plan_text(catalog, self.root / "plans", self.config, count=2)
        self.assertEqual(len(plan), 10)
        for fold in (0, 1):
            folder = self.root / "plans" / f"fold_{fold}"
            train = pd.read_csv(folder / "R_H_S.csv")
            human = pd.read_csv(folder / "R_H.csv")
            control = pd.read_csv(folder / "R_S_control.csv")
            pilot_validation = pd.read_csv(self.root / "plans/pilot/inner_validation.csv")
            self.assertFalse(set(train.group) & set(pilot_validation.group))
            self.assertEqual(len(human), len(control))
            for filename in ("inner_validation.csv", "evaluation.csv"):
                heldout = pd.read_csv(folder / filename)
                self.assertFalse(set(train.group) & set(heldout.group))
                self.assertFalse(set(heldout.group) & set(pilot_validation.group))
            vocab = json.loads((folder / "vocabulary.json").read_text())
            self.assertNotIn("enriched", vocab)
            self.assertNotIn("entirely", vocab)
            if "s0" in set(train.id):
                self.assertIn("r0", set(train.id))
            self.assertNotIn("test_child", set(train.id))

    def test_tokenization_padding_unknown_and_negation(self):
        self.assertIn("not", tokens("It's not good!"))
        self.assertIn("it's", tokens("It's not good!"))
        self.assertIn("!", tokens("It's not good!"))
        vocab = vocabulary(["Good movie!", "not good"])
        encoded, lengths, statistics = encode(["Good unseen movie!"], vocab, 8)
        self.assertEqual(lengths.tolist(), [4])
        self.assertEqual(encoded[0, 1], 1)
        self.assertTrue((encoded[0, 4:] == 0).all())
        self.assertEqual(statistics["unknown_fraction"], 0.25)
        self.assertEqual(tokens("GREAT movie!"), tokens("great   movie!"))
        with self.assertRaises(ValueError):
            encode([""], vocab, 8)

    def test_conflicting_test_labels_block_planning(self):
        frame = pd.read_csv(self.manual)
        original = pd.read_csv(self.original)
        frame.loc[0, "text"] = original.loc[60, "text"]
        frame.loc[0, "label"] = 1 - int(original.loc[60, "label"])
        frame.to_csv(self.manual, index=False)
        catalog = load_text_catalog(self.original, self.manual, self.synthetic)
        with self.assertRaisesRegex(ValueError, "конфликтует"):
            plan_text(catalog, self.root / "plans", self.config, count=2)

    def test_unknown_or_cyclic_parent_rejected(self):
        frame = pd.read_csv(self.synthetic)
        frame.loc[0, "parent_ids"] = '["missing"]'
        frame.to_csv(self.synthetic, index=False)
        with self.assertRaisesRegex(ValueError, "неизвестные родители"):
            load_text_catalog(self.original, self.manual, self.synthetic)
        frame.loc[0, "parent_ids"] = '["s1"]'
        frame.loc[1, "parent_ids"] = '["s0"]'
        frame.to_csv(self.synthetic, index=False)
        with self.assertRaisesRegex(ValueError, "Циклические"):
            load_text_catalog(self.original, self.manual, self.synthetic)

    def test_noise_and_preprocessing_invariance(self):
        text = "Excellent delightful restaurant experience and wonderful service."
        self.assertEqual(perturb_text(text, "typo_0.10", 42, "id"), perturb_text(text, "typo_0.10", 42, "id"))
        self.assertEqual(tokens(text), tokens(perturb_text(text, "uppercase", 42, "id")))
        self.assertEqual(tokens(text), tokens(perturb_text(text, "whitespace", 42, "id")))

    def test_macro_f1_matches_sklearn_and_bootstrap_is_paired(self):
        truth = np.array([0, 0, 1, 1, 1])
        predicted = np.array([0, 1, 1, 1, 0])
        metrics = classification_scores(truth, predicted, predicted.astype(float))
        self.assertAlmostEqual(metrics["macro_f1"], macro_f1_matrix(np.asarray(metrics["confusion"])))
        frame = pd.DataFrame({"id": [f"r{i}" for i in range(5)], "group": ["a", "a", "b", "b", "c"],
                              "label": truth, "prediction": predicted})
        path = self.root / "prediction.csv"
        frame.to_csv(path, index=False)
        interval = text_bootstrap(path, path, samples=50)
        self.assertEqual(interval["delta_macro_f1"], 0)
        self.assertEqual(interval["ci95"], [0.0, 0.0])
        frame.loc[0, "label"] = 1
        frame.to_csv(self.root / "changed.csv", index=False)
        with self.assertRaises(ValueError):
            text_bootstrap(path, self.root / "changed.csv", samples=50)


if __name__ == "__main__":
    unittest.main()
