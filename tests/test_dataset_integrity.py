"""Dataset integrity tests enforcing provenance, split separation, and annotation rules."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.schemas import compute_lemma_overlap, validate_dataset_payload


class TestDatasetIntegrity(unittest.TestCase):
    def _valid_payload(self):
        return {
            "dataset_id": "sample_v1",
            "version": "1.0.0",
            "source": "unit_test",
            "license": "MIT",
            "annotation_methodology": "ai_provisional",
            "human_reviewed": False,
            "known_limitations": ["Small synthetic test"],
            "splits": {
                "dev": [
                    {
                        "sample_id": "s1",
                        "split_key": "sent_1",
                        "annotation_source": "ai_provisional",
                        "human_reviewed": False,
                    }
                ],
                "held_out": [
                    {
                        "sample_id": "s2",
                        "split_key": "sent_2",
                        "annotation_source": "ai_provisional",
                        "human_reviewed": False,
                    }
                ],
            },
        }

    def test_valid_dataset_passes(self):
        self.assertEqual(validate_dataset_payload(self._valid_payload()), [])

    def test_rejects_split_key_leakage(self):
        payload = self._valid_payload()
        payload["splits"]["held_out"][0]["split_key"] = "sent_1"
        errors = validate_dataset_payload(payload)
        self.assertTrue(any("leakage" in err.lower() for err in errors))

    def test_rejects_ai_provisional_marked_human_reviewed(self):
        payload = self._valid_payload()
        payload["splits"]["dev"][0]["human_reviewed"] = True
        errors = validate_dataset_payload(payload)
        self.assertTrue(any("human_reviewed" in err for err in errors))

    def test_rejects_missing_metadata(self):
        payload = self._valid_payload()
        del payload["license"]
        errors = validate_dataset_payload(payload)
        self.assertTrue(any("license" in err for err in errors))

    def test_compute_lemma_overlap(self):
        res = compute_lemma_overlap(["見る", "話す"], ["話す", "食べる", "歩く"])
        self.assertEqual(res["overlapping_lemmas"], ["話す"])
        self.assertEqual(res["overlap_count"], 1)
        self.assertAlmostEqual(res["eval_overlap_ratio"], 1 / 3)

    def test_committed_v1_datasets_are_valid_if_present(self):
        datasets_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "evaluation", "datasets")
        )
        if not os.path.isdir(datasets_dir):
            return
        for fname in sorted(os.listdir(datasets_dir)):
            if fname.endswith(".json"):
                path = os.path.join(datasets_dir, fname)
                with open(path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                errors = validate_dataset_payload(payload)
                self.assertEqual(errors, [], f"Integrity errors in {fname}: {errors}")


if __name__ == "__main__":
    unittest.main()
