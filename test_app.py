import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from app import create_app
from model import predict_gesture


class FixedClassifier:
    classes_ = ["HELLO"]

    def predict_proba(self, _features):
        return [[0.9]]


class SignVoiceApiTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        base = Path(self.temp_dir.name)
        self.app = create_app({
            "TESTING": True,
            "DATABASE": str(base / "test.db"),
            "MODEL_PATH": str(base / "artifacts" / "gesture_model.joblib"),
        })
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_health_and_not_found(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])
        self.assertEqual(response.get_json()["samples"], 0)

        response = self.client.get("/api/does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertIn("error", response.get_json())

    def test_add_validate_predict_and_reset_samples(self):
        features = [0.0] * 63
        response = self.client.post("/api/samples", json={
            "label": "HELLO",
            "hindi_label": "नमस्ते",
            "samples": [features],
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["saved"], 1)

        response = self.client.post("/api/predict", json={"features": features})
        self.assertEqual(response.status_code, 409)
        self.assertIn("not trained", response.get_json()["error"].lower())

        response = self.client.delete("/api/samples/hello")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["deleted"], 1)

        response = self.client.post("/api/samples", json={
            "label": "HELLO",
            "hindi_label": "नमस्ते",
            "samples": [[1.0] * 62],
        })
        self.assertEqual(response.status_code, 400)

    def test_accept_dual_hand_samples(self):
        features = [0.0] * 126
        response = self.client.post("/api/samples", json={
            "label": "HELLO",
            "hindi_label": "नमस्ते",
            "samples": [features],
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["saved"], 1)

    def test_home_includes_small_talk_starter_vocabulary(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        for label in (
            "HI", "HII", "HELLO", "WHAT", "WHY", "WHO", "WHAT IS YOUR NAME",
            "HOW ARE YOU", "I AM FINE", "GOOD MORNING", "GOOD NIGHT",
            "GOODBYE", "NICE TO MEET YOU", "PLEASE", "SORRY", "MY NAME IS",
        ):
            self.assertIn(f'data-label="{label}"', page)

    def test_reject_mixed_invalid_training_features(self):
        response = self.client.post("/api/samples", json={
            "label": "A",
            "hindi_label": "अ",
            "samples": [[0.0] * 63, [float("nan")] * 63],
        })
        self.assertEqual(response.status_code, 400)

    def test_train_and_predict_two_letter_classes(self):
        for label, value in (("A", 0.1), ("B", 0.8)):
            features = [[value + (index * 0.001)] * 63 for index in range(10)]
            response = self.client.post("/api/samples", json={
                "label": label,
                "hindi_label": label,
                "samples": features,
            })
            self.assertEqual(response.status_code, 200)

        response = self.client.post("/api/train", json={})
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["classes"], ["A", "B"])
        self.assertGreaterEqual(result["accuracy"], 0.0)

        response = self.client.post("/api/predict", json={
            "features": [0.1] * 63,
        })
        self.assertEqual(response.status_code, 200)
        prediction = response.get_json()
        self.assertIn(prediction["label"], ("A", "B"))

    def test_prediction_caches_model_and_reloads_replacement(self):
        model_path = Path(self.temp_dir.name) / "cached-model.joblib"
        bundle = {
            "model": FixedClassifier(),
            "hindi_map": {"HELLO": "नमस्ते"},
            "feature_count": 63,
        }
        joblib.dump(bundle, model_path)

        with patch("model.joblib.load", wraps=joblib.load) as load:
            first = predict_gesture([0.0] * 63, model_path)
            second = predict_gesture([0.0] * 63, model_path)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(first["hindi"], "नमस्ते")
            self.assertEqual(second["hindi"], "नमस्ते")

            bundle["hindi_map"] = {"HELLO": "हैलो"}
            joblib.dump(bundle, model_path)
            stat = model_path.stat()
            os.utime(model_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

            replacement = predict_gesture([0.0] * 63, model_path)
            self.assertEqual(load.call_count, 2)
            self.assertEqual(replacement["hindi"], "हैलो")


if __name__ == "__main__":
    unittest.main()
