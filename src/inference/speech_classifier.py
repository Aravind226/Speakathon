from inference.base_predictor import BasePredictor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class SpeechPredictor(BasePredictor):

    def __init__(self):

        super().__init__(

            model_path=f"{PROJECT_ROOT}/models/atypical_classifier.pth",

            scaler_path=f"{PROJECT_ROOT}/models/scaler.pkl",

            labels=[
                "typical",
                "atypical"
            ]

        )