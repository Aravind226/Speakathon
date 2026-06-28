from inference.base_predictor import BasePredictor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class GenderPredictor(BasePredictor):

    def __init__(self):

        super().__init__(

            model_path=f"{PROJECT_ROOT}/models/gender_classifier.pth",

            scaler_path=None,

            labels=[
                "female",
                "male"
            ]

        )