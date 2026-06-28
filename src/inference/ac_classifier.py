from inference.base_predictor import BasePredictor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
print(PROJECT_ROOT)

class ACPredictor(BasePredictor):

    def __init__(self):

        super().__init__(

            model_path=f"{PROJECT_ROOT}/models/adult_child_classifier.pth",

            scaler_path=None,

            labels=[
                "adult",
                "child"
            ]

        )