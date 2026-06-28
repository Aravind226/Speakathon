import json
import os
import torch

from omegaconf import OmegaConf
from nemo.collections.asr.models import ClusteringDiarizer


class Diarizer:

    def __init__(

        self,

        config_path="diarization/diar_infer.yaml",

        output_dir="diarization_output",

        manifest_path="manifest.json",

        device=None

    ):

        if device is None:
            device = "cpu"

        self.output_dir = output_dir
        self.manifest_path = manifest_path

        torch.cuda.empty_cache()

        self.cfg = OmegaConf.load(config_path)

        self.cfg.device = device
        self.cfg.diarizer.out_dir = output_dir

    # ====================================================

    def diarize(
        self,
        audio_path
    ):

        manifest = {

            "audio_filepath": os.path.abspath(audio_path),

            "offset": 0,

            "duration": None,

            "label": "infer",

            "text": "-",

            "num_speakers": None,

            "rttm_filepath": None,

            "uem_filepath": None

        }

        with open(self.manifest_path, "w") as f:

            json.dump(manifest, f)

            f.write("\n")

        self.cfg.diarizer.manifest_filepath = self.manifest_path

        print()
        print("Loading diarizer...")

        diarizer = ClusteringDiarizer(self.cfg)

        print("Running diarization...")

        diarizer.diarize()

        print("Finished diarization.")

        rttm_dir = os.path.join(
            self.output_dir,
            "pred_rttms"
        )

        audio_name = os.path.splitext(
            os.path.basename(audio_path)
        )[0]

        rttm_path = os.path.join(
            rttm_dir,
            f"{audio_name}.rttm"
        )

        if not os.path.exists(rttm_path):
            raise RuntimeError(f"RTTM not found: {rttm_path}")

        return rttm_path