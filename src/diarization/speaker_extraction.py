import os

from collections import defaultdict

from pydub import AudioSegment
import numpy as np
import torch
import librosa


class SpeakerExtractor:

    def __init__(

        self,

        output_dir="speaker_audio"

    ):

        self.output_dir = output_dir

        os.makedirs(

            self.output_dir,

            exist_ok=True

        )

    # ========================================

    def extract(

        self,

        audio_path,

        rttm_path

    ):

        audio = AudioSegment.from_file(
            audio_path
        )

        speakers = defaultdict(list)

        with open(rttm_path) as f:

            for line in f:

                parts = line.split()

                start = float(parts[3])

                duration = float(parts[4])

                end = start + duration

                speaker = parts[7]

                speakers[speaker].append(

                    (start, end)

                )

        speaker_files = []

        print()

        print(
            f"Detected {len(speakers)} speakers"
        )

        for speaker, segments in speakers.items():

            combined = AudioSegment.empty()

            for start, end in segments:

                combined += audio[

                    int(start * 1000):

                    int(end * 1000)

                ]

            output = os.path.join(

                self.output_dir,

                f"{speaker}.wav"

            )

            combined.export(

                output,

                format="wav"

            )

            duration = len(combined) / 1000

            print(

                f"{speaker}"

                f" | Segments: {len(segments)}"

                f" | Duration: {duration:.1f}s"

            )

            speaker_files.append(
                output
            )

        return speaker_files
    def extract_file(
        self,
        audio_path
    ):

        audio, sr = librosa.load(
            audio_path,
            sr=self.sample_rate
        )

        return self.extract_array(
            audio,
            sr
        )
    def extract_array(
            self,
            audio,
            sample_rate=16000
        ):

            if sample_rate != self.sample_rate:

                audio = librosa.resample(

                    audio,

                    orig_sr=sample_rate,

                    target_sr=self.sample_rate

                )

            audio = librosa.util.normalize(audio)

            embeddings = []

            for start in range(

                0,

                len(audio),

                self.stride

            ):

                chunk = audio[
                    start:start + self.chunk_size
                ]

                if len(chunk) < self.sample_rate:

                    continue

                if len(chunk) < self.chunk_size:

                    chunk = np.pad(

                        chunk,

                        (
                            0,
                            self.chunk_size - len(chunk)
                        )

                    )

                inputs = self.processor(

                    chunk,

                    sampling_rate=self.sample_rate,

                    return_tensors="pt"

                )

                inputs = {

                    k: v.to(self.device)

                    for k, v in inputs.items()

                }

                with torch.no_grad():

                    outputs = self.model(
                        **inputs
                    )

                    embedding = (

                        outputs.last_hidden_state

                        .mean(dim=1)

                        .squeeze()

                        .cpu()

                        .numpy()

                    )

                embeddings.append(
                    embedding
                )

            return np.asarray(
                embeddings,
                dtype=np.float32
            )