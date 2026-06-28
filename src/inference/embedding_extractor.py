import librosa
import numpy as np
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2Model


class EmbeddingExtractor:

    def __init__(
        self,
        sample_rate=16000,
        chunk_seconds=5,
        stride_seconds=5,
        model_name="facebook/wav2vec2-base",
    ):

        self.sample_rate = sample_rate

        self.chunk_size = (
            sample_rate * chunk_seconds
        )

        self.stride = int(
            sample_rate * stride_seconds
        )

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            f"Embedding Extractor using {self.device}"
        )

        self.processor = (
            Wav2Vec2Processor.from_pretrained(
                model_name
            )
        )

        self.model = (
            Wav2Vec2Model.from_pretrained(
                model_name
            ).to(self.device)
        )

        self.model.eval()

    # ==================================================
    # Private
    # ==================================================

    def _extract_chunk_embedding(
        self,
        chunk,
    ):

        inputs = self.processor(

            chunk,

            sampling_rate=self.sample_rate,

            return_tensors="pt",

            return_attention_mask=True,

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

        return embedding.astype(
            np.float32
        )

    # ==================================================
    # Utility
    # ==================================================
    

    def extract_array(self, audio):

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

            emb = self._extract_chunk_embedding(chunk)

            embeddings.append(emb)

        return np.asarray(
            embeddings,
            dtype=np.float32
        )
    def extract(
    self,
    audio_path,
):

        audio, _ = librosa.load(
            audio_path,
            sr=self.sample_rate
        )

        return self.extract_array(audio)
    
    def extract_timeline(self, audio):

        audio = librosa.util.normalize(audio)

        timeline = []

        for start in range(
            0,
            len(audio),
            self.stride
        ):

            chunk = audio[
                start:start+self.chunk_size
            ]

            if len(chunk) < self.sample_rate:
                continue

            emb = self._extract_chunk_embedding(
                chunk
            )

            timeline.append({

                "start":
                    start / self.sample_rate,

                "end":
                    (
                        start + len(chunk)
                    ) / self.sample_rate,

                "embedding":
                    emb

            })

        return timeline