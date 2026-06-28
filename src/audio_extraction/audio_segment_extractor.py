import librosa
import numpy as np


class AudioSegmentExtractor:

    def __init__(

        self,

        audio_path,

        sample_rate=16000

    ):

        self.sample_rate = sample_rate

        self.audio, _ = librosa.load(

            audio_path,

            sr=self.sample_rate

        )

    # ===========================================
    # Return entire audio
    # ===========================================

    def full_audio(self):

        return self.audio

    # ===========================================
    # Return one segment
    # ===========================================

    def extract(

        self,

        start,

        end

    ):

        start_sample = int(

            start * self.sample_rate

        )

        end_sample = int(

            end * self.sample_rate

        )

        return self.audio[
            start_sample:end_sample
        ].copy()

    # ===========================================
    # Length
    # ===========================================

    def duration(self):

        return (

            len(self.audio)

            /

            self.sample_rate

        )

    # ===========================================
    # Number of samples
    # ===========================================

    def num_samples(self):

        return len(self.audio)
    def extract_multiple(self, segments):

        chunks = []

        for seg in segments:

            audio = self.extract(
                seg["start"],
                seg["end"]
            )

            if len(audio):

                chunks.append(audio)

        if len(chunks) == 0:

            return np.array([], dtype=np.float32)

        return np.concatenate(chunks)
    def num_samples(self):
        return len(self.audio)
    
    def extract_multiple(self, segments):

        chunks = []

        for seg in segments:

            samples = self.extract(
                seg["start"],
                seg["end"]
            )

            if len(samples):

                chunks.append(samples)

        if len(chunks) == 0:

            return np.array(
                [],
                dtype=np.float32
            )

        return np.concatenate(chunks)