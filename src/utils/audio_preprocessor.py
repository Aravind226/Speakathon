import subprocess
import json
from pathlib import Path
import tempfile


class AudioPreprocessor:

    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate

    def preprocess(self, input_audio):

        probe = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                input_audio,
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        info = json.loads(probe.stdout)
        stream = info["streams"][0]

        if (
            stream["codec_name"] == "pcm_s16le"
            and int(stream["sample_rate"]) == self.sample_rate
            and stream["channels"] == 1
        ):
            return input_audio

        output = (
            Path(tempfile.gettempdir())
            / f"{Path(input_audio).stem}_processed.wav"
        )

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                input_audio,
                "-ac", "1",
                "-ar", str(self.sample_rate),
                "-acodec", "pcm_s16le",
                str(output),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        return str(output)