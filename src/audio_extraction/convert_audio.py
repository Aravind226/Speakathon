# convert_audio.py

import os
import subprocess

INPUT_DIR = "data/raw"
OUTPUT_DIR = "data/clean"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for file in os.listdir(INPUT_DIR):

    input_path = os.path.join(INPUT_DIR, file)

    if not os.path.isfile(input_path):
        continue

    output_name = os.path.splitext(file)[0] + ".wav"
    output_path = os.path.join(OUTPUT_DIR, output_name)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", "16000",
        output_path
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True
        )
        print(f"✓ {file}")

    except subprocess.CalledProcessError:
        print(f"✗ Failed: {file}")