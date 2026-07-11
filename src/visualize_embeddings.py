import argparse

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from inference.embedding_extractor import EmbeddingExtractor


def visualize(audio_path, output="features.png"):

    print("Loading audio...")

    y, sr = librosa.load(
        audio_path,
        sr=16000
    )

    print("Extracting acoustic features...")

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    )

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )[0]

    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr
    )[0]

    zcr = librosa.feature.zero_crossing_rate(
        y
    )[0]

    print("Extracting Wav2Vec2 embeddings...")

    extractor = EmbeddingExtractor()

    embeddings = extractor.extract(
        audio_path
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )

    fig = plt.figure(
        figsize=(16, 20)
    )

    # ======================================================
    # Waveform
    # ======================================================

    ax = plt.subplot(6, 1, 1)

    librosa.display.waveshow(
        y,
        sr=sr
    )

    ax.set_title("Waveform")

    # ======================================================
    # Mel Spectrogram
    # ======================================================

    ax = plt.subplot(6, 1, 2)

    img = librosa.display.specshow(

        mel_db,

        sr=sr,

        x_axis="time",

        y_axis="mel"

    )

    plt.colorbar(
        img,
        format="%+2.0f dB"
    )

    ax.set_title("Mel Spectrogram")

    # ======================================================
    # MFCC
    # ======================================================

    ax = plt.subplot(6, 1, 3)

    img = librosa.display.specshow(

        mfcc,

        x_axis="time",

        sr=sr

    )

    plt.colorbar(img)

    ax.set_title("MFCC")

    # ======================================================
    # Chroma
    # ======================================================

    ax = plt.subplot(6, 1, 4)

    img = librosa.display.specshow(

        chroma,

        x_axis="time",

        y_axis="chroma",

        sr=sr

    )

    plt.colorbar(img)

    ax.set_title("Chroma Features")

    # ======================================================
    # Spectral Features
    # ======================================================

    ax = plt.subplot(6, 1, 5)

    frames = np.arange(
        len(centroid)
    )

    t = librosa.frames_to_time(
        frames,
        sr=sr
    )

    ax.plot(
        t,
        centroid,
        label="Centroid"
    )

    ax.plot(
        t,
        rolloff,
        label="Rolloff"
    )

    ax.plot(
        t,
        zcr * np.max(rolloff),
        label="ZCR (scaled)"
    )

    ax.legend()

    ax.set_title(
        "Spectral Features"
    )

    # ======================================================
    # Wav2Vec2 Embedding
    # ======================================================

    ax = plt.subplot(6, 1, 6)

    img = ax.imshow(

        embeddings.T,

        aspect="auto",

        origin="lower",

        interpolation="nearest"

    )

    plt.colorbar(img)

    ax.set_title(
        f"Wav2Vec2 Embeddings ({embeddings.shape[1]} dimensions)"
    )

    ax.set_xlabel("Chunks")

    ax.set_ylabel("Embedding Dimension")

    plt.tight_layout()

    plt.savefig(
        output,
        dpi=300
    )

    plt.show()

    print()

    print(
        f"Saved visualization to {output}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "audio"
    )

    parser.add_argument(

        "--output",

        default="features.png"

    )

    args = parser.parse_args()

    visualize(

        args.audio,

        args.output

    )