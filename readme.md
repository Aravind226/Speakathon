# Multi-Speaker Speech Analysis Pipeline

An end-to-end speech intelligence pipeline capable of:

- Automatic audio preprocessing
- Speech transcription
- Speaker diarization
- Speaker embedding extraction
- Gender classification
- Adult / Child classification
- Typical / Atypical speech classification
- JSON report generation

---

# Features

- Automatic conversion of any audio format to:
  - WAV
  - Mono
  - 16 kHz
  - PCM 16-bit
- Whisper Large-v3 transcription
- NeMo speaker diarization
- Wav2Vec2 embedding extraction
- Neural-network based inference
- Speaker-wise aggregation of predictions
- Structured JSON output

---

# Pipeline

```
                Input Audio
                     │
                     ▼
      Audio Preprocessing (FFmpeg)
      • WAV
      • Mono
      • 16 kHz
      • PCM 16-bit
                     │
                     ▼
      Whisper Large-v3 Transcription
                     │
                     ▼
         NeMo Speaker Diarization
                     │
                     ▼
        Speaker-wise Audio Segments
                     │
                     ▼
      Wav2Vec2 Embedding Extraction
                     │
         ┌───────────┼────────────┐
         ▼           ▼            ▼
   Gender      Adult/Child     Typical/
 Classifier     Classifier     Atypical
                                  Speech
         └───────────┼────────────┘
                     ▼
         Speaker-wise Aggregation
                     ▼
              JSON Output
```

---

# Directory Structure

```
src/
│
├── pipeline.py
│
├── transcription/
│      transcriber.py
│
├── diarization/
│      diarizer.py
│      segment_iterator.py
│
├── inference/
│      embedding_extractor.py
│      base_predictor.py
│      gender_classifier.py
│      speech_classifier.py
│      ac_classifier.py
│
├── audio_extraction/
│      audio_segment_extractor.py
│
├── utils/
│      audio_preprocessor.py
│
└── diagnose.py

models/
│
├── gender_classifier.pth
├── adult_child_classifier.pth
├── atypical_classifier.pth
└── scaler.pkl
```

---

# Requirements

Python 3.12+

CUDA (optional)

FFmpeg

---

# Installation

Create a virtual environment

```bash
python3 -m venv mlenv
source mlenv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Install FFmpeg

Ubuntu

```bash
sudo apt install ffmpeg
```

Verify installation

```bash
ffmpeg -version
```

---

# Models

Place all trained models inside

```
models/
```

Expected files

```
gender_classifier.pth
adult_child_classifier.pth
atypical_classifier.pth
scaler.pkl
```

---

# Running the Pipeline

Basic usage

```bash
python3 src/pipeline.py input_audio.wav
```

Specify output JSON

```bash
python3 src/pipeline.py input_audio.wav \
    --output results.json
```

The pipeline accepts

- wav
- mp3
- flac
- m4a
- ogg
- any format supported by FFmpeg

Audio is automatically converted to

- WAV
- Mono
- 16 kHz
- PCM 16-bit

before inference.

---

# Output

Console

```
Detected Language : en

Speaker_0

Gender : male

Speech : atypical

AC : adult
```

JSON

```json
{
    "language": "en",
    "language_probability": 0.99,
    "transcript": "...",

    "speakers": [
        {
            "speaker": "speaker_0",

            "segments": 5,

            "gender": {
                "prediction": "male"
            },

            "speech": {
                "prediction": "atypical"
            },

            "ac": {
                "prediction": "adult"
            }
        }
    ]
}
```

---

# Components

## Audio Preprocessor

Automatically converts any input audio into

- Mono
- 16 kHz
- WAV
- PCM 16-bit

using FFmpeg.

---

## Transcriber

Model

```
Whisper Large-v3
```

Outputs

- transcript
- language
- language confidence
- word timestamps

---

## Speaker Diarization

Framework

```
NVIDIA NeMo
```

Outputs

- speaker identities
- speech timestamps
- RTTM file

---

## Embedding Extractor

Model

```
facebook/wav2vec2-base
```

Generates

768-dimensional embeddings

using sliding windows over each speaker's audio.

---

## Gender Classifier

Input

768-dimensional Wav2Vec2 embeddings

Output

- male
- female

---

## Adult / Child Classifier

Input

768-dimensional embeddings

Output

- adult
- child

---

## Typical / Atypical Speech Classifier

Input

768-dimensional embeddings

Output

- typical
- atypical

---

# Aggregation

Each speaker may generate multiple embedding chunks.

Predictions from all chunks are aggregated using

- majority voting
- average prediction probabilities

Final labels are reported per speaker.

---

# Supported Audio Formats

- WAV
- MP3
- FLAC
- OGG
- AAC
- M4A

Any format supported by FFmpeg.

---

# Notes

- All models run locally.
- GPU acceleration is automatically enabled when CUDA is available.
- Audio preprocessing is performed automatically before inference.
- Speaker embeddings are generated using Wav2Vec2.
- Speaker diarization is performed using NVIDIA NeMo.
- Transcription is performed using Whisper Large-v3.

---

## Demo Video

[Watch the demo on YouTube](## Demo Video

[Watch the demo on YouTube](https://youtu.be/VIDEO_ID))

# Future Improvements

- Speaker-attributed transcripts
- Emotion recognition
- Speaker verification
- Speaker embeddings export
- Batch inference
- REST API
- Docker deployment
- Web interface

---

# Authors

Developed as an end-to-end multi-speaker speech analysis system integrating speech recognition, speaker diarization, and deep-learning based speaker attribute classification.