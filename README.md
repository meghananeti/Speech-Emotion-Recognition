# Speech Emotion Recognition with Deep Learning

Classifies short speech clips into **seven emotions** (angry, disgust, fear, happy, neutral, sad, surprise) using three public emotional-speech datasets. The project compares:

- **Three baseline models** trained on hand-built acoustic features: a **1D CNN**, an **LSTM**, and a **GRU**.
- **A pretrained speech model:** a small classifier trained on embeddings from **WavLM Base+**, which was pretrained on 94,000 hours of unlabelled speech.

This was my MPS in Data Science capstone at UMBC, built as a team project with Raja Sree Bukya and Sai Manideep Balmuri. This repository contains a revised version with a stricter evaluation and changes aimed at generalizing to new speakers (described below).

## Results

All numbers are measured on **speakers the models never saw during training or model selection**. Random guessing would score about 14%.

| Model | Test accuracy | Macro F1 | Mean accuracy across corpora | RAVDESS | SAVEE | TESS |
|---|---|---|---|---|---|---|
| CNN | 57.5% | 0.546 | 50.3% | 59.1% | 32.5% | 59.4% |
| LSTM | 53.7% | 0.494 | 43.9% | 51.9% | 23.3% | 56.6% |
| GRU | 48.4% | 0.501 | 40.9% | 48.1% | 24.2% | 50.6% |
| **WavLM Base+** | **89.9%** | **0.897** | **81.0%** | **86.1%** | **64.2%** | **92.6%** |

**Takeaways**

- **The pretrained model is far ahead.** WavLM Base+ beats the best hand-built-feature model by 32 points of test accuracy. Its pretraining on large amounts of varied speech generalizes to new voices much better than MFCC-style features learned from just 19 training speakers.
- **SAVEE is the hardest corpus** for every model. It has only four male British speakers, so just two are left for training.
- **The overall accuracy leans on TESS,** whose single held-out speaker supplies most of the test clips. The mean across corpora (81.0% for WavLM) is the more conservative figure.

The notebook also saves a confusion matrix for the best model (chosen by validation accuracy) to `results/confusion_matrix.png`.

## Data

| Corpus | Speakers | Clips used | Notes |
|---|---|---|---|
| RAVDESS | 24 actors (12 male, 12 female) | 1,248 | Speech only; the *calm* class is dropped because the other corpora don't have it |
| TESS | 2 actresses (aged 26 and 64) | 2,800 | "Pleasant surprise" is mapped to *surprise* |
| SAVEE | 4 male speakers | 480 | |
| **Total** | **30** | **4,528** | |

The datasets are not included in this repository. Download them from their original sources (they are also mirrored on Kaggle) and arrange them like this:

```
<DATA_ROOT>/
├── RAVDESS/Actor_01/03-01-05-01-01-01-01.wav ...
├── TESS/OAF_angry/OAF_back_angry.wav ...
└── SAVEE/DC/a01.wav ...      (DC_a01.wav in a single folder also works)
```

## Method

### Preprocessing (all models)

1. **Trim silence.** Leading and trailing silence (quieter than 30 dB below the clip's peak) is removed.
2. **Fit to 3 seconds** for the baseline models. Longer clips are center-cropped. Shorter clips are extended by repeating the speech rather than padding with zeros, so the amount of silence can't reveal which dataset a clip came from.
3. **Normalize per speaker.** Features are standardized using each speaker's own mean and standard deviation. This removes much of each person's vocal identity (pitch range, loudness, microphone) so the models focus on emotion. No labels are used to compute these statistics.

### Baseline models: CNN, LSTM, GRU

Each clip becomes 130 frames of about 23 ms, with 54 features per frame:

| Feature | Count | What it captures |
|---|---|---|
| MFCC | 40 | Shape of the spectrum, the standard speech representation |
| Chroma | 12 | Energy in each of the 12 pitch classes |
| Zero-crossing rate | 1 | How noisy or high-frequency the signal is |
| RMS energy | 1 | Loudness |

**Data augmentation:** each training clip gets two extra copies with a random speed change (0.85–1.15×) and/or pitch shift (±1–3 semitones), plus background noise at 15–30 dB SNR. Validation and test clips are never augmented.

- **CNN:** three 1D convolution blocks over time, global average pooling, and a dense classifier.
- **LSTM and GRU:** two stacked recurrent layers that read the frames in order, followed by a dense classifier.

### Pretrained model: WavLM Base+

Each trimmed clip (up to 6 seconds, at 16 kHz) is passed through the frozen [WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus) model. The output of each of its 13 layers is averaged over time, giving a `13 × 768` array per clip. A small classifier learns a weight for each layer, then predicts the emotion through one hidden layer. Only this classifier is trained.

### Training

All models use Adam, class weights (neutral is slightly under-represented), early stopping on validation loss, and learning-rate reduction on plateau.

## Evaluation design

Emotion datasets are recorded by a small number of actors. If the same actor's voice appears in both training and test data, a model can partly recognize the *speaker* instead of the *emotion*, which inflates accuracy. To avoid this, the split is by speaker:

| Split | Speakers |
|---|---|
| Test | RAVDESS actors 21–24, TESS YAF (younger speaker), SAVEE KL |
| Validation | RAVDESS actors 17–20, SAVEE JK |
| Train | All other speakers |

- The notebook asserts that no speaker appears in more than one split.
- The validation set is used for early stopping and for choosing the best model. The test set is used once, after training.
- Every reported number is computed in the notebook and written to `results/metrics.json`.

### Changes from the original capstone notebook

| Original | This version |
|---|---|
| Random 80/20 split, so the same speakers appeared in train and test | Speaker-independent train / validation / test split |
| Test set also used as the validation set during training | Separate validation set; test set used once |
| Features not scaled | Standardized per speaker |
| Fixed 0.5 s offset, then zero-padding | Silence trimmed; short clips extended by repeating the speech |
| One averaged vector per clip, fed to the LSTM/GRU as if it were a sequence | 130 real time steps per clip |
| An "RMSE" feature that was effectively always zero | Real RMS energy (loudness) per frame |
| Feature order at inference differed from training | Shared feature functions for training and prediction |
| No augmentation | Speed, pitch, and noise augmentation of training clips |
| Hand-built features only | Added a pretrained WavLM Base+ model |
| Summary table typed in by hand | All metrics computed and saved by the notebook |

The original version reported 83.55% test accuracy for the CNN, but most of that came from recognizing speakers who were also in the training data. With a speaker-independent split and none of the other changes, the same kind of CNN scored 48%. Silence trimming, per-speaker normalization, and augmentation raised the CNN to 57.5%, and the pretrained WavLM model reached 89.9%.

## How to run

**Google Colab (recommended).** Upload the datasets to Google Drive under `MyDrive/RAVDESS`, `MyDrive/TESS`, and `MyDrive/SAVEE` (check the folder names have no trailing spaces). Open `speech_emotion_recognition.ipynb`, choose **Runtime → Change runtime type → T4 GPU**, and run all cells. In Colab the notebook:

- mounts Google Drive,
- copies the datasets to the runtime's local disk (reading thousands of small files directly from Drive is very slow),
- and saves the feature cache, models, and results to `MyDrive/ser_outputs`, so they survive a runtime restart.

On a first run, expect roughly 5–10 minutes for feature extraction, 10–20 minutes for augmentation, a few minutes to download WavLM and compute embeddings, and 15–30 minutes of training. Later runs reuse the cached features and embeddings.

**Locally.**

```bash
pip install -r requirements.txt
export SER_DATA_ROOT=/path/to/data   # folder containing RAVDESS, TESS, SAVEE
jupyter notebook speech_emotion_recognition.ipynb
```

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `SER_OUTPUT_DIR` | current folder (`MyDrive/ser_outputs` in Colab) | Where `cache/`, `models/`, and `results/` are written |
| `SER_EPOCHS` | 60 | Maximum epochs for the CNN, LSTM, and GRU |
| `SER_SSL_EPOCHS` | 100 | Maximum epochs for the WavLM classifier |
| `SER_SSL_MODEL` | `microsoft/wavlm-base-plus` | Any Hugging Face speech model with hidden states, e.g. `facebook/wav2vec2-base` |

Augmentation can be turned off by setting `AUG_COPIES = 0` in the Configuration section.

**Outputs**

| Path | Contents |
|---|---|
| `models/CNN.keras`, `LSTM.keras`, `GRU.keras`, `WavLM.keras` | Trained models |
| `results/metrics.json` | Accuracy, macro F1, precision, recall, and per-corpus accuracy for each model |
| `results/confusion_matrix.png` | Confusion matrix for the best model |
| `cache/` | Extracted features and embeddings, reused on later runs |

**Predicting on a new file.** Use `predict_emotion("clip.wav", reference_paths=[...])` from the last section of the notebook. Per-speaker normalization works best with 5 or more other recordings of the same speaker as `reference_paths`. Without them, the function falls back to training-set statistics, which is usually less accurate.

## Limitations

- **Per-speaker normalization needs several clips from each speaker.** Test speakers are normalized using their own unlabelled clips. This matches settings like call centers, where many recordings of a voice are available, but not one-off predictions on a single clip from an unknown speaker.
- **Acted speech.** All three datasets use actors reading fixed sentences in a studio. Accuracy on spontaneous, real-world speech will be lower.
- **Few speakers.** There are only 30 speakers in total, and each test result rests on a handful of voices. Results can shift noticeably with a different choice of held-out speakers.
- **TESS dominates the test set.** TESS has only two speakers, so holding one out puts 1,400 of the test clips in a single voice. The notebook therefore also reports accuracy for each corpus and the mean across corpora.
- **WavLM is frozen.** Fine-tuning it would likely improve accuracy further but needs more GPU time and care to avoid overfitting on this small dataset.
- **English only**, and mostly North American and British accents.

## Repository contents

```
speech_emotion_recognition.ipynb   Full pipeline: data, features, models, evaluation, prediction
requirements.txt                   Python dependencies
README.md
```
