# BiomedEmbedKMP

On-device zero-shot chest X-ray classification with
[EmbeddingGemma for Biomedicine](https://developers.google.com/health-ai-developer-foundations/embeddinggemma-biomed),
running locally via [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM). It's a Compose Multiplatform
app (Android + Desktop) built with the [Kotlin Toolchain](https://kotlin-toolchain.org/latest/), modelled
on Google's [CXR classification demo](https://huggingface.co/spaces/google/embeddinggemma-biomed-cxr-classification).

Pick a finding (cardiomegaly, effusion, pneumothorax…), and the app embeds 20 X-rays labelled
with it and 20 labelled without it. It then scores each image by whether its embedding is closer to a
positive or a negative text prompt, and shows AUC, TPR/FPR at an adjustable threshold, and a ROC curve.
Nothing is trained, and nothing leaves the device.

Related article: [Using EmbeddingGemma for Biomedicine with LiteRT-LM in a Compose Multiplatform app](https://johnoreilly.dev/posts/embeddinggemma-biomed-kmp/)

> **Developer demo, not for clinical use.** EmbeddingGemma for Biomedicine produces embeddings only
> and is not a medical device. See the
> [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) and
> [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).

## Setup

### 1. Get the model

The model is gated, and isn't bundled with the app. Accept the HAI-DEF terms on
[litert-community/embeddinggemma-biomed-740m-litert-lm](https://huggingface.co/litert-community/embeddinggemma-biomed-740m-litert-lm),
then:

```sh
# Desktop / Android CPU (487 MB)
hf download litert-community/embeddinggemma-biomed-740m-litert-lm \
    embeddinggemma-biomed-740m.litertlm --local-dir models

# Optional: Pixel 10 (Tensor G5) / Pixel 11 (Tensor G6) NPU builds
hf download litert-community/embeddinggemma-biomed-740m-litert-lm \
    embeddinggemma-biomed-740m_Google_Tensor_G5.litertlm --local-dir models
```

### 2. Run

**Desktop:** `./kotlin run -m desktopApp` looks for `models/embeddinggemma-biomed-740m.litertlm`
(or set `BIOMED_MODEL_PATH`).

**Android:** install the app, then push the model to its external files directory:

```sh
./kotlin run -m androidApp
adb push models/embeddinggemma-biomed-740m.litertlm \
    /sdcard/Android/data/dev.johnoreilly.biomedembed/files/
# On a Pixel 10 / 11, push the matching Tensor build to use the NPU instead:
adb push models/embeddinggemma-biomed-740m_Google_Tensor_G5.litertlm \
    /sdcard/Android/data/dev.johnoreilly.biomedembed/files/
```

On a Tensor G5/G6 phone the app uses the NPU build if it's present, and otherwise the CPU build.

## How it works

- `shared/src@android/LiteRtEmbedder.kt` / `shared/src@jvm/LiteRtEmbedder.kt` wrap LiteRT-LM's
  `EmbeddingEngine` (`InputData.Image` for X-rays, `InputData.Text` for prompts).
- Prompts get the classification task prefix `task: classification | query: `; images take no prefix.
- Score = cos(image, positive) − cos(image, negative). `shared/src/ZeroShot.kt` has the AUC/ROC maths
  (unit tested in `shared/test`).
- For the NPU, LiteRT loads the Tensor dispatch library from the directory passed to `Backend.NPU`.
  APKs no longer extract native libraries to `nativeLibraryDir`, and the Toolchain doesn't expose AGP's
  `useLegacyPackaging`, so the app copies the two Tensor `.so` files out of its own APK into its code
  cache dir on first launch.
- Android uses `litertlm-android` 0.20.1, not 0.21.0. 0.21.0 pulls in `litert` and `litert-ynnpack`
  2.5.0, which declare the same namespace, so AGP's manifest merge fails.

## Data

301 images from the [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) dataset, using
the labelled subset Google published for the CXR demo. They're 8 findings × (20 present + 20 absent),
with overlap between findings. Regenerate them with:

```sh
python3 -m venv .venv && .venv/bin/pip install pydicom pillow numpy
.venv/bin/python scripts/prepare_dataset.py
```

Images courtesy of the NIH Clinical Center. Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM.
*ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification
and Localization of Common Thorax Diseases.* IEEE CVPR 2017.

## Building and testing

```sh
./kotlin build
./kotlin test
```
