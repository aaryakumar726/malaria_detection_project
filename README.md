# MalariaScan AI

**Explainable CNN classification of red blood cells | Academic Biocon Ltd. case study**

MalariaScan AI is a student-built Streamlit application that classifies cropped red blood cell microscopy images as Uninfected (healthy) or Parasitized (malaria-infected). It compares a custom CNN and an ImageNet-pretrained MobileNetV2, demonstrates artificial class imbalance, addresses image variability and noise, and visualizes prediction attribution with Grad-CAM. This project is not affiliated with Biocon Ltd. and is not a clinically validated medical device.

## Dataset

[NIH Cell Images for Detecting Malaria on Kaggle](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria). Original dataset: 27,558 cell images. The fast-mode training run used 4,000 images (3,200 healthy and 800 infected); validation and test used 4,142 and 4,143 images respectively. Splitting is approximately stratified and group-aware using filename-derived patient proxies and exact decoded-pixel deduplication, not official patient metadata.

To reproduce training, open `notebooks/MalariaScan_AI.ipynb` in Google Colab, enable a GPU and run the cells in order. Download through Kaggle API (authenticate first; never commit credentials):

```bash
kaggle datasets download -d iarunava/cell-images-for-detecting-malaria -p /content/malaria_data --unzip
```

Alternatively download the ZIP manually from Kaggle, upload to Colab and set `DOWNLOAD_MODE='manual'` and `MANUAL_ZIP='/content/archive.zip'` (adjust filename). The dataset is not included in this repository. The saved model is sufficient for inference. Review the original dataset terms before redistributing sample images.

## System workflow

```mermaid
flowchart TD
 A[NIH dataset] --> B[Explore classes and visualize samples]
 B --> C[Deduplicate and group-aware split 70/15/15]
 C --> D[Resize 128x128, median denoise, CLAHE]
 D --> E[Training only: artificial 80/20 imbalance, augmentation, noise]
 D --> V[Validation and test: deterministic preprocessing only]
 E --> F[Optional class weights and extra minority augmentation]
 F --> G[Baseline CNN and MobileNetV2; embedded normalization]
 G --> H[Validation threshold and model selection]
 V --> H
 H --> I[Held-out test evaluation and visualization]
 H --> J[Export selected model and threshold]
 J --> K[Streamlit prediction and Grad-CAM]
 K --> L[Expert review - educational prototype]
```

Deterministic preprocessing is identical at training and inference. MobileNetV2 rescales raw processed RGB values to [-1,1] inside the model; baseline uses [0,1]. Training-only augmentation includes colour jitter, rotation, flip, zoom and Gaussian noise. Evaluation images are not augmented.

## Actual results

The values below come from the supplied `assets/metrics.json`; each model uses its validation-selected threshold. Model selection used validation data rather than test scores.

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN + handling | 49.96% | 50.72% | 10.15% | 90.07% | 16.91% | 0.5478 |
| MobileNetV2 (without extra handling) | **88.22%** | **89.25%** | **87.01%** | 89.44% | **88.11%** | **0.9530** |
| MobileNetV2 + handling | 81.10% | 86.65% | 73.69% | 88.57% | 79.65% | 0.8927 |

The selected E2 model uses threshold **0.16020064055919647**. On the test set: TN=1,846; FP=218; FN=270; TP=1,809. At a common threshold of 0.5 the selected model's recall falls to 72.39% and specificity rises to 97.63%. Both threshold comparisons are included. The additional handling experiment did not improve this run; the effect of weighting and minority augmentation was evaluated jointly, not separately. No claim of general superiority is warranted.

![Confusion matrix](assets/confusion_matrix.png)
![ROC curve](assets/roc_curve.png)
![Preprocessing](assets/preprocessing.png)
![Grad-CAM examples](assets/gradcam_examples.png)

## Run locally (Windows)

Install **64-bit Python 3.12** from https://www.python.org/downloads/ and Git from https://git-scm.com/download/win. Open Command Prompt inside the extracted repository (the folder containing `app.py`). Run:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m tests.smoke_test
.venv\Scripts\python.exe -m streamlit run app.py
```

Or double-click `run_windows.bat` to install dependencies and launch the website. Open http://localhost:8501 if it does not open automatically. CPU inference works without a GPU. For Linux/macOS (supported wheel platform), substitute `python3.12 -m venv .venv` and `.venv/bin/python` for the interpreter path.

## Deploy free on Streamlit Community Cloud

1. Create a GitHub repository named `malariascan-ai` and upload this repository's contents (not the ZIP file itself). Keep `app.py` and `requirements.txt` at the root.
2. Visit https://share.streamlit.io/ and sign in/connect GitHub.
3. Create an app from the existing repository, branch `main`, file `app.py`.
4. Under Advanced settings, select Python 3.12. Deploy. No secrets or Kaggle credentials are needed.
5. Test both built-in samples and one uploaded image. Copy the resulting URL into this README and your slides.

The model is about 19.24 MiB and can be tracked directly with Git. Larger future models exceeding the 100 MiB GitHub limit require Git LFS or external storage and appropriate app loading changes. Free hosting resource limits and package availability may affect deployment. Local execution is the fallback.

## Repository layout

```text
app.py                  Streamlit entry point
requirements.txt        Inference dependencies
run_windows.bat         Windows setup and launch
.streamlit/config.toml  UI theme and upload limit
notebooks/              Full ordered Colab training notebook
src/preprocessing.py    Shared OpenCV preprocessing
src/gradcam.py          Saved model Grad-CAM implementation
src/inference.py        Model loading and prediction threshold logic
models/                 Trained .keras model
assets/                 Actual metrics, split manifests and figures
tests/                 Inference smoke test
```

## Website screenshots and links

- Live app: [insert deployed Streamlit URL]
- GitHub: [insert repository URL]
- Detection page screenshot: [add after testing]
- Model performance page screenshot: [add after testing]

## Team

| Member | Responsibility |
|---|---|
| Member 1 — [Name / Roll no.] | AI/ML and training |
| Member 2 — [Name / Roll no.] | Website, Grad-CAM integration and deployment |
| Member 3 — [Name / Roll no.] | Research, documentation and presentation |

## Limitations and responsible use

This is a cell-level educational model. It has not been externally or clinically validated, does not determine patient infection status, does not reliably reject non-cell inputs, and produces uncalibrated scores. Grad-CAM is an attribution aid and does not establish parasite localization. Do not upload identifiable patient data or use this project to make treatment decisions. Further work includes official patient-level splits, multi-site data, calibration, expert review, robustness testing and longer controlled experiments.
