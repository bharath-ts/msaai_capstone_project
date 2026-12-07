# Detecting AI-Generated Images: A Comparative Study of Deep Learning, Explainability, and Robustness

**AAI-590 Capstone Project · Group 4**
Master of Science in Applied Artificial Intelligence, Shiley-Marcos School of Engineering, University of San Diego
Instructor: Dr. Raj Kumar Garg

| Team member | Main responsibilities |
|---|---|
| **Bharath TS** (bts@sandiego.edu) | Data engineering, dataset sampling and validation, preprocessing pipeline, HOG–SVM, Custom CNN and ResNet-18 implementation, training and optimization, metric verification, repository management |
| **Manu Malla** (mmalla@sandiego.edu) | Project management, literature review, exploratory data analysis, Grad-CAM explainability, robustness testing, interpretation of results, report and presentation integration |

---

## 1. Project overview

Generative models such as Stable Diffusion, FLUX and PixArt now produce images that are hard to tell apart from photographs. This project asks:

> *How effectively can machine learning models distinguish real images from AI-generated images across multiple generative models, and how robust and explainable are their predictions under common image-processing transformations?*

We compare three classifiers on a 10,000-image sample of a public multi-generator dataset:

1. **HOG–SVM**: a classical baseline using Histogram of Oriented Gradients features with a linear support vector machine
2. **Custom CNN**: a compact convolutional neural network (102,082 parameters) built and trained from scratch in PyTorch
3. **ResNet-18**: an ImageNet-pretrained residual network fine-tuned in two stages (transfer learning)

Beyond standard test-set evaluation, we study:
- **Generalization** to generators never seen in training (leave-one-generator-out)
- **Robustness** to JPEG compression, resizing, blur, and brightness and contrast changes
- **Explainability** with Grad-CAM heat maps and foreground/background masking

### Hypotheses
- **H1:** Neural networks that learn from pixels will outperform a classifier built on engineered HOG features.
- **H2:** Common image processing (compression, resizing, blur, brightness and contrast changes) will reduce detection performance.

---

## 2. Key results

All models were evaluated on the same held-out test partition of **1,498 images** (214 real, 1,284 AI-generated). Decision threshold: 0.50.

| Metric | HOG–SVM | Custom CNN | ResNet-18 |
|---|---|---|---|
| Accuracy | 70.83% | 83.38% | **90.92%** |
| Macro-F1 | 55.40% | 72.84% | **81.17%** |
| ROC-AUC | 63.62% | 86.74% | **92.59%** |
| AI-image recall | 75.62% | 84.97% | **95.02%** |
| Real-image recall | 42.06% | **73.83%** | 66.36% |

- **H1 is supported.** Both neural networks clearly outperform HOG–SVM, and transfer learning (ResNet-18) adds about 8 points of macro-F1 over the CNN trained from scratch.
- **H2 is partly supported.**
  - Strong blur and darker or lower-contrast images reduce performance, sharply for the Custom CNN (−13.7 macro-F1 points under blur radius 2) and moderately for ResNet-18 (about −2.5 points).
  - JPEG compression (quality 50–90) and resizing had almost no effect at the 128 × 128 input resolution.
- **Unseen generators:**
  - ResNet-18 reached a mean macro-F1 of **75.89%** across the six leave-one-generator-out folds.
  - The model detected only 53.7% of **Stable Diffusion 1.5** images when that generator was held out. SD 1.5 is also the one generator whose images had *more* edge and texture detail than real images in our EDA.
- **Main limitation:** at the default threshold, the best model labels about one in three real images as AI-generated. It is better suited to screening images for human review than to automatic decisions.

Full metrics are in [`AI_Image_Detection/results/`](AI_Image_Detection/results) (Section 6).

---

## 3. Dataset

| Item | Detail |
|---|---|
| Source | [Shanmuk4622/ai-image-detection-dataset](https://huggingface.co/datasets/Shanmuk4622/ai-image-detection-dataset) on Hugging Face |
| Sample used | 10,000 images, stratified by source category (random seed 42) |
| Classes | 1,429 real (label 0) and 8,571 AI-generated (label 1) |
| Generators | Stable Diffusion 1.5, Stable Diffusion XL, FLUX.1 Schnell, Kandinsky 2.2, PixArt Sigma, Würstchen (1,428–1,429 images each) |
| Format | 512 × 512 PNG |
| Partitions | The dataset's own splits are kept: 7,056 train / 1,446 validation / 1,498 test |

**The images, extracted features, CSV files and trained model weights are not committed to this repository** (see `.gitignore`), because of their size and the dataset's licence. They are re-created locally by the scripts in Section 5. All scripts expect them under `AI_Image_Detection/data/processed/` and `AI_Image_Detection/results/*/models/`.

---

## 4. Repository structure

```
msaai_capstone_project/
├── README.md                     ← this file
├── requirements.txt              ← Python dependencies
├── .gitignore                    ← excludes data, model weights, CSV/NPY files and virtual environments
└── AI_Image_Detection/           ← project root (run all scripts from here)
    ├── sourcecode/
    │   ├── data_ingestion/       ← access and inspect the Hugging Face dataset
    │   ├── data_analysis/        ← sampling, data cleaning/validation and EDA
    │   └── models/
    │       ├── hog_svm/          ← Model 1: HOG + linear SVM
    │       ├── custom_cnn/       ← Model 2: CNN built from scratch
    │       └── resnet18/         ← Model 3: ResNet-18 transfer learning
    ├── outputs/figures/eda/      ← all EDA figures
    ├── results/                  ← metrics (JSON) and plots for every model and experiment
    └── figures_required/         ← curated copies of the figures and metrics used in the final report
```

### Where each required project element lives

| Required element | Files |
|---|---|
| **Data cleaning** | `data_analysis/create_10k_sample.py`, `verify_10k_sample.py`, `validate_image_integrity.py`, `detect_perceptual_duplicates.py`, `plot_perceptual_duplicates.py`, `visualize_duplicate_candidates.py` |
| **Exploratory data analysis** | `data_ingestion/dataset_distribution_analysis.py`; `data_analysis/generate_distribution_plots.py`, `visualize_representative_images.py`, `analyze_rgb_distribution.py`, `analyze_brightness_contrast.py`, `analyze_frequency_compression.py`, `plot_frequency_results.py`, `analyze_texture_edges.py`, `analyze_texture_statistics.py`, `analyze_classwise_features.py`, `analyze_feature_correlations.py` |
| **Model / pipeline design and building** | HOG feature extractor in `hog_svm/train_hog_svm.py`; `CustomCNN` class in `custom_cnn/train_custom_cnn.py`; ResNet-18 with a new two-class head in `resnet18/train_resnet18.py`; `hog_svm/verify_hog_preprocessing.py` |
| **Model training** | `hog_svm/train_hog_svm.py`, `custom_cnn/train_custom_cnn.py`, `resnet18/train_resnet18.py`, `resnet18/train_resnet18_logo.py` |
| **Model optimization** | Validation search over SVM C in `train_hog_svm.py`; `hog_svm/compare_hog_scaling.py`; `hog_svm/tune_svm_threshold.py`; LR scheduling, early stopping and checkpoint selection in `train_custom_cnn.py`; two-stage fine-tuning in `train_resnet18.py`; `resnet18/optimize_resnet18_threshold.py` |
| **Model / pipeline analysis and discussion** | Robustness: `hog_svm/evaluate_hog_robustness.py`, `custom_cnn/evaluate_custom_cnn_robustness.py`, `resnet18/evaluate_resnet18_robustness.py`. Generalization: `resnet18/train_resnet18_logo.py`. Explainability: `custom_cnn/generate_gradcam.py`, `resnet18/generate_resnet18_gradcam.py`, `custom_cnn/evaluate_foreground_background.py`, `evaluate_lizard_masking.py`, `evaluate_multi_image_masking.py` |

---

## 5. File descriptions and run order

All paths below are relative to `AI_Image_Detection/`. Run every script **from the `AI_Image_Detection/` folder**, in the order shown, for example `python sourcecode/models/hog_svm/train_hog_svm.py`. Each script resolves the project root from its own location, reads its inputs from `data/processed/` or `results/`, and writes its outputs to the folders listed.

### 5.1 Data ingestion: `sourcecode/data_ingestion/`

| File | Purpose |
|---|---|
| `dataset_config.py` | Shared constants: Hugging Face dataset ID, configuration names (`default`, `real` and the six generators), split names and the label map (0 = real, 1 = AI-generated). |
| `test_huggingface_access.py` | Checks that the dataset can be reached on Hugging Face and lists its configurations and splits without downloading images. |
| `inspect_hf_dataset.py` | Streams the dataset to inspect configurations, splits, column names, labels, generators and one example record. |
| `inspect_dataset_samples.py` | Loads one sample from each configuration and split to confirm the data format. |
| `dataset_distribution_analysis.py` | Streams the full dataset's metadata (without modifying it) and reports class, generator, split, image-size and source-overlap distributions as CSV, JSON and PNG. Run as a module: `python -m sourcecode.data_ingestion.dataset_distribution_analysis`. |
| `__init__.py` | Marks the folder as a Python package. |

### 5.2 Data sampling and cleaning: `sourcecode/data_analysis/`

| File | Purpose | Main outputs |
|---|---|---|
| `create_10k_sample.py` | Draws the stratified 10,000-image sample (seed 42) from the Hugging Face dataset, keeps the original splits, saves the images and writes the sample metadata. | `data/processed/sampled_10k/images/`, `sample_metadata.csv` |
| `verify_10k_sample.py` | Confirms that the metadata and the images on disk match (counts per class, generator and split). | console report |
| `validate_image_integrity.py` | Checks every image for existence, readability, dimensions, format and extension, and computes SHA-256 hashes to find exact duplicates. | `data/processed/sampled_10k/integrity_reports/` |
| `detect_perceptual_duplicates.py` | Finds near-duplicate images with perceptual hashing (pHash) and a BK-tree search (Hamming distance ≤ 8). | perceptual duplicate CSV and JSON |
| `plot_perceptual_duplicates.py` | Plots the Hamming distances and the generator and split relationships of the candidate pairs. | `outputs/figures/eda/perceptual_duplicates/` |
| `visualize_duplicate_candidates.py` | Shows each candidate pair side by side for manual inspection (all three pairs turned out to be different images). | `05_candidate_image_comparison.png` |

### 5.3 Exploratory data analysis: `sourcecode/data_analysis/`

| File | Purpose | Figures in `outputs/figures/eda/` |
|---|---|---|
| `generate_distribution_plots.py` | Class, generator and split distributions, a generator-by-split heat map, image resolution and a data-quality summary. | `01_`–`06_*.png` |
| `visualize_representative_images.py` | A grid of example images from each source category. | `representative_images/` |
| `analyze_rgb_distribution.py` | Pixel-intensity histograms and the mean and standard deviation of each RGB channel by generator. | `rgb_analysis/` |
| `analyze_brightness_contrast.py` | Mean brightness and RMS contrast per image, by generator. | `brightness_contrast/` |
| `analyze_frequency_compression.py` | High-frequency energy (FFT), radial frequency profiles, the effect of JPEG recompression at quality 50/75/95, and statistical tests with Benjamini–Hochberg correction and Cliff's delta. | `frequency_analysis/` |
| `plot_frequency_results.py` | Re-plots the frequency and JPEG results from the saved CSV files. | `frequency_analysis/` |
| `analyze_texture_edges.py` | Extracts four texture and edge features (Laplacian variance, edge density, mean gradient magnitude, local texture variation) and plots them by generator. | `texture_analysis/` |
| `analyze_texture_statistics.py` | Significance tests and effect sizes comparing real images with each generator. | `texture_analysis/statistics/` |
| `analyze_classwise_features.py` | Real vs. AI-generated comparison of the four features: box plots, Mann–Whitney U tests with Holm correction and Cohen's d. | class-wise plots and CSV |
| `analyze_feature_correlations.py` | Pearson and Spearman correlation matrices of the extracted features. | correlation heat maps |
| `__init__.py` | Marks the folder as a Python package. |  |

### 5.4 Model 1, HOG–SVM: `sourcecode/models/hog_svm/`

| File | Purpose | Outputs in `results/` |
|---|---|---|
| `train_hog_svm.py` | Converts images to 128 × 128 grayscale and extracts HOG features (9 orientations, 8 × 8 cells, 2 × 2 blocks, L2-Hys, 8,100 values per image). Trains a class-balanced `LinearSVC`, selects C from {0.01, 0.1, 1, 10} on validation macro-F1 (selected: **C = 0.01**), refits on train + validation and evaluates on the test set. | `hog_svm/model_configuration.json`, `test_metrics.json`, `plots/` |
| `verify_hog_preprocessing.py` | Reloads the saved model and cached test features and checks that they reproduce the saved test predictions. | console report |
| `compare_hog_scaling.py` | Optimization experiment: adds `StandardScaler` before the SVM and repeats the C search over {0.001 … 10}. | `hog_svm_scaling/` |
| `tune_svm_threshold.py` | Optimization experiment: tunes the SVM decision threshold on the **validation** set by macro-F1, then reports test results at that threshold. | `hog_svm/tuned_threshold_test_metrics.json` |
| `evaluate_hog_robustness.py` | Re-extracts HOG features from transformed test images (JPEG, resize, blur, brightness, contrast) and evaluates the saved model. Includes a parity check against the original predictions. | `hog_svm_robustness/` |

### 5.5 Model 2, Custom CNN (built from scratch): `sourcecode/models/custom_cnn/`

| File | Purpose | Outputs in `results/` |
|---|---|---|
| `train_custom_cnn.py` | Defines the `CustomCNN`: three Conv–BatchNorm–ReLU–MaxPool blocks (32/64/128 channels), adaptive average pooling, dropout 0.4/0.3 and a two-logit output, 102,082 parameters. Trains it with class-weighted cross-entropy, AdamW (LR 0.001, weight decay 0.0001), batch size 16, at most 20 epochs, ReduceLROnPlateau and early stopping on validation macro-F1, and seed 42. Saves the best checkpoint, training curves and test metrics. | `custom_cnn/metrics/`, `plots/` |
| `evaluate_custom_cnn_robustness.py` | Evaluates the trained CNN on the ten transformed versions of the test set, overall and per generator. | `custom_cnn_robustness/` |
| `generate_gradcam.py` | Grad-CAM heat maps from the last convolutional block for correct real, correct AI and misclassified SD 1.5 test images. | `custom_cnn/gradcam/` |
| `evaluate_foreground_background.py` | Explainability experiment: segments a test image with DeepLabV3 (ResNet-50) and compares the CNN's prediction on the original, foreground-only and background-only versions. | `custom_cnn/foreground_background/` |
| `evaluate_lizard_masking.py` | The same masking test using text-prompted CLIPSeg segmentation ("a blue lizard") on an SD 1.5 image. | `custom_cnn/lizard_masking/` |
| `evaluate_multi_image_masking.py` | Repeats the foreground/background masking test on several images and compares them. | `custom_cnn/multi_image_masking/` |

### 5.6 Model 3, ResNet-18 transfer learning: `sourcecode/models/resnet18/`

| File | Purpose | Outputs in `results/` |
|---|---|---|
| `train_resnet18.py` | Loads ImageNet-pretrained ResNet-18 and replaces the head with a two-class layer. Training has two stages: Stage 1 trains only the head (4 epochs, LR 0.001); Stage 2 unfreezes Layer 4 plus the head (6 epochs, LR 0.0001). Both use AdamW, weight decay 0.0001, class-weighted cross-entropy and batch size 16. Keeps the checkpoint with the best validation macro-F1 (epoch 8). | `resnet18/metrics/`, `plots/` |
| `optimize_resnet18_threshold.py` | Sweeps the decision threshold on the **validation** set and reports the macro-F1-optimal threshold (0.38). Test results remain at 0.50. | `resnet18/threshold_optimization/` |
| `evaluate_resnet18_robustness.py` | Evaluates ResNet-18 on the ten transformed test sets with per-class reports. Uses the current working directory as the project root, so run it from `AI_Image_Detection/`. | `resnet18_robustness/` |
| `train_resnet18_logo.py` | Leave-one-generator-out experiment: six folds, each training on real images plus five generators and testing on 214 real images plus 214 images from the held-out generator. Saves every fold separately and skips completed folds. | `resnet18_logo/held_out_*/`, `logo_aggregate_metrics.json` |
| `generate_resnet18_gradcam.py` | Grad-CAM heat maps from the last residual block (`layer4[-1]`) for selected test predictions. | `resnet18/gradcam/` |

### 5.7 Results and figures

| Folder | Contents |
|---|---|
| `results/hog_svm/` | HOG–SVM configuration, test metrics, tuned-threshold metrics, confusion matrix and ROC curve |
| `results/hog_svm_scaling/` | Results of the feature-scaling experiment |
| `results/hog_svm_robustness/` | Robustness configuration, baseline parity check and plots |
| `results/custom_cnn/` | CNN test metrics, training curves (loss, macro-F1, accuracy), Grad-CAM images and masking experiments |
| `results/custom_cnn_robustness/` | CNN robustness configuration and plots |
| `results/resnet18/` | ResNet-18 test metrics, training curves, confusion matrix, threshold analysis and Grad-CAM images |
| `results/resnet18_robustness/` | Per-condition classification reports and plots |
| `results/resnet18_logo/` | Metrics for each held-out generator and the aggregate across folds |
| `outputs/figures/eda/` | All EDA figures, grouped by analysis |
| `figures_required/` | Copies of the Grad-CAM overlays and LOGO metrics selected for the final report |

---

## 6. How to reproduce

### Environment
```bash
git clone https://github.com/bharath-ts/msaai_capstone_project.git
cd msaai_capstone_project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd AI_Image_Detection
```
Python 3.10 or newer is recommended. All experiments in the report were run on a **CPU**. Main ResNet-18 training took about 54 minutes, and each leave-one-generator-out fold took one hour or more. A CUDA GPU is used automatically if one is available.

### Run order
```bash
# 1. Data access and sampling
python sourcecode/data_ingestion/test_huggingface_access.py
python -m sourcecode.data_ingestion.dataset_distribution_analysis
python sourcecode/data_analysis/create_10k_sample.py
python sourcecode/data_analysis/verify_10k_sample.py

# 2. Data cleaning
python sourcecode/data_analysis/validate_image_integrity.py
python sourcecode/data_analysis/detect_perceptual_duplicates.py
python sourcecode/data_analysis/plot_perceptual_duplicates.py
python sourcecode/data_analysis/visualize_duplicate_candidates.py

# 3. Exploratory data analysis
python sourcecode/data_analysis/generate_distribution_plots.py
python sourcecode/data_analysis/visualize_representative_images.py
python sourcecode/data_analysis/analyze_rgb_distribution.py
python sourcecode/data_analysis/analyze_brightness_contrast.py
python sourcecode/data_analysis/analyze_frequency_compression.py
python sourcecode/data_analysis/plot_frequency_results.py
python sourcecode/data_analysis/analyze_texture_edges.py
python sourcecode/data_analysis/analyze_texture_statistics.py
python sourcecode/data_analysis/analyze_classwise_features.py
python sourcecode/data_analysis/analyze_feature_correlations.py

# 4. Model 1: HOG–SVM (training, optimization, analysis)
python sourcecode/models/hog_svm/train_hog_svm.py
python sourcecode/models/hog_svm/verify_hog_preprocessing.py
python sourcecode/models/hog_svm/compare_hog_scaling.py
python sourcecode/models/hog_svm/tune_svm_threshold.py
python sourcecode/models/hog_svm/evaluate_hog_robustness.py

# 5. Model 2: Custom CNN
python sourcecode/models/custom_cnn/train_custom_cnn.py
python sourcecode/models/custom_cnn/evaluate_custom_cnn_robustness.py
python sourcecode/models/custom_cnn/generate_gradcam.py
python sourcecode/models/custom_cnn/evaluate_foreground_background.py
python sourcecode/models/custom_cnn/evaluate_lizard_masking.py
python sourcecode/models/custom_cnn/evaluate_multi_image_masking.py

# 6. Model 3: ResNet-18
python sourcecode/models/resnet18/train_resnet18.py
python sourcecode/models/resnet18/optimize_resnet18_threshold.py
python sourcecode/models/resnet18/evaluate_resnet18_robustness.py
python sourcecode/models/resnet18/generate_resnet18_gradcam.py
python sourcecode/models/resnet18/train_resnet18_logo.py
```

### Reproducibility notes
- Random seed 42 is used for sampling, model initialization and data loading.
- The validation partition is used for every selection decision (C, scaling, thresholds, learning-rate schedule, early stopping and checkpoints). The test partition is used only for final evaluation.
- Robustness transformations are applied **at test time only** and are never used for training or tuning.

---

## 7. Final deliverables

- **Final report:** *Detecting AI-Generated Images: A Comparative Study of Deep Learning, Explainability, and Robustness* (submitted on Canvas)
- **Presentation:** recorded team presentation (submitted on Canvas)
- **Code:** this repository

## 8. Acknowledgements and references

- Dataset: Shanmuk4622. *AI-image-detection-dataset*. Hugging Face. https://huggingface.co/datasets/Shanmuk4622/ai-image-detection-dataset
- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Libraries: PyTorch, torchvision, scikit-learn, scikit-image, Hugging Face `datasets` and `transformers`, NumPy, pandas, SciPy, Matplotlib, seaborn, ImageHash.
- **Use of AI tools:** Claude (Anthropic) was used to help write this README. All code, experiments and results are the team's own.

The full reference list is in the final report.
