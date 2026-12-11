# NIGHTVISION

**Image Denoising and Quality Enhancement for Low-Light Images Using Spatial Domain Filters**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B.svg)](https://streamlit.io/)

---

## 1. Overview

Images captured in low-light environments frequently suffer from severe underexposure, poor dynamic contrast, and amplified sensor noise (Gaussian noise and salt-and-pepper impulse noise).

**NIGHTVISION** is a modular Python digital image processing system and interactive web application designed to enhance **low-light images** without machine learning or external model weights. It combines spatial domain filtering, power-law gamma scaling, and Contrast-Limited Adaptive Histogram Equalization (CLAHE) operating exclusively on the lightness ($L^*$) channel in the **CIE LAB** colour space to improve visibility while preserving original chromaticity.

A primary use case for this system is **low-light surveillance**, alongside general night photography and dimly lit indoor or outdoor imagery.

---

## 2. Project Architecture

```text
NIGHTVISION/
│
├── app.py                      # Interactive Streamlit web application
├── .streamlit/config.toml      # Dark night-vision UI theme configuration
│
├── image_processing/
│   ├── __init__.py             # Public API exports
│   ├── filters.py              # Spatial domain filters (Mean, Median, Gaussian)
│   ├── enhancement.py          # Enhancement algorithms (HE, CLAHE, Gamma, Stretching)
│   ├── pipeline.py             # RGB-to-LAB integrated enhancement pipeline
│   └── evaluation.py           # Quantitative metrics: MSE, PSNR, SSIM
│
├── sample_images/
│   ├── our485/                 # LOL training split (485 low/high pairs)
│   └── eval15/                 # LOL evaluation split (15 low/high pairs)
│
├── output/                     # Generated visual outputs, charts, and CSVs
│   ├── enhancement_tests/      # Enhancement algorithm comparisons
│   ├── pipeline_tests/         # Integrated pipeline test results
│   └── evaluation_tests/       # Benchmark CSVs and comparison charts
│
├── test_filters.py             # Spatial filter tests & known-answer assertions
├── test_enhancement.py         # Enhancement tests & known-answer assertions
├── test_pipeline.py            # RGB-to-LAB pipeline tests & colour checks
├── test_evaluation.py          # Metric unit tests, LOL & noisy-input benchmarks
├── requirements.txt            # Project dependencies
├── LICENSE                     # MIT License
└── README.md                   # Project documentation
```

---

## 3. Core Modules & Implementation Details

### 3.1 Spatial Domain Filtering (`image_processing/filters.py`)
Provides 2D spatial convolution and non-linear filtering for single-channel `uint8` grayscale images:
- **Mean Filter (`apply_mean_filter`)**: Uniform box filter with kernel sizes $k \in \{3, 5, 7\}$, attenuating high-frequency noise at the cost of edge softening.
- **Median Filter (`apply_median_filter`)**: Non-linear rank-order filter replacing each pixel with its neighbourhood median, effectively removing impulse (salt-and-pepper) noise while preserving edges.
- **Gaussian Filter (`apply_gaussian_filter`)**: 2D weighted smoothing where $\sigma$ is automatically computed from the kernel size, attenuating Gaussian sensor noise naturally.
- **Border Handling & Validation**: Uses `cv2.BORDER_REFLECT_101` and enforces 2D `uint8` non-empty arrays with $k \in \{3, 5, 7\}$.

### 3.2 Tonal & Contrast Enhancement (`image_processing/enhancement.py`)
Enhances illumination and dynamic range on single-channel `uint8` images:
- **Global Histogram Equalization (`apply_histogram_equalization`)**: Flattens the global intensity histogram across $[0, 255]$.
- **CLAHE (`apply_clahe`)**: Contrast-Limited Adaptive Histogram Equalization operates on local tiles (e.g., $8 \times 8$) and clips contrast redistribution above `clip_limit` (e.g., $2.0$) to limit noise amplification in uniform dark regions.
- **Gamma Correction (`apply_gamma_correction`)**: Non-linear power-law transform implemented via a vectorized 256-entry lookup table (LUT):
  $$I_{\text{out}} = 255 \times \left(\frac{I_{\text{in}}}{255}\right)^{\gamma}$$
  Values $\gamma < 1.0$ expand dark shadow intensities, $\gamma = 1.0$ leaves intensities unchanged, and $\gamma > 1.0$ darkens the image.
- **Contrast Stretching (`apply_contrast_stretching`)**: Linear min-max normalization stretching the active intensity range to $[0, 255]$ (with a uniform-image guard).

### 3.3 Integrated RGB-to-LAB Pipeline (`image_processing/pipeline.py`)
Processes 3-channel RGB `uint8` images while minimizing colour distortion:
1. **Validation**: Verifies 3-channel RGB `uint8` array and finite positive hyperparameters.
2. **Color Space Conversion**: Converts RGB to **CIE LAB** via `cv2.COLOR_RGB2LAB`.
3. **L-Channel Isolation**: Extracts $L^*$ (lightness, $[0, 255]$) and leaves $a^*$ and $b^*$ untouched.
4. **Luminance Processing**: Applies the selected spatial filter (`none`, `mean`, `median`, or `gaussian`), then Gamma correction, and optionally CLAHE. Treating normalized $L^*$ as a perceptual lightness proxy allows interactive brightness and local-contrast tuning without shifting hue or saturation.
5. **Reconstruction**: Merges processed $L^*$ with original $a^*, b^*$ and converts back to RGB via `cv2.COLOR_LAB2RGB`.

```text
RGB Input ──> RGB to LAB ──> Extract L* ──> [Filter] ──> [Gamma] ──> [CLAHE] ──> Merge with a*, b* ──> LAB to RGB ──> RGB Output
```

### 3.4 Quantitative Evaluation (`image_processing/evaluation.py`)
Computes objective fidelity metrics against a reference image (`uint8` 2D grayscale or 3-channel RGB):
- **Mean Squared Error (MSE)**: $\text{MSE} = \frac{1}{N} \sum (I_{\text{ref}} - I_{\text{proc}})^2$
- **Peak Signal-to-Noise Ratio (PSNR)**: $\text{PSNR} = 10 \cdot \log_{10}\left(\frac{255^2}{\text{MSE}}\right)$ (dB); returns $\infty$ for identical images.
- **Structural Similarity Index (SSIM)**: Computed via `skimage.metrics.structural_similarity(..., data_range=255)` (requires minimum image dimensions of $7 \times 7$).

---

## 4. Benchmark & Empirical Results

All metrics below are directly reproduced by `python test_evaluation.py` using paired low-light and normal-light images from the **LOL (Low-Light) dataset** ([Wei et al., BMVC 2018](https://daooshee.github.io/BMVC2018website/)). Timings were measured on Windows CPU (exact latency is machine-dependent).

### 4.1 6-Configuration Comparison (`our485` 5-Image Subset: `10, 100, 101, 102, 103`)

**Baseline (Raw Low-Light vs. Normal-Light Reference):** Average MSE = **9406.49**, PSNR = **9.03 dB**, SSIM = **0.1620**.

| Configuration | Denoising | Gamma ($\gamma$) | CLAHE | Avg MSE | Avg PSNR (dB) | Avg SSIM | Avg Time (ms) |
|---|---|---|---|---|---|---|---|
| 1. No Denoising + Gamma | None | 0.6 | Off | 5960.93 | 11.51 | 0.4416 | 4.94 |
| 2. Mean + Gamma | Mean ($3\times3$) | 0.6 | Off | 5957.88 | 11.49 | 0.4311 | 5.12 |
| 3. Median + Gamma | Median ($3\times3$) | 0.6 | Off | 5984.05 | 11.47 | 0.4315 | 4.26 |
| 4. Gaussian + Gamma | Gaussian ($3\times3$) | 0.6 | Off | 5940.38 | 11.51 | 0.4431 | 4.11 |
| 5. Gaussian + CLAHE | Gaussian ($3\times3$) | 1.0 | On (2.0) | 6818.43 | 10.73 | 0.3906 | 5.61 |
| **6. Gaussian + Gamma + CLAHE** | **Gaussian ($3\times3$)** | **0.6** | **On (2.0)** | **4472.20** | **13.05** | **0.5514** | **5.73** |

*(CSV artifact: [`output/evaluation_tests/configuration_comparison.csv`](output/evaluation_tests/configuration_comparison.csv))*

### 4.2 Full `eval15` Evaluation Split (All 15 Pairs)

**Baseline (Raw Low-Light vs. Reference):** Average MSE = **12613.62**, PSNR = **7.77 dB**, SSIM = **0.1914**.

| Configuration | Avg MSE | Avg PSNR (dB) | Avg SSIM |
|---|---|---|---|
| 1. No Denoising + Gamma | 8097.53 | 9.97 | 0.4406 |
| 2. Mean + Gamma | 8097.06 | 9.96 | 0.4208 |
| 3. Median + Gamma | 8108.64 | 9.95 | 0.4232 |
| 4. Gaussian + Gamma | 8081.22 | 9.98 | 0.4302 |
| 5. Gaussian + CLAHE | 9562.83 | 9.14 | 0.3525 |
| **6. Gaussian + Gamma + CLAHE** | **6288.64** | **11.23** | **0.5258** |

### 4.3 Noisy-Input Denoising Benchmark (Synthetic Noise on `our485` 5-Image Subset)

Because clean LOL pairs contain minimal impulse noise, `Median` scores lowest in PSNR on clean pairs alone. To evaluate denoising on its intended task, Gaussian noise ($\sigma = 20$) and Salt & Pepper noise ($4\%$) were added before running `enhance_image(..., gamma=0.6, use_clahe=True)`:

| Noise Model | Filter (`k=3`) | Avg MSE | Avg PSNR (dB) | Avg SSIM |
|---|---|---|---|---|
| **Gaussian ($\sigma = 20$)** | None | 4628.37 | 12.10 | 0.1173 |
| Gaussian ($\sigma = 20$) | Mean | 3790.68 | 13.21 | 0.2187 |
| Gaussian ($\sigma = 20$) | Median | 4274.29 | 12.77 | 0.1993 |
| **Gaussian ($\sigma = 20$)** | **Gaussian** | **3764.74** | **13.26** | **0.2241** |
| **Salt & Pepper ($4\%$)** | None | 5200.43 | 11.61 | 0.2268 |
| Salt & Pepper ($4\%$) | Mean | 4498.01 | 12.41 | 0.2238 |
| **Salt & Pepper ($4\%$)** | **Median** | **4660.40** | **12.82** | **0.5312** |
| Salt & Pepper ($4\%$) | Gaussian | 4581.21 | 12.31 | 0.2271 |

> **Key Insights:**
> - **Best of the six tested configurations:** Configuration 6 (**Gaussian + Gamma + CLAHE**) achieves the highest PSNR and SSIM on both the 5-image `our485` subset (+4.02 dB PSNR, +0.3894 SSIM over baseline) and `eval15` (+3.46 dB PSNR, +0.3344 SSIM). Note that this is the best among the six fixed configurations tested rather than a global optimum across all possible parameters.
> - **Gamma vs. CLAHE:** CLAHE alone without gamma brightening (Config 5: 10.73 dB on `our485`, 9.14 dB on `eval15`) underperforms Gamma alone (Config 1: 11.51 dB / 9.97 dB), showing that global luminance lifting ($\gamma < 1.0$) is essential before local contrast enhancement.
> - **Denoising trade-offs:** Under Gaussian sensor noise, the **Gaussian** filter gives the best PSNR and SSIM; under Salt & Pepper impulse noise, the **Median** filter dramatically outperforms linear filters (+0.30 SSIM over Mean/Gaussian).

---

## 5. Known Characteristics & Limitations

- **8-Bit CIE LAB Gamut Quantization**: Mapping continuous CIE LAB values into 8-bit integers (`cv2.COLOR_RGB2LAB` / `cv2.COLOR_LAB2RGB`) introduces minor round-trip quantization error even with identity settings (`denoise_method="none", gamma=1.0, use_clahe=False`). On LOL low-light images the mean pixel error is `< 1.0` (about `0.88`, max `5`), whereas on highly saturated random colours the maximum single-channel error can reach `~20–22`.
- **Sensor Information Limit**: Spatial filtering and luminance enhancement improve visibility of captured pixel data; they cannot reconstruct optical details that were never recorded by the camera sensor.
- **Dataset Attribution**: Sample low/high image pairs in `sample_images/` are from the **LOL (Low-Light) Dataset** — Chen Wei, Wenjing Wang, Wenhan Yang, and Jiaying Liu, *"Deep Retinex Decomposition for Low-Light Enhancement"*, BMVC 2018. Samples from `eval15/` are also used for qualitative pipeline tests and the landing-page preview.

---

## 6. Setup, Running the App & Tests

### 6.1 Prerequisites & Installation
- Python 3.10+
- Virtual environment recommended

```bash
git clone https://github.com/Tarun-Sam/nightvision-image-enhancement.git
cd nightvision-image-enhancement
pip install -r requirements.txt
```

### 6.2 Launch the Streamlit Web Application
```bash
streamlit run app.py
```

### 6.3 Run Test & Benchmark Suites
```bash
# 1. Spatial filters (shape, dtype, validation, known-answer checks)
python test_filters.py

# 2. Enhancement algorithms (HE, CLAHE, Gamma LUT, Contrast Stretching)
python test_enhancement.py

# 3. Integrated RGB-to-LAB pipeline (colour preservation, edge cases)
python test_pipeline.py

# 4. Evaluation metrics, noisy-input benchmark & eval15 benchmark
python test_evaluation.py

# Optional: include all 485 our485 image pairs
python test_evaluation.py --full
```

All generated visual comparisons, CSV summaries, and charts are saved in `output/`.

---

## 7. Project Status

- [x] Spatial domain denoising filters (`image_processing/filters.py`)
- [x] Contrast and tonal enhancement algorithms (`image_processing/enhancement.py`)
- [x] RGB-to-LAB colour processing pipeline (`image_processing/pipeline.py`)
- [x] Objective evaluation metrics and benchmarks (`image_processing/evaluation.py`)
- [x] Interactive Streamlit web application (`app.py`)
