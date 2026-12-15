# Fruit Image Reconstruction and Generation with Autoencoders (CAE vs VAE)

This repository contains my COSC6051 Deep Learning lab project on learning compressed representations of fruit images using unsupervised neural networks built from scratch in TensorFlow/Keras.

The project compares two architectures trained on the same 64x64 RGB fruit dataset for 300 epochs each:
1. **Convolutional Autoencoder (CAE)** — a standard deterministic encoder-decoder optimized directly for pixel reconstruction (MSE).
2. **Variational Autoencoder (VAE)** — a probabilistic encoder-decoder trained with summed squared reconstruction error plus a KL divergence penalty (using linear KL warmup over the first 80 epochs).

---

## Project Structure

```text
deep-learning-aol-lab/
├── dataset/                   # Fresh fruit PNGs (freshapples, freshbanana, freshoranges)
├── main.py                    # End-to-end runnable script covering all 9 sections
├── fruit_autoencoder.ipynb    # Executed notebook with inline outputs, plots, and notes
├── outputs/                   # Generated figures and results_summary.json
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Setup and Running

Install the required packages (tested on Python 3.13 with TensorFlow 2.21):

```bash
pip install -r requirements.txt
```

Run the full pipeline (EDA, preprocessing, augmentation, 300-epoch CAE, 300-epoch VAE, latent space projections, and side-by-side comparison):

```bash
python main.py
```

All charts and `results_summary.json` are saved into `outputs/`, and trained encoder/decoder weights are saved into `models/`. If you already trained the CAE and only want to re-run the VAE and comparison step, pass `--skip-cae`.

You can also read through [fruit_autoencoder.ipynb](fruit_autoencoder.ipynb) directly on GitHub to view every code block, training log, and chart inline.

---

## 1. Exploratory Data Analysis (EDA)

The dataset holds **656 `.png` images** across three well-balanced classes (all stored in 4-channel `RGBA` mode with opaque alpha `255`):

| Class | Images | Share | Width Range (Median) | Height Range (Median) | Median Aspect (W/H) | Mean Brightness | Mean Contrast |
|---|---:|---:|---|---|---:|---:|---:|
| `freshapples` | 232 | 35.4% | 150–584 px (376) | 142–510 px (384) | 1.01 | 188.2 ± 21.0 | 61.1 |
| `freshbanana` | 218 | 33.2% | 174–862 px (532) | 128–496 px (391) | 1.38 | 222.9 ± 22.7 | 32.0 |
| `freshoranges` | 206 | 31.4% | 144–750 px (355) | 138–478 px (330) | 1.11 | 189.7 ± 13.8 | 49.0 |

A few things stood out immediately when looking at the images and summary charts:
- **Resolution and aspect ratio vary a lot by class.** Apples and oranges sit close to a 1:1 square ratio, while bananas stretch noticeably wider (up to 862 px wide). Resizing everything into a 64x64 square slightly compresses wide banana bunches horizontally.
- **Lighting and backgrounds are mostly studio white, but not always.** Most photos sit on clean bright backdrops with soft drop shadows and glossy highlights (even water droplets on several apples), yet a smaller subset uses pink, light blue, or wooden-table backgrounds. Bananas show the highest average luminance (222.9) and lowest contrast (32.0) because slender yellow shapes leave a lot of bright white space around them.
- **Subject count is mixed.** Alongside single centered fruits, there are bunches of 2–4 bananas, pairs of stacked/overlapping oranges, orange wedges, and apples/oranges with stems and leaves attached.

![Sample Fruit Images](outputs/01_eda_samples.png)
![EDA Distributions](outputs/02_eda_distributions.png)

---

## 2. Dataset Loading and Preprocessing

The dataset directory is assigned via the `PATH` variable in `main.py` and loaded with PIL/NumPy:
- Every image is converted explicitly from `RGBA` to 3-channel **RGB**.
- Images are resized uniformly to `64 x 64` using bilinear resampling.
- The combined array `(656, 64, 64, 3)` is cast to `float32` and normalized into `[0.0, 1.0]` by dividing pixel values by `255.0`.

---

## 3. Stratified Splitting and Data Augmentation

With only 656 images total, overfitting is a real risk over 300 epochs. I split the dataset **first** using an 80/20 **stratified split** (`random_state=42`) so that augmented copies of test images can never leak into the training set:

- **Train set:** 524 images (`freshapples`: 185 / 35.3%, `freshbanana`: 174 / 33.2%, `freshoranges`: 165 / 31.5%)
- **Test set:** 132 images (`freshapples`: 47 / 35.6%, `freshbanana`: 44 / 33.3%, `freshoranges`: 41 / 31.1%)

Augmentation is applied on the fly to the training batches only: random horizontal flips, mild rotation (±8% of a full turn), subtle zoom (±8%), and gentle contrast jitter (±10%). Using `fill_mode="nearest"` on rotation and zoom keeps the white studio backgrounds clean instead of introducing dark black triangles in the corners.

![Data Augmentation Samples](outputs/03_data_augmentation.png)

---

## 4. Model Architectures

Both models compress a `64 x 64 x 3` image (`12,288` input values) down to a **64-dimensional latent vector** (a **192:1** compression ratio) and reconstruct it back to `64 x 64 x 3`.

### First Model: Convolutional Autoencoder (CAE)
- **Encoder (`652,064` params):** Four strided `Conv2D` blocks (`32 -> 64 -> 128 -> 256`, `kernel_size=3`, `strides=2`, `padding="same"`), each followed by `BatchNormalization` and `LeakyReLU(0.2)`, downsampling `64 -> 32 -> 16 -> 8 -> 4`, then `Flatten` and `Dense(64)`.
- **Decoder (`984,931` params):** `Dense(4 * 4 * 256)` + `BN` + `LeakyReLU(0.2)` -> `Reshape((4, 4, 256))`, followed by four `Conv2DTranspose` blocks (`128 -> 64 -> 32 -> 32`, `kernel_size=4`, `strides=2`, `padding="same"`) with `BN` and `LeakyReLU(0.2)`, and a final `Conv2D(3, kernel_size=3, padding="same", activation="sigmoid")`.
- **Total parameters:** `1,636,995`.

**Why this layout?**
- Strided convolutions let the encoder learn its downsampling filters instead of throwing away fine position cues like `MaxPooling` does.
- `BatchNormalization` paired with `LeakyReLU(0.2)` keeps gradients healthy over 300 epochs and avoids dead neurons.
- In the decoder, using `kernel_size=4` with `strides=2` (evenly divisible) plus a trailing 3x3 `Conv2D` layer removes checkerboard artifacts that often show up with `kernel_size=3` transposed convolutions.
- A `sigmoid` output layer matches the `[0, 1]` pixel normalization cleanly.

### Second Model: Variational Autoencoder (VAE)
I chose a **Variational Autoencoder (VAE)** as the second model because it directly addresses the biggest weakness of a standard CAE: while a CAE only cares about reconstructing training images accurately, its latent space is unconstrained and full of gaps, so sampling a random latent point rarely produces a sensible fruit. A VAE enforces a smooth Gaussian prior `N(0, I)` on the latent distribution, making it genuinely generative.

- **Encoder (`1,472,352` params):** Same 4-stage strided convolutional backbone (`32 -> 64 -> 128 -> 256`), followed by `Flatten` -> `Dense(256)` + `BN` + `LeakyReLU(0.2)` -> two parallel linear heads for `z_mean (64)` and `z_log_var (64)`, feeding a custom `Sampling` layer (`z = z_mean + exp(0.5 * z_log_var) * eps`).
- **Decoder (`984,931` params):** Identical architecture and capacity to the CAE decoder so the comparison stays fair.
- **Total parameters:** `2,457,283`.
- **Loss & KL annealing:** Summed squared reconstruction error over all pixels plus `beta * KL_divergence`, where `beta` ramps linearly from `0.0` to `0.5` over the first 80 epochs. Warming up the KL weight lets the network learn shapes and colors first before tightening the latent distribution, avoiding posterior collapse.

---

## 5. Training Results (300 Epochs)

Both models were trained for **300 epochs** with the **Adam** optimizer (`lr=1e-3`, batch size `32`, `ReduceLROnPlateau` halving LR on validation plateau).

- **CAE:** Trained in `787.0 s` (`13.1 min` on CPU). Validation MSE dropped from `0.12876` at epoch 1 down to `0.00423` at epoch 300 (`Train MSE: 0.00339`), with minimal train-val gap thanks to augmentation.
- **VAE:** Trained in `818.9 s` (`13.7 min` on CPU). Summed reconstruction loss dropped from `910.64` to `63.87`, KL divergence stabilized neatly around `63.91` (no collapse), and validation pixel MSE reached `0.00526`.

![CAE Training Loss](outputs/04_cae_training_loss.png)
![VAE Training Loss](outputs/07_vae_training_loss.png)

---

## 6. Reconstruction Results (10 Unseen Test Images)

Below are 10 balanced unseen test images (4 apples, 3 bananas, 3 oranges) compared directly across both models:

![CAE Reconstructions](outputs/05_cae_reconstructions.png)
![VAE Reconstructions](outputs/08_vae_reconstructions.png)
![Side-by-Side Comparison](outputs/11_comparison_reconstructions.png)

Both models recover the fruit class, color palette (including red vs. green apples), curved banana contours, citrus stems/leaves, and even an orange slice resting in front of a whole orange. CAE edges and specular highlights are noticeably crisper (typically ~0.7 to 1.7 dB higher PSNR per image), whereas VAE reconstructions look slightly softer — the classic effect of regularizing the latent bottleneck toward a unit Gaussian.

---

## 7. Latent Space Visualization & VAE Sampling

Extracting the 64-D latent vectors for all 656 fruit images and projecting them with **PCA** and **t-SNE** highlights how differently the two models organize visual features without seeing any class labels:

![CAE vs VAE Latent Space](outputs/12_comparison_latent_space.png)

- **Scale and regularization:** CAE latent vectors are unbounded (`std = 6.29`, PCA spanning roughly `-30` to `+35`), whereas VAE `z_mean` stays tightly packed around zero (`std = 0.86`, PCA spanning `-4` to `+4`).
- **Unsupervised sub-clustering:** In the CAE t-SNE plot, `freshapples` splits into two distinct islands because the model groups **green apples** separately from **red apples** purely by raw color. In the VAE t-SNE plot, KL regularization pulls the fruit categories into cleaner contiguous regions, raising the 2D t-SNE Silhouette score from **0.215 (CAE)** to **0.304 (VAE)**.
- **Generative sampling:** Because VAE's latent space follows `N(0, I)`, decoding random Gaussian vectors generates recognizable fruit-like images, and linearly interpolating between an encoded green apple and an encoded orange produces a smooth color-and-shape transition:

![VAE Generation and Interpolation](outputs/10_vae_generation_interpolation.png)

---

## 8. Model Comparison Summary

| Metric (Unseen Test Set, N = 132) | CAE | VAE | Better Model |
|---|---:|---:|---|
| Test MSE (lower is better) | **0.00423** | 0.00528 | CAE |
| Test MAE (lower is better) | **0.03471** | 0.04007 | CAE |
| Test RMSE (lower is better) | **0.06500** | 0.07267 | CAE |
| Test PSNR (higher is better) | **24.70 dB** | 23.61 dB | CAE (+1.09 dB) |
| Test SSIM (higher is better) | **0.7715** | 0.7461 | CAE (+0.0254) |
| Per-Class SSIM — Apples / Banana / Oranges | **0.800 / 0.724 / 0.790** | 0.776 / 0.695 / 0.767 | CAE |
| Latent 64D Silhouette / Davies-Bouldin | **0.063 / 3.776** | 0.041 / 4.415 | CAE |
| Latent t-SNE 2D Silhouette (higher is better) | 0.215 | **0.304** | VAE (+0.089) |
| Latent Space Std Dev (regularization) | 6.288 | **0.858** | VAE (close to 1.0) |
| Can Sample New Fruits from `N(0, I)`? | No | **Yes** | VAE |
| Total Parameters | **1,636,995** | 2,457,283 | CAE (lighter) |
| Training Time (300 epochs, CPU) | **787.0 s** | 818.9 s | Similar |

![Quantitative Metrics Comparison](outputs/13_comparison_metrics.png)

### Key Takeaways
- **Choose CAE when reconstruction fidelity or compression is the goal.** Without a KL penalty competing against pixel accuracy, the CAE beats the VAE across every error metric on all three classes (reaching `24.96 dB` PSNR on oranges and `0.800` SSIM on apples).
- **Choose VAE when representation smoothness and generation matter.** Giving up roughly `1.1 dB` of PSNR buys a compact, continuous Gaussian latent space with stronger local manifold clustering (`t-SNE Silhouette 0.304` vs `0.215`), smooth cross-fruit interpolation, and the ability to sample new images directly from noise.
- **Hardest class for both models:** `freshbanana` consistently scores lowest on SSIM (`0.724` CAE, `0.695` VAE) and PSNR (`24.23` / `23.15 dB`), largely because thin curved tips, dark stems, multi-banana bunches, and wide aspect ratios lose more fine detail at `64 x 64` than round apples and oranges do.
