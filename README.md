# Fruit Image Reconstruction and Generation (CAE vs VAE)

Deep Learning lab project (COSC6051) comparing two custom autoencoder models built from scratch in TensorFlow/Keras on the fresh fruit dataset (`freshapples`, `freshbanana`, and `freshoranges`).

Both models are trained for 300 epochs on 64x64 RGB images:
1. Convolutional Autoencoder (CAE), optimized directly with pixel-level MSE loss.
2. Variational Autoencoder (VAE), trained with summed squared reconstruction error plus a KL divergence term with linear warmup over the first 80 epochs.

## Files

- `dataset/`: 656 fruit PNGs split into `freshapples`, `freshbanana`, and `freshoranges`
- `main.py`: full script covering EDA, preprocessing, augmentation, CAE, VAE, latent space plots, and comparison
- `fruit_autoencoder.ipynb`: notebook version with outputs and figures saved inline
- `outputs/`: saved plots and `results_summary.json`
- `requirements.txt`: Python package list

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

Running `main.py` saves all plots to `outputs/` and model weights to `models/`. If you just want to read through the results and charts without training for ~26 minutes on CPU, open `fruit_autoencoder.ipynb`.

## 1. Exploratory Data Analysis

Checking the dataset folder gives 656 `.png` files across three fairly balanced classes. All of them are stored in `RGBA` mode with opaque alpha (255), so converting to RGB does not leave black transparency edges.

| Class | Images | Share | Width (Median) | Height (Median) | Median Aspect (W/H) | Mean Brightness | Mean Contrast |
|---|---:|---:|---|---|---:|---:|---:|
| `freshapples` | 232 | 35.4% | 150-584 px (376) | 142-510 px (384) | 1.01 | 188.2 +/- 21.0 | 61.1 |
| `freshbanana` | 218 | 33.2% | 174-862 px (532) | 128-496 px (391) | 1.38 | 222.9 +/- 22.7 | 32.0 |
| `freshoranges` | 206 | 31.4% | 144-750 px (355) | 138-478 px (330) | 1.11 | 189.7 +/- 13.8 | 49.0 |

Looking through the sample grid and distributions:
- Apples and oranges are mostly close to square, while banana images tend to be much wider than tall (up to 862 px wide). Resizing everything into a 64x64 square squeezes wider banana bunches a bit horizontally.
- Most photos sit on bright white studio backgrounds with soft shadows and glossy highlights, though a handful have pink, blue, or wooden table backdrops. Bananas end up with the highest average brightness (222.9) and lowest contrast (32.0) because thin yellow bananas leave more white space in the frame.
- Subject count varies from single centered fruits to bunches of 2-4 bananas, stacked oranges, orange slices, and fruits with stems or leaves.

![Sample Fruit Images](outputs/01_eda_samples.png)
![EDA Distributions](outputs/02_eda_distributions.png)

## 2. Dataset Loading and Preprocessing

The dataset directory is set via the `PATH` variable in `main.py`. Every image is loaded in RGB mode, resized to `64 x 64` with bilinear interpolation, converted to `float32`, and normalized by dividing by `255.0` so all pixel values sit in `[0.0, 1.0]`. Final tensor shape is `(656, 64, 64, 3)`.

## 3. Data Augmentation and Stratified Split

Because 656 images is pretty small for 300 epochs of training, I split the dataset first using an 80/20 stratified split (`random_state=42`) before doing any augmentation, so augmented versions of test images never end up in training.

- Train set: 524 images (`freshapples`: 185 / 35.3%, `freshbanana`: 174 / 33.2%, `freshoranges`: 165 / 31.5%)
- Test set: 132 images (`freshapples`: 47 / 35.6%, `freshbanana`: 44 / 33.3%, `freshoranges`: 41 / 31.1%)

On training batches, I apply random horizontal flips, mild rotation (0.08), slight zoom (0.08), and small contrast changes (0.10). Setting `fill_mode="nearest"` keeps rotated white backgrounds white instead of filling corners with black.

![Data Augmentation Samples](outputs/03_data_augmentation.png)

## 4. Model Architectures

Both models compress a `64 x 64 x 3` image (12,288 values) into a 64-dimensional latent vector (192:1 compression) and reconstruct it back to `64 x 64 x 3`.

### Convolutional Autoencoder (CAE)
- Encoder (652,064 params): four strided `Conv2D` layers (`32 -> 64 -> 128 -> 256`, kernel 3, stride 2, padding `same`) with `BatchNormalization` and `LeakyReLU(0.2)`, downsampling `64 -> 32 -> 16 -> 8 -> 4`, followed by `Flatten` and `Dense(64)`.
- Decoder (984,931 params): `Dense(4 * 4 * 256)` + `BN` + `LeakyReLU(0.2)`, reshaped to `(4, 4, 256)`, then four `Conv2DTranspose` layers (`128 -> 64 -> 32 -> 32`, kernel 4, stride 2, padding `same`) with `BN` and `LeakyReLU(0.2)`, ending with a 3x3 `Conv2D(3, activation="sigmoid")`.
- Total: 1,636,995 parameters.

I went with strided convolutions over `MaxPooling2D` so downsampling is learned and keeps better spatial layout for reconstruction. Using `BatchNormalization` with `LeakyReLU(0.2)` kept loss curves steady over 300 epochs, and using kernel size 4 with stride 2 in `Conv2DTranspose` plus a trailing 3x3 conv helped avoid checkerboard patterns.

### Variational Autoencoder (VAE)
I chose a VAE as the second model because a plain CAE does not constrain its latent space, so random latent points usually decode into junk. By mapping each image to a Gaussian `(z_mean, z_log_var)` and regularizing toward `N(0, I)`, the VAE gives a smooth latent space that can actually sample new fruit images.

- Encoder (1,472,352 params): same 4 conv blocks (`32 -> 64 -> 128 -> 256`), then `Flatten`, `Dense(256)` + `BN` + `LeakyReLU(0.2)`, two linear layers for `z_mean` (64) and `z_log_var` (64), and a custom `Sampling` layer using the reparameterization trick.
- Decoder (984,931 params): exact same decoder setup as the CAE so the comparison stays fair.
- Total: 2,457,283 parameters.

For the loss, I summed squared pixel error across the image and added `beta * KL`, where `beta` warms up linearly from `0.0` to `0.5` over the first 80 epochs. Without that warmup, the KL term tends to squash the latent space too early and the reconstructions turn blurry.

## 5. Training (300 Epochs)

Both models trained for 300 epochs using Adam (`lr=1e-3`, batch size 32) with `ReduceLROnPlateau` cutting the learning rate by half when validation loss stalls.

- CAE took 787.0s (~13.1 min on CPU). Validation MSE dropped from `0.12876` at epoch 1 to `0.00423` at epoch 300 (train MSE `0.00339`).
- VAE took 818.9s (~13.7 min on CPU). Summed reconstruction loss dropped from `910.64` to `63.87`, KL settled around `63.91` without collapsing, and validation pixel MSE ended at `0.00526`.

![CAE Training Loss](outputs/04_cae_training_loss.png)
![VAE Training Loss](outputs/07_vae_training_loss.png)

## 6. Test Set Reconstructions (10 Images)

Here are 10 unseen test images (4 apples, 3 bananas, 3 oranges) compared across both models:

![CAE Reconstructions](outputs/05_cae_reconstructions.png)
![VAE Reconstructions](outputs/08_vae_reconstructions.png)
![Side-by-Side Comparison](outputs/11_comparison_reconstructions.png)

Both models get the fruit type, colors (including red vs green apples), banana curve, leaves, and even the orange slice right. CAE comes out noticeably sharper (usually 0.7 to 1.7 dB higher PSNR per image), while the VAE outputs look a bit softer because of the KL regularization.

## 7. Latent Space Visualization and VAE Sampling

Projecting the 64-D latent vectors of all 656 images with PCA and t-SNE shows a pretty clear difference in how the two models organize the data:

![CAE vs VAE Latent Space](outputs/12_comparison_latent_space.png)

- CAE latent coordinates spread out freely (`std = 6.29`, PCA axes running roughly `-30` to `+35`). VAE `z_mean` stays packed near zero (`std = 0.86`, PCA axes around `-4` to `+4`).
- In the CAE t-SNE plot, `freshapples` breaks into two separate groups because red apples and green apples have totally different colors and the model never sees class labels. In the VAE t-SNE plot, KL regularization pulls the fruit classes into cleaner local clusters, bumping the 2D t-SNE Silhouette score from `0.215` (CAE) up to `0.304` (VAE).
- Sampling random vectors from `N(0, I)` in the VAE decoder produces fruit-like shapes, and interpolating between a green apple and an orange shifts smoothly from green to orange:

![VAE Generation and Interpolation](outputs/10_vae_generation_interpolation.png)

## 8. Model Comparison

| Metric (Test Set, N = 132) | CAE | VAE |
|---|---:|---:|
| Test MSE | **0.00423** | 0.00528 |
| Test MAE | **0.03471** | 0.04007 |
| Test RMSE | **0.06500** | 0.07267 |
| Test PSNR | **24.70 dB** | 23.61 dB |
| Test SSIM | **0.7715** | 0.7461 |
| Per-Class SSIM (Apples / Banana / Oranges) | **0.800 / 0.724 / 0.790** | 0.776 / 0.695 / 0.767 |
| 64D Silhouette / Davies-Bouldin | **0.063 / 3.776** | 0.041 / 4.415 |
| t-SNE 2D Silhouette | 0.215 | **0.304** |
| Latent Std Dev | 6.288 | **0.858** |
| Random Prior Sampling `z ~ N(0, I)` | No | **Yes** |
| Total Parameters | **1,636,995** | 2,457,283 |
| Training Time (300 epochs, CPU) | **787.0 s** | 818.9 s |

![Quantitative Metrics Comparison](outputs/13_comparison_metrics.png)

Overall, the trade-off is what you would expect. The CAE beats the VAE on every reconstruction metric (about 1.1 dB higher PSNR and +0.025 SSIM) since it only has to care about pixel accuracy, so it is the better pick for pure compression or sharp reconstructions. The VAE loses a bit of sharpness, but in return it learns a bounded, continuous latent space with better t-SNE clustering (`0.304` vs `0.215`) and lets you sample or interpolate new fruit images. Across both models, `freshbanana` was the hardest class (`0.724` / `0.695` SSIM) because thin banana stems, bunches, and wide aspect ratios lose more detail at 64x64 than round apples and oranges.
