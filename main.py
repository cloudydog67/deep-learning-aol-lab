"""
COSC6051 Deep Learning Project - Fruit Image Generation with Autoencoders
Compares a custom Convolutional Autoencoder (CAE) and a Variational Autoencoder (VAE)
on the fresh fruit dataset (freshapples, freshbanana, freshoranges).
"""

import argparse
import json
import os
import random
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim_metric
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Dataset location & core hyperparameters
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = 64
LATENT_DIM = 64
BATCH_SIZE = 32
EPOCHS = 300
LEARNING_RATE = 1e-3
KL_WARMUP_EPOCHS = 80
BETA_MAX = 0.5

# Fruit-matched colors for plots
CLASS_COLORS = {
    "freshapples": "#d63031",
    "freshbanana": "#e1b12c",
    "freshoranges": "#e67e22",
}
CLASS_LABELS = {
    "freshapples": "Fresh Apples",
    "freshbanana": "Fresh Banana",
    "freshoranges": "Fresh Oranges",
}


# ---------------------------------------------------------------------------
# 1. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
def run_eda(dataset_path):
    print("\n[1] Exploratory Data Analysis (EDA)")
    classes = sorted(
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    )

    records = []
    for cls in classes:
        cls_dir = os.path.join(dataset_path, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            fpath = os.path.join(cls_dir, fname)
            with Image.open(fpath) as im:
                orig_mode = im.mode
                w, h = im.size
                rgb = np.array(im.convert("RGB"), dtype=np.float32)

            # Brightness & contrast stats
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            mean_bright = float(gray.mean())
            std_contrast = float(gray.std())

            # Quick heuristic to estimate foreground coverage and distinct fruit blobs
            # Most photos have near-white studio backgrounds, though a few have colored backdrops
            border_pixels = np.concatenate([
                rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]
            ], axis=0)
            bg_color = np.median(border_pixels, axis=0)
            dist_from_bg = np.linalg.norm(rgb - bg_color, axis=2)
            fg_mask = dist_from_bg > 30.0
            fg_ratio = float(fg_mask.mean())

            # Downsample mask for fast connected-component count (ignore tiny speckles)
            small_mask = fg_mask[::4, ::4]
            small_mask = ndimage.binary_opening(small_mask, iterations=1)
            labeled, n_raw = ndimage.label(small_mask)
            min_pixels = max(12, int(0.015 * small_mask.size))
            n_objects = sum(
                1 for comp_id in range(1, n_raw + 1)
                if np.sum(labeled == comp_id) >= min_pixels
            )
            n_objects = max(1, min(n_objects, 6))

            records.append({
                "class": cls,
                "path": fpath,
                "mode": orig_mode,
                "width": w,
                "height": h,
                "aspect": w / h,
                "brightness": mean_bright,
                "contrast": std_contrast,
                "fg_ratio": fg_ratio,
                "est_objects": n_objects,
            })

    print(f"Found {len(records)} images across {len(classes)} classes:")
    eda_stats = {}
    for cls in classes:
        sub = [r for r in records if r["class"] == cls]
        ws = [r["width"] for r in sub]
        hs = [r["height"] for r in sub]
        br = [r["brightness"] for r in sub]
        ct = [r["contrast"] for r in sub]
        objs = [r["est_objects"] for r in sub]
        modes = sorted(set(r["mode"] for r in sub))
        multi_pct = 100.0 * sum(1 for o in objs if o > 1) / len(sub)
        eda_stats[cls] = {
            "count": len(sub),
            "modes": modes,
            "width_min_med_max": [int(min(ws)), float(np.median(ws)), int(max(ws))],
            "height_min_med_max": [int(min(hs)), float(np.median(hs)), int(max(hs))],
            "aspect_median": float(np.median([r["aspect"] for r in sub])),
            "brightness_mean_std": [float(np.mean(br)), float(np.std(br))],
            "contrast_mean": float(np.mean(ct)),
            "multi_object_est_pct": float(multi_pct),
        }
        print(
            f"  - {cls:13s}: {len(sub):3d} imgs | modes={modes} | "
            f"W={min(ws)}..{max(ws)} (med {np.median(ws):.0f}), "
            f"H={min(hs)}..{max(hs)} (med {np.median(hs):.0f}) | "
            f"brightness={np.mean(br):.1f}±{np.std(br):.1f} | "
            f"est multi-blob={multi_pct:.1f}%"
        )

    # Plot 1: Sample fruit images (3 classes x 5 random samples)
    rng = random.Random(SEED)
    fig, axes = plt.subplots(len(classes), 5, figsize=(13, 7.5))
    for row_idx, cls in enumerate(classes):
        sub = [r for r in records if r["class"] == cls]
        picks = rng.sample(sub, 5)
        for col_idx, rec in enumerate(picks):
            ax = axes[row_idx, col_idx]
            with Image.open(rec["path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"{rec['width']}x{rec['height']} | br={rec['brightness']:.0f}",
                fontsize=8.5,
            )
            ax.axis("off")
            if col_idx == 0:
                ax.text(
                    -0.12, 0.5, CLASS_LABELS[cls],
                    transform=ax.transAxes, rotation=90,
                    va="center", ha="right", fontsize=10, fontweight="bold",
                    color=CLASS_COLORS[cls],
                )
    fig.suptitle("Sample Fruit Images Across Classes (Original Resolution & Mean Brightness)", fontsize=12.5, y=0.98)
    plt.tight_layout(rect=[0.03, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "01_eda_samples.png"), dpi=140)
    plt.close(fig)

    # Plot 2: Resolution, lighting, class balance, and foreground complexity
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))

    # (a) Class balance
    ax = axes[0, 0]
    counts = [eda_stats[c]["count"] for c in classes]
    bars = ax.bar(
        [CLASS_LABELS[c] for c in classes],
        counts,
        color=[CLASS_COLORS[c] for c in classes],
        edgecolor="#2d3436",
        alpha=0.88,
    )
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / len(records)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 4,
            f"{cnt}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_ylim(0, max(counts) + 45)
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution (Total = 656)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (b) Resolution variation (Width vs Height)
    ax = axes[0, 1]
    for cls in classes:
        sub = [r for r in records if r["class"] == cls]
        ax.scatter(
            [r["width"] for r in sub],
            [r["height"] for r in sub],
            s=22, alpha=0.65, label=CLASS_LABELS[cls], color=CLASS_COLORS[cls],
        )
    max_dim = max(max(r["width"], r["height"]) for r in records)
    ax.plot([100, 550], [100, 550], "k--", alpha=0.4, linewidth=1, label="1:1 square")
    ax.set_xlabel("Original Width (px)")
    ax.set_ylabel("Original Height (px)")
    ax.set_title("Image Resolution & Aspect Ratio Variation")
    ax.legend(fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.35)

    # (c) Lighting / brightness variation
    ax = axes[1, 0]
    for cls in classes:
        vals = [r["brightness"] for r in records if r["class"] == cls]
        ax.hist(
            vals, bins=20, alpha=0.52, label=CLASS_LABELS[cls],
            color=CLASS_COLORS[cls], edgecolor="white",
        )
    ax.set_xlabel("Mean Luminance (0 - 255)")
    ax.set_ylabel("Image Count")
    ax.set_title("Lighting / Brightness Distribution by Class")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (d) Foreground area vs contrast (subject count & background complexity proxy)
    ax = axes[1, 1]
    for cls in classes:
        sub = [r for r in records if r["class"] == cls]
        ax.scatter(
            [r["fg_ratio"] * 100 for r in sub],
            [r["contrast"] for r in sub],
            s=22, alpha=0.65, label=CLASS_LABELS[cls], color=CLASS_COLORS[cls],
        )
    ax.set_xlabel("Estimated Foreground Coverage (%)")
    ax.set_ylabel("Luminance Std Dev (Contrast)")
    ax.set_title("Foreground Coverage vs Contrast (Composition & Subject Spread)")
    ax.legend(fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Exploratory Data Analysis: Dataset Characteristics", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "02_eda_distributions.png"), dpi=140)
    plt.close(fig)

    return classes, eda_stats


# ---------------------------------------------------------------------------
# 2. Load Dataset and Preprocessing
# ---------------------------------------------------------------------------
def load_and_preprocess(dataset_path, classes, img_size=IMG_SIZE):
    print("\n[2] Loading Dataset & Preprocessing")
    print(f"PATH = {dataset_path}")

    images = []
    labels = []

    for label_idx, cls in enumerate(classes):
        cls_dir = os.path.join(dataset_path, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            fpath = os.path.join(cls_dir, fname)
            # Load in RGB mode and resize uniformly
            img = Image.open(fpath).convert("RGB").resize(
                (img_size, img_size), Image.Resampling.BILINEAR
            )
            images.append(np.asarray(img))
            labels.append(label_idx)

    # Convert to float32 and normalize pixels into [0, 1]
    X = np.array(images, dtype=np.float32) / 255.0
    y = np.array(labels, dtype=np.int32)

    print(f"Loaded array shape: {X.shape}, dtype: {X.dtype}")
    print(f"Pixel value range : [{X.min():.4f}, {X.max():.4f}]")
    return X, y


# ---------------------------------------------------------------------------
# 3. Data Augmentation and Stratified Split
# ---------------------------------------------------------------------------
def build_augmenter():
    # fill_mode='nearest' keeps bright white backgrounds clean instead of black corners
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED),
            layers.RandomRotation(0.08, fill_mode="nearest", seed=SEED),
            layers.RandomZoom(0.08, fill_mode="nearest", seed=SEED),
            layers.RandomContrast(0.10, seed=SEED),
        ],
        name="fruit_augmentation",
    )


def split_and_augment(X, y, classes):
    print("\n[3] Stratified Train/Test Split & Data Augmentation")
    # Split BEFORE augmentation so augmented copies of a test fruit never leak into training
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    print(f"Train set: {X_train.shape[0]} images | Test set: {X_test.shape[0]} images")
    for idx, cls in enumerate(classes):
        tr_c = int(np.sum(y_train == idx))
        te_c = int(np.sum(y_test == idx))
        print(
            f"  - {cls:13s}: train={tr_c:3d} ({100*tr_c/len(y_train):4.1f}%) | "
            f"test={te_c:2d} ({100*te_c/len(y_test):4.1f}%)"
        )

    augmenter = build_augmenter()

    # Visualize augmentation samples on one fruit from each class
    fig, axes = plt.subplots(3, 5, figsize=(11.5, 6.8))
    for row_idx, cls in enumerate(classes):
        idx = int(np.where(y_train == row_idx)[0][0])
        sample = X_train[idx]
        axes[row_idx, 0].imshow(sample)
        axes[row_idx, 0].set_title("Original", fontsize=9, fontweight="bold")
        axes[row_idx, 0].axis("off")
        axes[row_idx, 0].text(
            -0.12, 0.5, CLASS_LABELS[cls],
            transform=axes[row_idx, 0].transAxes, rotation=90,
            va="center", ha="right", fontsize=9.5, fontweight="bold",
            color=CLASS_COLORS[cls],
        )
        for col_idx in range(1, 5):
            aug_img = augmenter(tf.expand_dims(sample, 0), training=True)[0].numpy()
            aug_img = np.clip(aug_img, 0.0, 1.0)
            axes[row_idx, col_idx].imshow(aug_img)
            axes[row_idx, col_idx].set_title(f"Augmented #{col_idx}", fontsize=9)
            axes[row_idx, col_idx].axis("off")

    fig.suptitle("Training Data Augmentation Samples (Flip, Rotation, Zoom, Contrast)", fontsize=12.5, y=0.98)
    plt.tight_layout(rect=[0.03, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "03_data_augmentation.png"), dpi=140)
    plt.close(fig)

    return X_train, X_test, y_train, y_test, augmenter


def make_train_dataset(X_train, augmenter, batch_size=BATCH_SIZE, return_pair=True):
    ds = tf.data.Dataset.from_tensor_slices(X_train)
    ds = ds.shuffle(buffer_size=len(X_train), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    def _apply_aug(batch):
        aug = tf.clip_by_value(augmenter(batch, training=True), 0.0, 1.0)
        return (aug, aug) if return_pair else aug

    ds = ds.map(_apply_aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------------------
# 4. First Model: Custom Convolutional Autoencoder (CAE)
# ---------------------------------------------------------------------------
def build_cae(img_size=IMG_SIZE, latent_dim=LATENT_DIM):
    # Encoder: 64 -> 32 -> 16 -> 8 -> 4 -> latent_dim
    enc_in = keras.Input(shape=(img_size, img_size, 3), name="cae_input")
    x = enc_in
    for filters in [32, 64, 128, 256]:
        x = layers.Conv2D(filters, kernel_size=3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, name="latent_vector")(x)
    encoder = keras.Model(enc_in, latent, name="cae_encoder")

    # Decoder: latent_dim -> 4 -> 8 -> 16 -> 32 -> 64
    # kernel_size=4 with stride=2 helps prevent checkerboard artifacts
    dec_in = keras.Input(shape=(latent_dim,), name="cae_latent_input")
    d = layers.Dense(4 * 4 * 256, use_bias=False)(dec_in)
    d = layers.BatchNormalization()(d)
    d = layers.LeakyReLU(0.2)(d)
    d = layers.Reshape((4, 4, 256))(d)

    for filters in [128, 64, 32, 32]:
        d = layers.Conv2DTranspose(filters, kernel_size=4, strides=2, padding="same", use_bias=False)(d)
        d = layers.BatchNormalization()(d)
        d = layers.LeakyReLU(0.2)(d)

    # Final 3x3 conv smooths upsampling edges and maps outputs to [0, 1]
    dec_out = layers.Conv2D(3, kernel_size=3, padding="same", activation="sigmoid", name="cae_output")(d)
    decoder = keras.Model(dec_in, dec_out, name="cae_decoder")

    autoencoder = keras.Model(enc_in, decoder(encoder(enc_in)), name="convolutional_autoencoder")
    return autoencoder, encoder, decoder


# ---------------------------------------------------------------------------
# 8. Second Model: Custom Variational Autoencoder (VAE)
# ---------------------------------------------------------------------------
@keras.utils.register_keras_serializable()
class Sampling(layers.Layer):
    """Reparameterization trick: z = z_mean + exp(0.5 * z_log_var) * eps."""

    def call(self, inputs):
        z_mean, z_log_var = inputs
        eps = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * eps


def build_vae_parts(img_size=IMG_SIZE, latent_dim=LATENT_DIM):
    # Encoder
    enc_in = keras.Input(shape=(img_size, img_size, 3), name="vae_input")
    x = enc_in
    for filters in [32, 64, 128, 256]:
        x = layers.Conv2D(filters, kernel_size=3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z_sampling")([z_mean, z_log_var])
    encoder = keras.Model(enc_in, [z_mean, z_log_var, z], name="vae_encoder")

    # Decoder (matched capacity to CAE so the comparison stays fair)
    dec_in = keras.Input(shape=(latent_dim,), name="vae_latent_input")
    d = layers.Dense(4 * 4 * 256, use_bias=False)(dec_in)
    d = layers.BatchNormalization()(d)
    d = layers.LeakyReLU(0.2)(d)
    d = layers.Reshape((4, 4, 256))(d)

    for filters in [128, 64, 32, 32]:
        d = layers.Conv2DTranspose(filters, kernel_size=4, strides=2, padding="same", use_bias=False)(d)
        d = layers.BatchNormalization()(d)
        d = layers.LeakyReLU(0.2)(d)

    dec_out = layers.Conv2D(3, kernel_size=3, padding="same", activation="sigmoid", name="vae_output")(d)
    decoder = keras.Model(dec_in, dec_out, name="vae_decoder")
    return encoder, decoder


class FruitVAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.kl_weight = tf.Variable(0.0, trainable=False, dtype=tf.float32)

        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
        self.mse_tracker = keras.metrics.Mean(name="mse")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
            self.mse_tracker,
        ]

    def call(self, inputs, training=False):
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        # Use deterministic mean during inference for cleaner reconstruction
        latent = z if training else z_mean
        return self.decoder(latent, training=training)

    def _compute_losses(self, data, training):
        z_mean, z_log_var, z = self.encoder(data, training=training)
        # Clamp log_var slightly for numerical stability over 300 epochs
        z_log_var = tf.clip_by_value(z_log_var, -10.0, 10.0)
        recon = self.decoder(z if training else z_mean, training=training)

        sq_err = tf.square(data - recon)
        recon_loss = tf.reduce_mean(tf.reduce_sum(sq_err, axis=(1, 2, 3)))
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        total_loss = recon_loss + self.kl_weight * kl_loss
        pixel_mse = tf.reduce_mean(sq_err)
        return total_loss, recon_loss, kl_loss, pixel_mse

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            total_loss, recon_loss, kl_loss, pixel_mse = self._compute_losses(data, training=True)
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.mse_tracker.update_state(pixel_mse)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        total_loss, recon_loss, kl_loss, pixel_mse = self._compute_losses(data, training=False)
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.mse_tracker.update_state(pixel_mse)
        return {m.name: m.result() for m in self.metrics}


class KLAnnealingCallback(keras.callbacks.Callback):
    """Linearly warms up KL weight to prevent early posterior collapse."""

    def __init__(self, warmup_epochs=KL_WARMUP_EPOCHS, beta_max=BETA_MAX):
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.beta_max = beta_max
        self.kl_weights = []

    def on_epoch_begin(self, epoch, logs=None):
        w = self.beta_max * min(1.0, (epoch + 1) / self.warmup_epochs)
        self.model.kl_weight.assign(w)
        self.kl_weights.append(float(w))

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 20 == 0 or epoch == 0:
            w = float(self.model.kl_weight.numpy())
            print(
                f"  Epoch [{epoch + 1:3d}/{EPOCHS}] KL_w: {w:.2f} | "
                f"Recon: {logs['recon_loss']:6.2f} | KL: {logs['kl_loss']:5.2f} | "
                f"Val MSE: {logs['val_mse']:.5f}",
                flush=True,
            )


class CleanLogCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 20 == 0 or epoch == 0:
            lr = float(self.model.optimizer.learning_rate.numpy())
            print(
                f"  Epoch [{epoch + 1:3d}/{EPOCHS}] "
                f"Train MSE: {logs['loss']:.5f} | Val MSE: {logs['val_loss']:.5f} | "
                f"Val MAE: {logs['val_mae']:.5f} | LR: {lr:.1e}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Evaluation & Visualization Helpers
# ---------------------------------------------------------------------------
def compute_metrics(originals, reconstructions, labels, classes):
    diff = originals - reconstructions
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(mse))

    psnrs = []
    ssims = []
    for orig, rec in zip(originals, reconstructions):
        img_mse = float(np.mean((orig - rec) ** 2))
        psnr = 20.0 * np.log10(1.0 / np.sqrt(max(img_mse, 1e-10)))
        ssim = float(ssim_metric(orig, rec, data_range=1.0, channel_axis=-1))
        psnrs.append(psnr)
        ssims.append(ssim)

    per_class = {}
    for idx, cls in enumerate(classes):
        mask = labels == idx
        c_diff = originals[mask] - reconstructions[mask]
        c_mse = float(np.mean(c_diff ** 2))
        c_psnr = float(np.mean(np.array(psnrs)[mask]))
        c_ssim = float(np.mean(np.array(ssims)[mask]))
        per_class[cls] = {"mse": c_mse, "psnr": c_psnr, "ssim": c_ssim}

    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "per_image_psnr": psnrs,
        "per_image_ssim": ssims,
        "per_class": per_class,
    }


def pick_balanced_test_indices(y_test, n_total=10):
    # Pick 4 apples, 3 bananas, 3 oranges = 10 test images covering all classes
    quotas = [4, 3, 3]
    selected = []
    for cls_idx, q in enumerate(quotas):
        cls_indices = np.where(y_test == cls_idx)[0]
        # Spread evenly through the sorted test subset for visual variety
        step_positions = np.linspace(0, len(cls_indices) - 1, q, dtype=int)
        selected.extend(cls_indices[step_positions].tolist())
    return selected[:n_total]


def plot_reconstructions(originals, recons, y_test, classes, indices, title, save_name):
    n = len(indices)
    fig, axes = plt.subplots(2, n, figsize=(15.5, 3.8))
    for col, idx in enumerate(indices):
        cls = classes[y_test[idx]]
        orig = originals[idx]
        rec = np.clip(recons[idx], 0.0, 1.0)
        img_mse = float(np.mean((orig - rec) ** 2))
        psnr = 20.0 * np.log10(1.0 / np.sqrt(max(img_mse, 1e-10)))

        axes[0, col].imshow(orig)
        axes[0, col].set_title(cls.replace("fresh", ""), fontsize=8.5, color=CLASS_COLORS[cls], fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(rec)
        axes[1, col].set_title(f"{psnr:.1f} dB", fontsize=8, color="#2d3436")
        axes[1, col].axis("off")

    axes[0, 0].text(-0.18, 0.5, "Original", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10, fontweight="bold")
    axes[1, 0].text(-0.18, 0.5, "Reconstructed", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10, fontweight="bold")

    fig.suptitle(title, fontsize=12.5, y=0.99)
    plt.tight_layout(rect=[0.025, 0, 1, 0.94], h_pad=0.9)
    plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=150)
    plt.close(fig)


def analyze_and_plot_latent(latents, y, classes, title, save_name):
    # Dimensionality reduction with both PCA and t-SNE
    pca = PCA(n_components=2, random_state=SEED)
    z_pca = pca.fit_transform(latents)
    var_ratio = pca.explained_variance_ratio_

    perplexity = min(30, max(5, len(latents) // 5))
    tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=SEED)
    z_tsne = tsne.fit_transform(latents)

    sil_raw = float(silhouette_score(latents, y))
    db_raw = float(davies_bouldin_score(latents, y))
    sil_tsne = float(silhouette_score(z_tsne, y))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for cls_idx, cls in enumerate(classes):
        mask = y == cls_idx
        axes[0].scatter(
            z_pca[mask, 0], z_pca[mask, 1],
            s=36, alpha=0.8, label=CLASS_LABELS[cls],
            color=CLASS_COLORS[cls], edgecolors="white", linewidths=0.4,
        )
        axes[1].scatter(
            z_tsne[mask, 0], z_tsne[mask, 1],
            s=36, alpha=0.8, label=CLASS_LABELS[cls],
            color=CLASS_COLORS[cls], edgecolors="white", linewidths=0.4,
        )

    axes[0].set_title(f"PCA 2D (PC1: {var_ratio[0]*100:.1f}%, PC2: {var_ratio[1]*100:.1f}%)")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].set_title(f"t-SNE 2D (Perplexity={perplexity}, t-SNE Sil={sil_tsne:.3f})")
    axes[1].set_xlabel("t-SNE Dim 1")
    axes[1].set_ylabel("t-SNE Dim 2")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(f"{title} | 64D Silhouette={sil_raw:.3f}, Davies-Bouldin={db_raw:.3f}", fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=140)
    plt.close(fig)

    return {
        "pca_coords": z_pca,
        "tsne_coords": z_tsne,
        "pca_explained_var": [float(var_ratio[0]), float(var_ratio[1])],
        "silhouette_64d": sil_raw,
        "davies_bouldin_64d": db_raw,
        "silhouette_tsne_2d": sil_tsne,
        "latent_mean_abs": float(np.mean(np.abs(latents))),
        "latent_std": float(np.std(latents)),
    }


def plot_vae_generation_and_interpolation(vae_decoder, z_test, y_test, classes):
    fig, axes = plt.subplots(2, 8, figsize=(14, 4.5))

    # Top row: 8 brand-new samples drawn from standard Gaussian prior N(0, I)
    rng = np.random.default_rng(SEED + 7)
    z_rand = rng.normal(0.0, 1.0, size=(8, LATENT_DIM)).astype(np.float32)
    gen_imgs = np.clip(vae_decoder.predict(z_rand, verbose=0), 0.0, 1.0)
    for col in range(8):
        axes[0, col].imshow(gen_imgs[col])
        axes[0, col].set_title(f"z ~ N(0,I) #{col+1}", fontsize=8, pad=4)
        axes[0, col].axis("off")

    # Bottom row: linear interpolation from an apple to an orange in latent space
    apple_idx = int(np.where(y_test == 0)[0][1])
    orange_idx = int(np.where(y_test == 2)[0][1])
    z_start = z_test[apple_idx]
    z_end = z_test[orange_idx]
    alphas = np.linspace(0.0, 1.0, 8)
    z_interp = np.stack([(1.0 - a) * z_start + a * z_end for a in alphas]).astype(np.float32)
    interp_imgs = np.clip(vae_decoder.predict(z_interp, verbose=0), 0.0, 1.0)
    for col, a in enumerate(alphas):
        axes[1, col].imshow(interp_imgs[col])
        axes[1, col].set_title(f"alpha={a:.2f}", fontsize=8, pad=4)
        axes[1, col].axis("off")

    axes[0, 0].text(-0.18, 0.5, "Random Prior", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9.5, fontweight="bold")
    axes[1, 0].text(-0.18, 0.5, "Apple -> Orange", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9.5, fontweight="bold")

    fig.suptitle("VAE Generative Capability: Prior Sampling & Latent Space Interpolation", fontsize=12, y=0.98)
    plt.tight_layout(rect=[0.03, 0, 1, 0.92], h_pad=1.2)
    plt.savefig(os.path.join(OUTPUT_DIR, "10_vae_generation_interpolation.png"), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Fruit Autoencoder (CAE vs VAE) pipeline")
    parser.add_argument("--skip-cae", action="store_true", help="Reload saved CAE weights instead of retraining")
    args = parser.parse_args()

    classes, eda_stats = run_eda(PATH)
    X, y = load_and_preprocess(PATH, classes, IMG_SIZE)
    X_train, X_test, y_train, y_test, augmenter = split_and_augment(X, y, classes)

    # -----------------------------------------------------------------------
    # 4 & 5. Build and Train Convolutional Autoencoder (CAE)
    # -----------------------------------------------------------------------
    print("\n[4 & 5] Building & Training Convolutional Autoencoder (CAE)")
    ep = range(1, EPOCHS + 1)
    cae_meta_path = os.path.join(MODEL_DIR, "cae_meta.json")
    cae_enc_path = os.path.join(MODEL_DIR, "cae_encoder.keras")
    cae_dec_path = os.path.join(MODEL_DIR, "cae_decoder.keras")

    if args.skip_cae and os.path.exists(cae_enc_path) and os.path.exists(cae_dec_path):
        print("Loading previously trained CAE weights from models/...")
        cae_encoder = keras.models.load_model(cae_enc_path)
        cae_decoder = keras.models.load_model(cae_dec_path)
        enc_in = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="cae_input")
        cae = keras.Model(enc_in, cae_decoder(cae_encoder(enc_in)), name="convolutional_autoencoder")
        with open(cae_meta_path, "r", encoding="utf-8") as f:
            cae_meta = json.load(f)
        cae_train_sec = cae_meta["train_time_sec"]
        cae_final_train_mse = cae_meta["final_train_mse"]
        cae_final_val_mse = cae_meta["final_val_mse"]
    else:
        cae, cae_encoder, cae_decoder = build_cae(IMG_SIZE, LATENT_DIM)
        print(f"CAE Encoder params: {cae_encoder.count_params():,}")
        print(f"CAE Decoder params: {cae_decoder.count_params():,}")
        print(f"CAE Total params  : {cae.count_params():,}")

        cae.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="mse",
            metrics=["mae"],
        )

        train_ds_cae = make_train_dataset(X_train, augmenter, BATCH_SIZE, return_pair=True)
        cae_callbacks = [
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", mode="min", factor=0.5, patience=30, min_lr=1e-5, verbose=0
            ),
            CleanLogCallback(),
        ]

        t0 = time.time()
        cae_hist = cae.fit(
            train_ds_cae,
            epochs=EPOCHS,
            validation_data=(X_test, X_test),
            callbacks=cae_callbacks,
            verbose=0,
        )
        cae_train_sec = time.time() - t0
        cae_final_train_mse = float(cae_hist.history["loss"][-1])
        cae_final_val_mse = float(cae_hist.history["val_loss"][-1])
        print(f"CAE training finished in {cae_train_sec:.1f}s ({cae_train_sec/60:.2f} min)")

        # Plot CAE training curve
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        axes[0].plot(ep, cae_hist.history["loss"], label="Train MSE", color="#2980b9", linewidth=1.6)
        axes[0].plot(ep, cae_hist.history["val_loss"], label="Validation MSE", color="#e74c3c", linewidth=1.6)
        axes[0].set_title("CAE Reconstruction Loss (MSE) over 300 Epochs")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("MSE Loss")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.35)

        axes[1].plot(ep, cae_hist.history["mae"], label="Train MAE", color="#2980b9", linewidth=1.6)
        axes[1].plot(ep, cae_hist.history["val_mae"], label="Validation MAE", color="#e74c3c", linewidth=1.6)
        axes[1].set_title("CAE Reconstruction MAE over 300 Epochs")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MAE")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.35)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "04_cae_training_loss.png"), dpi=140)
        plt.close(fig)

        # Save CAE weights & training metadata
        cae_encoder.save(cae_enc_path)
        cae_decoder.save(cae_dec_path)
        with open(cae_meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "train_time_sec": round(cae_train_sec, 1),
                "final_train_mse": cae_final_train_mse,
                "final_val_mse": cae_final_val_mse,
            }, f, indent=2)

    # -----------------------------------------------------------------------
    # 6 & 7. CAE Evaluation & Latent Representation
    # -----------------------------------------------------------------------
    print("\n[6 & 7] Evaluating CAE & Extracting Latent Space")
    cae_recons = np.clip(cae.predict(X_test, batch_size=BATCH_SIZE, verbose=0), 0.0, 1.0)
    cae_metrics = compute_metrics(X_test, cae_recons, y_test, classes)
    print(
        f"CAE Test Metrics -> MSE: {cae_metrics['mse']:.5f} | MAE: {cae_metrics['mae']:.5f} | "
        f"PSNR: {cae_metrics['psnr']:.2f} dB | SSIM: {cae_metrics['ssim']:.4f}"
    )

    sample_indices = pick_balanced_test_indices(y_test, n_total=10)
    plot_reconstructions(
        X_test, cae_recons, y_test, classes, sample_indices,
        "CAE: 10 Original Test Fruit Images (Top) vs Reconstructed (Bottom)",
        "05_cae_reconstructions.png",
    )

    cae_z_test = cae_encoder.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    cae_z_all = cae_encoder.predict(X, batch_size=BATCH_SIZE, verbose=0)
    cae_latent_stats = analyze_and_plot_latent(
        cae_z_all, y, classes,
        "CAE Latent Space (All 656 Fruit Images)",
        "06_cae_latent_space.png",
    )
    print(
        f"CAE Latent (All) -> 64D Silhouette: {cae_latent_stats['silhouette_64d']:.3f} | "
        f"Davies-Bouldin: {cae_latent_stats['davies_bouldin_64d']:.3f} | "
        f"t-SNE 2D Sil: {cae_latent_stats['silhouette_tsne_2d']:.3f}"
    )

    # -----------------------------------------------------------------------
    # 8. Build, Train & Evaluate Variational Autoencoder (VAE)
    # -----------------------------------------------------------------------
    print("\n[8] Building & Training Variational Autoencoder (VAE)")
    vae_encoder, vae_decoder = build_vae_parts(IMG_SIZE, LATENT_DIM)
    vae = FruitVAE(vae_encoder, vae_decoder, name="fruit_vae")
    # Build once so parameter count is initialized
    _ = vae(tf.zeros((1, IMG_SIZE, IMG_SIZE, 3)), training=False)
    print(f"VAE Encoder params: {vae_encoder.count_params():,}")
    print(f"VAE Decoder params: {vae_decoder.count_params():,}")
    print(f"VAE Total params  : {vae.count_params():,}")

    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE))

    train_ds_vae = make_train_dataset(X_train, augmenter, BATCH_SIZE, return_pair=False)
    kl_cb = KLAnnealingCallback(warmup_epochs=KL_WARMUP_EPOCHS, beta_max=BETA_MAX)
    vae_lr_cb = keras.callbacks.ReduceLROnPlateau(
        monitor="val_mse", mode="min", factor=0.5, patience=35, min_lr=1e-5, verbose=0
    )

    t0 = time.time()
    vae_hist = vae.fit(
        train_ds_vae,
        epochs=EPOCHS,
        validation_data=(X_test, X_test),
        callbacks=[kl_cb, vae_lr_cb],
        verbose=0,
    )
    vae_train_sec = time.time() - t0
    print(f"VAE training finished in {vae_train_sec:.1f}s ({vae_train_sec/60:.2f} min)")

    # Plot VAE training curves (Recon, KL, Val MSE, and KL warmup schedule)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(ep, vae_hist.history["recon_loss"], label="Train Recon (Sum SE)", color="#2980b9")
    axes[0].plot(ep, vae_hist.history["val_recon_loss"], label="Val Recon (Sum SE)", color="#e74c3c")
    axes[0].set_title("VAE Reconstruction Loss (Summed SE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Summed Squared Error")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(ep, vae_hist.history["kl_loss"], label="Train KL Divergence", color="#8e44ad")
    axes[1].plot(ep, vae_hist.history["val_kl_loss"], label="Val KL Divergence", color="#16a085")
    axes[1].set_title("VAE KL Divergence over 300 Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("KL Divergence")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.35)

    axes[2].plot(ep, vae_hist.history["mse"], label="Train Pixel MSE", color="#2980b9")
    axes[2].plot(ep, vae_hist.history["val_mse"], label="Val Pixel MSE", color="#e74c3c")
    ax2_twin = axes[2].twinx()
    ax2_twin.plot(ep, kl_cb.kl_weights, "--", color="#7f8c8d", alpha=0.75, label="KL Weight (beta)")
    ax2_twin.set_ylabel("KL Weight (beta)", color="#7f8c8d")
    axes[2].set_title("VAE Pixel MSE & KL Annealing Schedule")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Pixel MSE")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_vae_training_loss.png"), dpi=140)
    plt.close(fig)

    vae_encoder.save(os.path.join(MODEL_DIR, "vae_encoder.keras"))
    vae_decoder.save(os.path.join(MODEL_DIR, "vae_decoder.keras"))

    # Evaluate VAE on test set (using z_mean for deterministic evaluation)
    vae_z_mean_test, vae_z_logvar_test, _ = vae_encoder.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    vae_recons = np.clip(vae_decoder.predict(vae_z_mean_test, batch_size=BATCH_SIZE, verbose=0), 0.0, 1.0)
    vae_metrics = compute_metrics(X_test, vae_recons, y_test, classes)
    print(
        f"VAE Test Metrics -> MSE: {vae_metrics['mse']:.5f} | MAE: {vae_metrics['mae']:.5f} | "
        f"PSNR: {vae_metrics['psnr']:.2f} dB | SSIM: {vae_metrics['ssim']:.4f}"
    )

    plot_reconstructions(
        X_test, vae_recons, y_test, classes, sample_indices,
        "VAE: 10 Original Test Fruit Images (Top) vs Reconstructed (Bottom)",
        "08_vae_reconstructions.png",
    )

    vae_z_all, _, _ = vae_encoder.predict(X, batch_size=BATCH_SIZE, verbose=0)
    vae_latent_stats = analyze_and_plot_latent(
        vae_z_all, y, classes,
        "VAE Latent Space z_mean (All 656 Fruit Images)",
        "09_vae_latent_space.png",
    )
    print(
        f"VAE Latent (All) -> 64D Silhouette: {vae_latent_stats['silhouette_64d']:.3f} | "
        f"Davies-Bouldin: {vae_latent_stats['davies_bouldin_64d']:.3f} | "
        f"t-SNE 2D Sil: {vae_latent_stats['silhouette_tsne_2d']:.3f}"
    )

    plot_vae_generation_and_interpolation(vae_decoder, vae_z_mean_test, y_test, classes)

    # -----------------------------------------------------------------------
    # 9. Model Comparison (CAE vs VAE)
    # -----------------------------------------------------------------------
    print("\n[9] Generating Side-by-Side Comparison (CAE vs VAE)")

    # Plot 11: 3-row Original vs CAE vs VAE on the exact same 10 test images
    n = len(sample_indices)
    fig, axes = plt.subplots(3, n, figsize=(15.5, 5.4))
    for col, idx in enumerate(sample_indices):
        cls = classes[y_test[idx]]
        orig = X_test[idx]
        c_rec = cae_recons[idx]
        v_rec = vae_recons[idx]

        axes[0, col].imshow(orig)
        axes[0, col].set_title(cls.replace("fresh", ""), fontsize=8.5, color=CLASS_COLORS[cls], fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(c_rec)
        axes[1, col].set_title(f"{cae_metrics['per_image_psnr'][idx]:.1f} dB", fontsize=8)
        axes[1, col].axis("off")

        axes[2, col].imshow(v_rec)
        axes[2, col].set_title(f"{vae_metrics['per_image_psnr'][idx]:.1f} dB", fontsize=8)
        axes[2, col].axis("off")

    for r_i, lbl in enumerate(["Original", "CAE", "VAE"]):
        axes[r_i, 0].text(
            -0.18, 0.5, lbl, transform=axes[r_i, 0].transAxes,
            rotation=90, va="center", ha="right", fontsize=10, fontweight="bold",
        )

    fig.suptitle("Qualitative Reconstruction Comparison on 10 Unseen Test Images (Original vs CAE vs VAE)", fontsize=12.5, y=0.99)
    plt.tight_layout(rect=[0.025, 0, 1, 0.95], h_pad=0.9)
    plt.savefig(os.path.join(OUTPUT_DIR, "11_comparison_reconstructions.png"), dpi=150)
    plt.close(fig)

    # Plot 12: Side-by-side latent space comparison (PCA & t-SNE)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))
    panels = [
        (0, 0, cae_latent_stats["pca_coords"], f"CAE - PCA 2D ({sum(cae_latent_stats['pca_explained_var'])*100:.1f}% var)"),
        (0, 1, vae_latent_stats["pca_coords"], f"VAE - PCA 2D ({sum(vae_latent_stats['pca_explained_var'])*100:.1f}% var)"),
        (1, 0, cae_latent_stats["tsne_coords"], f"CAE - t-SNE 2D (Sil={cae_latent_stats['silhouette_tsne_2d']:.3f})"),
        (1, 1, vae_latent_stats["tsne_coords"], f"VAE - t-SNE 2D (Sil={vae_latent_stats['silhouette_tsne_2d']:.3f})"),
    ]
    for r, c, coords, title in panels:
        ax = axes[r, c]
        for cls_idx, cls in enumerate(classes):
            mask = y == cls_idx
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                s=30, alpha=0.78, label=CLASS_LABELS[cls],
                color=CLASS_COLORS[cls], edgecolors="white", linewidths=0.3,
            )
        ax.set_title(title, fontsize=10.5)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Latent Space Comparison: CAE vs VAE (All 656 Fruit Images)", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "12_comparison_latent_space.png"), dpi=140)
    plt.close(fig)

    # Plot 13: Quantitative metric comparison bar charts
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))

    # Overall error metrics (lower is better)
    err_names = ["MSE", "MAE", "RMSE"]
    cae_errs = [cae_metrics["mse"], cae_metrics["mae"], cae_metrics["rmse"]]
    vae_errs = [vae_metrics["mse"], vae_metrics["mae"], vae_metrics["rmse"]]
    x_pos = np.arange(len(err_names))
    w = 0.35
    axes[0].bar(x_pos - w/2, cae_errs, w, label="CAE", color="#2980b9")
    axes[0].bar(x_pos + w/2, vae_errs, w, label="VAE", color="#8e44ad")
    for i, (cv, vv) in enumerate(zip(cae_errs, vae_errs)):
        axes[0].text(i - w/2, cv + 0.002, f"{cv:.4f}", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(i + w/2, vv + 0.002, f"{vv:.4f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(err_names)
    axes[0].set_ylim(0, max(max(cae_errs), max(vae_errs)) * 1.18)
    axes[0].set_title("Reconstruction Error (Lower is Better)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Per-class PSNR (higher is better)
    x_cls = np.arange(len(classes))
    cae_psnr_cls = [cae_metrics["per_class"][c]["psnr"] for c in classes]
    vae_psnr_cls = [vae_metrics["per_class"][c]["psnr"] for c in classes]
    axes[1].bar(x_cls - w/2, cae_psnr_cls, w, label="CAE", color="#2980b9")
    axes[1].bar(x_cls + w/2, vae_psnr_cls, w, label="VAE", color="#8e44ad")
    for i, (cv, vv) in enumerate(zip(cae_psnr_cls, vae_psnr_cls)):
        axes[1].text(i - w/2, cv + 0.35, f"{cv:.1f}", ha="center", va="bottom", fontsize=8)
        axes[1].text(i + w/2, vv + 0.35, f"{vv:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x_cls)
    axes[1].set_xticklabels([c.replace("fresh", "").title() for c in classes])
    axes[1].set_ylim(0, max(max(cae_psnr_cls), max(vae_psnr_cls)) + 4.0)
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("Per-Class PSNR (Higher is Better)")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Per-class SSIM (higher is better)
    cae_ssim_cls = [cae_metrics["per_class"][c]["ssim"] for c in classes]
    vae_ssim_cls = [vae_metrics["per_class"][c]["ssim"] for c in classes]
    axes[2].bar(x_cls - w/2, cae_ssim_cls, w, label="CAE", color="#2980b9")
    axes[2].bar(x_cls + w/2, vae_ssim_cls, w, label="VAE", color="#8e44ad")
    for i, (cv, vv) in enumerate(zip(cae_ssim_cls, vae_ssim_cls)):
        axes[2].text(i - w/2, cv + 0.01, f"{cv:.3f}", ha="center", va="bottom", fontsize=8)
        axes[2].text(i + w/2, vv + 0.01, f"{vv:.3f}", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(x_cls)
    axes[2].set_xticklabels([c.replace("fresh", "").title() for c in classes])
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("SSIM")
    axes[2].set_title("Per-Class SSIM (Higher is Better)")
    axes[2].legend()
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Quantitative Model Comparison: CAE vs VAE on Unseen Test Set", fontsize=12.5, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUTPUT_DIR, "13_comparison_metrics.png"), dpi=140)
    plt.close(fig)

    # Save structured summary JSON so the notebook & README cite exact measured values
    summary = {
        "config": {
            "img_size": IMG_SIZE,
            "latent_dim": LATENT_DIM,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "kl_warmup_epochs": KL_WARMUP_EPOCHS,
            "beta_max": BETA_MAX,
            "train_count": int(len(X_train)),
            "test_count": int(len(X_test)),
        },
        "eda": eda_stats,
        "cae": {
            "encoder_params": int(cae_encoder.count_params()),
            "decoder_params": int(cae_decoder.count_params()),
            "total_params": int(cae.count_params()),
            "train_time_sec": round(cae_train_sec, 1),
            "final_train_mse": cae_final_train_mse,
            "final_val_mse": cae_final_val_mse,
            "test_mse": cae_metrics["mse"],
            "test_mae": cae_metrics["mae"],
            "test_rmse": cae_metrics["rmse"],
            "test_psnr": cae_metrics["psnr"],
            "test_ssim": cae_metrics["ssim"],
            "per_class": cae_metrics["per_class"],
            "latent": {
                k: v for k, v in cae_latent_stats.items()
                if k not in ("pca_coords", "tsne_coords")
            },
        },
        "vae": {
            "encoder_params": int(vae_encoder.count_params()),
            "decoder_params": int(vae_decoder.count_params()),
            "total_params": int(vae.count_params()),
            "train_time_sec": round(vae_train_sec, 1),
            "final_train_recon": float(vae_hist.history["recon_loss"][-1]),
            "final_train_kl": float(vae_hist.history["kl_loss"][-1]),
            "final_train_mse": float(vae_hist.history["mse"][-1]),
            "final_val_mse": float(vae_hist.history["val_mse"][-1]),
            "test_mse": vae_metrics["mse"],
            "test_mae": vae_metrics["mae"],
            "test_rmse": vae_metrics["rmse"],
            "test_psnr": vae_metrics["psnr"],
            "test_ssim": vae_metrics["ssim"],
            "per_class": vae_metrics["per_class"],
            "latent": {
                k: v for k, v in vae_latent_stats.items()
                if k not in ("pca_coords", "tsne_coords")
            },
        },
    }

    with open(os.path.join(OUTPUT_DIR, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Final Comparison Summary ===")
    print(f"{'Metric':<22} | {'CAE':>12} | {'VAE':>12}")
    print("-" * 52)
    print(f"{'Test MSE':<22} | {summary['cae']['test_mse']:12.5f} | {summary['vae']['test_mse']:12.5f}")
    print(f"{'Test MAE':<22} | {summary['cae']['test_mae']:12.5f} | {summary['vae']['test_mae']:12.5f}")
    print(f"{'Test PSNR (dB)':<22} | {summary['cae']['test_psnr']:12.2f} | {summary['vae']['test_psnr']:12.2f}")
    print(f"{'Test SSIM':<22} | {summary['cae']['test_ssim']:12.4f} | {summary['vae']['test_ssim']:12.4f}")
    print(f"{'64D Silhouette':<22} | {summary['cae']['latent']['silhouette_64d']:12.3f} | {summary['vae']['latent']['silhouette_64d']:12.3f}")
    print(f"{'t-SNE 2D Silhouette':<22} | {summary['cae']['latent']['silhouette_tsne_2d']:12.3f} | {summary['vae']['latent']['silhouette_tsne_2d']:12.3f}")
    print(f"{'Total Params':<22} | {summary['cae']['total_params']:12,d} | {summary['vae']['total_params']:12,d}")
    print(f"{'Train Time (s)':<22} | {summary['cae']['train_time_sec']:12.1f} | {summary['vae']['train_time_sec']:12.1f}")
    print(f"\nAll figures and summary saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
