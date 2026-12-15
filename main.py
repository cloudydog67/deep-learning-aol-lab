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
from skimage.metrics import structural_similarity as ssim
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

PATH = "dataset"
OUT_DIR = "outputs"
MODEL_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = 64
LATENT_DIM = 64
BATCH_SIZE = 32
EPOCHS = 300
LR = 1e-3
KL_WARMUP = 80
BETA_MAX = 0.5

COLORS = {
    "freshapples": "tab:red",
    "freshbanana": "goldenrod",
    "freshoranges": "tab:orange",
}
NAMES = {
    "freshapples": "Fresh Apples",
    "freshbanana": "Fresh Banana",
    "freshoranges": "Fresh Oranges",
}


def explore_dataset(data_path):
    print("\n1. Exploratory Data Analysis")
    classes = sorted(d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d)))

    info = []
    for cls in classes:
        folder = os.path.join(data_path, cls)
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            fpath = os.path.join(folder, fname)
            with Image.open(fpath) as im:
                mode = im.mode
                w, h = im.size
                rgb = np.array(im.convert("RGB"), dtype=np.float32)

            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            edges = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
            bg = np.median(edges, axis=0)
            fg = np.linalg.norm(rgb - bg, axis=2) > 30.0

            small = ndimage.binary_opening(fg[::4, ::4], iterations=1)
            labeled, n_raw = ndimage.label(small)
            min_area = max(12, int(0.015 * small.size))
            n_obj = sum(1 for k in range(1, n_raw + 1) if np.sum(labeled == k) >= min_area)

            info.append({
                "class": cls,
                "path": fpath,
                "mode": mode,
                "w": w,
                "h": h,
                "brightness": float(gray.mean()),
                "contrast": float(gray.std()),
                "fg_ratio": float(fg.mean()),
                "n_obj": max(1, min(n_obj, 6)),
            })

    print(f"Total images: {len(info)} ({len(classes)} classes)")
    for cls in classes:
        sub = [x for x in info if x["class"] == cls]
        ws = [x["w"] for x in sub]
        hs = [x["h"] for x in sub]
        br = [x["brightness"] for x in sub]
        multi = 100.0 * sum(1 for x in sub if x["n_obj"] > 1) / len(sub)
        print(
            f"  {cls:13s}: {len(sub)} imgs | mode={set(x['mode'] for x in sub)} | "
            f"W={min(ws)}-{max(ws)} (med {np.median(ws):.0f}), "
            f"H={min(hs)}-{max(hs)} (med {np.median(hs):.0f}) | "
            f"brightness={np.mean(br):.1f} +/- {np.std(br):.1f} | multi-obj~{multi:.1f}%"
        )

    rng = random.Random(SEED)
    fig, axes = plt.subplots(len(classes), 5, figsize=(13, 7.5))
    for r, cls in enumerate(classes):
        picks = rng.sample([x for x in info if x["class"] == cls], 5)
        for c, item in enumerate(picks):
            with Image.open(item["path"]) as im:
                axes[r, c].imshow(im.convert("RGB"))
            axes[r, c].set_title(f"{item['w']}x{item['h']} (br {item['brightness']:.0f})", fontsize=8)
            axes[r, c].axis("off")
            if c == 0:
                axes[r, c].text(-0.12, 0.5, NAMES[cls], transform=axes[r, c].transAxes,
                                rotation=90, va="center", ha="right", fontsize=10,
                                fontweight="bold", color=COLORS[cls])
    fig.suptitle("Sample Fruit Images", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_eda_samples.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    counts = [sum(1 for x in info if x["class"] == c) for c in classes]
    bars = axes[0, 0].bar([NAMES[c] for c in classes], counts, color=[COLORS[c] for c in classes], alpha=0.85)
    for b, cnt in zip(bars, counts):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, cnt + 4, f"{cnt} ({100*cnt/len(info):.1f}%)",
                        ha="center", va="bottom", fontsize=9)
    axes[0, 0].set_ylim(0, max(counts) + 40)
    axes[0, 0].set_ylabel("Images")
    axes[0, 0].set_title("Class Distribution")

    for cls in classes:
        sub = [x for x in info if x["class"] == cls]
        axes[0, 1].scatter([x["w"] for x in sub], [x["h"] for x in sub],
                           s=20, alpha=0.65, label=NAMES[cls], color=COLORS[cls])
    axes[0, 1].plot([100, 550], [100, 550], "k--", alpha=0.4)
    axes[0, 1].set_xlabel("Width (px)")
    axes[0, 1].set_ylabel("Height (px)")
    axes[0, 1].set_title("Image Resolution")
    axes[0, 1].legend(fontsize=8)

    for cls in classes:
        vals = [x["brightness"] for x in info if x["class"] == cls]
        axes[1, 0].hist(vals, bins=20, alpha=0.5, label=NAMES[cls], color=COLORS[cls])
    axes[1, 0].set_xlabel("Mean Brightness")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].set_title("Brightness Distribution")
    axes[1, 0].legend(fontsize=8)

    for cls in classes:
        sub = [x for x in info if x["class"] == cls]
        axes[1, 1].scatter([x["fg_ratio"] * 100 for x in sub], [x["contrast"] for x in sub],
                           s=20, alpha=0.65, label=NAMES[cls], color=COLORS[cls])
    axes[1, 1].set_xlabel("Foreground Area (%)")
    axes[1, 1].set_ylabel("Contrast (Std Dev)")
    axes[1, 1].set_title("Foreground Coverage vs Contrast")
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_eda_distributions.png"), dpi=120)
    plt.close(fig)

    return classes


def load_dataset(data_path, classes):
    print("\n2. Load Dataset & Preprocessing")
    print("PATH =", os.path.abspath(data_path))

    imgs = []
    labels = []
    for idx, cls in enumerate(classes):
        folder = os.path.join(data_path, cls)
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            im = Image.open(os.path.join(folder, fname)).convert("RGB")
            im = im.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
            imgs.append(np.asarray(im))
            labels.append(idx)

    X = np.array(imgs, dtype=np.float32) / 255.0
    y = np.array(labels, dtype=np.int32)
    print(f"X shape: {X.shape}, dtype: {X.dtype}, range: [{X.min():.2f}, {X.max():.2f}]")
    return X, y


def get_augmenter():
    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.08, fill_mode="nearest", seed=SEED),
        layers.RandomZoom(0.08, fill_mode="nearest", seed=SEED),
        layers.RandomContrast(0.10, seed=SEED),
    ])


def prepare_splits(X, y, classes):
    print("\n3. Split Data & Augmentation")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    for idx, cls in enumerate(classes):
        tr = int(np.sum(y_train == idx))
        te = int(np.sum(y_test == idx))
        print(f"  {cls:13s}: train={tr} ({100*tr/len(y_train):.1f}%) | test={te} ({100*te/len(y_test):.1f}%)")

    aug = get_augmenter()
    fig, axes = plt.subplots(3, 5, figsize=(11, 6.5))
    for r, cls in enumerate(classes):
        sample = X_train[int(np.where(y_train == r)[0][0])]
        axes[r, 0].imshow(sample)
        axes[r, 0].set_title("Original", fontsize=9)
        axes[r, 0].axis("off")
        for c in range(1, 5):
            out = np.clip(aug(tf.expand_dims(sample, 0), training=True)[0].numpy(), 0.0, 1.0)
            axes[r, c].imshow(out)
            axes[r, c].set_title(f"Aug {c}", fontsize=9)
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_data_augmentation.png"), dpi=120)
    plt.close(fig)

    return X_train, X_test, y_train, y_test, aug


def make_dataset(X_train, aug, paired=True):
    ds = tf.data.Dataset.from_tensor_slices(X_train)
    ds = ds.shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)

    def apply_aug(batch):
        a = tf.clip_by_value(aug(batch, training=True), 0.0, 1.0)
        return (a, a) if paired else a

    return ds.map(apply_aug, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def build_cae():
    enc_in = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = enc_in
    for f in [32, 64, 128, 256]:
        x = layers.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
    x = layers.Flatten()(x)
    z = layers.Dense(LATENT_DIM, name="latent")(x)
    encoder = keras.Model(enc_in, z, name="cae_encoder")

    dec_in = keras.Input(shape=(LATENT_DIM,))
    d = layers.Dense(4 * 4 * 256, use_bias=False)(dec_in)
    d = layers.BatchNormalization()(d)
    d = layers.LeakyReLU(0.2)(d)
    d = layers.Reshape((4, 4, 256))(d)
    for f in [128, 64, 32, 32]:
        d = layers.Conv2DTranspose(f, 4, strides=2, padding="same", use_bias=False)(d)
        d = layers.BatchNormalization()(d)
        d = layers.LeakyReLU(0.2)(d)
    out = layers.Conv2D(3, 3, padding="same", activation="sigmoid")(d)
    decoder = keras.Model(dec_in, out, name="cae_decoder")

    model = keras.Model(enc_in, decoder(encoder(enc_in)), name="cae")
    return model, encoder, decoder


@keras.utils.register_keras_serializable()
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        eps = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * eps


def build_vae():
    enc_in = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = enc_in
    for f in [32, 64, 128, 256]:
        x = layers.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)
    z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])
    encoder = keras.Model(enc_in, [z_mean, z_log_var, z], name="vae_encoder")

    dec_in = keras.Input(shape=(LATENT_DIM,))
    d = layers.Dense(4 * 4 * 256, use_bias=False)(dec_in)
    d = layers.BatchNormalization()(d)
    d = layers.LeakyReLU(0.2)(d)
    d = layers.Reshape((4, 4, 256))(d)
    for f in [128, 64, 32, 32]:
        d = layers.Conv2DTranspose(f, 4, strides=2, padding="same", use_bias=False)(d)
        d = layers.BatchNormalization()(d)
        d = layers.LeakyReLU(0.2)(d)
    out = layers.Conv2D(3, 3, padding="same", activation="sigmoid")(d)
    decoder = keras.Model(dec_in, out, name="vae_decoder")

    return encoder, decoder


class VAE(keras.Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.kl_w = tf.Variable(0.0, trainable=False, dtype=tf.float32)

        self.total_tracker = keras.metrics.Mean(name="total_loss")
        self.recon_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_tracker = keras.metrics.Mean(name="kl_loss")
        self.mse_tracker = keras.metrics.Mean(name="mse")

    @property
    def metrics(self):
        return [self.total_tracker, self.recon_tracker, self.kl_tracker, self.mse_tracker]

    def call(self, inputs, training=False):
        z_mean, _, z = self.encoder(inputs, training=training)
        return self.decoder(z if training else z_mean, training=training)

    def _losses(self, data, training):
        z_mean, z_log_var, z = self.encoder(data, training=training)
        z_log_var = tf.clip_by_value(z_log_var, -10.0, 10.0)
        recon = self.decoder(z if training else z_mean, training=training)

        sq = tf.square(data - recon)
        recon_loss = tf.reduce_mean(tf.reduce_sum(sq, axis=(1, 2, 3)))
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        total = recon_loss + self.kl_w * kl_loss
        return total, recon_loss, kl_loss, tf.reduce_mean(sq)

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            total, recon_loss, kl_loss, mse = self._losses(data, training=True)
        grads = tape.gradient(total, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_tracker.update_state(total)
        self.recon_tracker.update_state(recon_loss)
        self.kl_tracker.update_state(kl_loss)
        self.mse_tracker.update_state(mse)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        total, recon_loss, kl_loss, mse = self._losses(data, training=False)
        self.total_tracker.update_state(total)
        self.recon_tracker.update_state(recon_loss)
        self.kl_tracker.update_state(kl_loss)
        self.mse_tracker.update_state(mse)
        return {m.name: m.result() for m in self.metrics}


class PrintCAE(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 20 == 0 or epoch == 0:
            lr = float(self.model.optimizer.learning_rate.numpy())
            print(f"Epoch [{epoch+1:3d}/{EPOCHS}] loss={logs['loss']:.5f} val_loss={logs['val_loss']:.5f} lr={lr:.1e}")


class KLSchedule(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.weights = []

    def on_epoch_begin(self, epoch, logs=None):
        w = BETA_MAX * min(1.0, (epoch + 1) / KL_WARMUP)
        self.model.kl_w.assign(w)
        self.weights.append(float(w))

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 20 == 0 or epoch == 0:
            w = float(self.model.kl_w.numpy())
            print(f"Epoch [{epoch+1:3d}/{EPOCHS}] kl_w={w:.2f} recon={logs['recon_loss']:.2f} kl={logs['kl_loss']:.2f} val_mse={logs['val_mse']:.5f}")


def eval_recons(orig, pred, y_test, classes):
    mse = float(np.mean((orig - pred) ** 2))
    mae = float(np.mean(np.abs(orig - pred)))
    rmse = float(np.sqrt(mse))
    psnrs = []
    ssims = []
    for a, b in zip(orig, pred):
        m = float(np.mean((a - b) ** 2))
        psnrs.append(20.0 * np.log10(1.0 / np.sqrt(max(m, 1e-10))))
        ssims.append(float(ssim(a, b, data_range=1.0, channel_axis=-1)))

    per_class = {}
    for idx, cls in enumerate(classes):
        mask = y_test == idx
        per_class[cls] = {
            "mse": float(np.mean((orig[mask] - pred[mask]) ** 2)),
            "psnr": float(np.mean(np.array(psnrs)[mask])),
            "ssim": float(np.mean(np.array(ssims)[mask])),
        }
    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "per_img_psnr": psnrs,
        "per_class": per_class,
    }


def get_sample_indices(y_test):
    indices = []
    for cls_idx, count in enumerate([4, 3, 3]):
        pos = np.where(y_test == cls_idx)[0]
        picks = np.linspace(0, len(pos) - 1, count, dtype=int)
        indices.extend(pos[picks].tolist())
    return indices


def show_reconstructions(orig, pred, y_test, classes, indices, title, fname):
    fig, axes = plt.subplots(2, len(indices), figsize=(15, 3.8))
    for i, idx in enumerate(indices):
        cls = classes[y_test[idx]]
        m = float(np.mean((orig[idx] - pred[idx]) ** 2))
        p = 20.0 * np.log10(1.0 / np.sqrt(max(m, 1e-10)))
        axes[0, i].imshow(orig[idx])
        axes[0, i].set_title(cls.replace("fresh", ""), fontsize=8.5, color=COLORS[cls])
        axes[0, i].axis("off")
        axes[1, i].imshow(np.clip(pred[idx], 0.0, 1.0))
        axes[1, i].set_title(f"{p:.1f} dB", fontsize=8)
        axes[1, i].axis("off")
    axes[0, 0].text(-0.18, 0.5, "Original", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontweight="bold")
    axes[1, 0].text(-0.18, 0.5, "Recon", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontweight="bold")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=130)
    plt.close(fig)


def plot_latent(z, y, classes, title, fname):
    pca = PCA(n_components=2, random_state=SEED)
    z_pca = pca.fit_transform(z)
    vr = pca.explained_variance_ratio_

    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=SEED)
    z_tsne = tsne.fit_transform(z)

    sil = float(silhouette_score(z, y))
    db = float(davies_bouldin_score(z, y))
    sil_2d = float(silhouette_score(z_tsne, y))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, cls in enumerate(classes):
        mask = y == i
        axes[0].scatter(z_pca[mask, 0], z_pca[mask, 1], s=30, alpha=0.8, label=NAMES[cls], color=COLORS[cls])
        axes[1].scatter(z_tsne[mask, 0], z_tsne[mask, 1], s=30, alpha=0.8, label=NAMES[cls], color=COLORS[cls])
    axes[0].set_title(f"PCA (PC1 {vr[0]*100:.1f}%, PC2 {vr[1]*100:.1f}%)")
    axes[0].legend(fontsize=8)
    axes[1].set_title(f"t-SNE (Sil={sil_2d:.3f})")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{title} | 64D Sil={sil:.3f}, DB={db:.3f}", fontsize=11.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=130)
    plt.close(fig)

    return {
        "pca": z_pca,
        "tsne": z_tsne,
        "var": [float(vr[0]), float(vr[1])],
        "sil_64d": sil,
        "db_64d": db,
        "sil_tsne": sil_2d,
        "std": float(np.std(z)),
    }


def main():
    classes = explore_dataset(PATH)
    X, y = load_dataset(PATH, classes)
    X_train, X_test, y_train, y_test, aug = prepare_splits(X, y, classes)

    print("\n4 & 5. Convolutional Autoencoder (CAE)")
    cae, cae_enc, cae_dec = build_cae()
    print(f"CAE params -> encoder: {cae_enc.count_params():,}, decoder: {cae_dec.count_params():,}, total: {cae.count_params():,}")

    cae.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss="mse", metrics=["mae"])
    ds_cae = make_dataset(X_train, aug, paired=True)
    t0 = time.time()
    hist_cae = cae.fit(
        ds_cae,
        epochs=EPOCHS,
        validation_data=(X_test, X_test),
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=30, min_lr=1e-5, verbose=0),
            PrintCAE(),
        ],
        verbose=0,
    )
    cae_time = time.time() - t0
    print(f"CAE done in {cae_time:.1f}s")

    ep = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(ep, hist_cae.history["loss"], label="Train")
    axes[0].plot(ep, hist_cae.history["val_loss"], label="Val")
    axes[0].set_title("CAE MSE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(ep, hist_cae.history["mae"], label="Train")
    axes[1].plot(ep, hist_cae.history["val_mae"], label="Val")
    axes[1].set_title("CAE MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_cae_training_loss.png"), dpi=130)
    plt.close(fig)

    cae_enc.save(os.path.join(MODEL_DIR, "cae_encoder.keras"))
    cae_dec.save(os.path.join(MODEL_DIR, "cae_decoder.keras"))

    print("\n6 & 7. CAE Evaluation & Latent Space")
    cae_pred = np.clip(cae.predict(X_test, batch_size=BATCH_SIZE, verbose=0), 0.0, 1.0)
    cae_res = eval_recons(X_test, cae_pred, y_test, classes)
    print(f"CAE -> MSE: {cae_res['mse']:.5f} | MAE: {cae_res['mae']:.5f} | PSNR: {cae_res['psnr']:.2f} dB | SSIM: {cae_res['ssim']:.4f}")

    sample_idx = get_sample_indices(y_test)
    show_reconstructions(X_test, cae_pred, y_test, classes, sample_idx,
                         "CAE: Original (Top) vs Reconstructed (Bottom)", "05_cae_reconstructions.png")

    cae_z = cae_enc.predict(X, batch_size=BATCH_SIZE, verbose=0)
    cae_lat = plot_latent(cae_z, y, classes, "CAE Latent Space", "06_cae_latent_space.png")

    print("\n8. Variational Autoencoder (VAE)")
    vae_enc, vae_dec = build_vae()
    vae = VAE(vae_enc, vae_dec)
    _ = vae(tf.zeros((1, IMG_SIZE, IMG_SIZE, 3)), training=False)
    print(f"VAE params -> encoder: {vae_enc.count_params():,}, decoder: {vae_dec.count_params():,}, total: {vae.count_params():,}")

    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=LR))
    ds_vae = make_dataset(X_train, aug, paired=False)
    kl_cb = KLSchedule()
    t0 = time.time()
    hist_vae = vae.fit(
        ds_vae,
        epochs=EPOCHS,
        validation_data=(X_test, X_test),
        callbacks=[
            kl_cb,
            keras.callbacks.ReduceLROnPlateau(monitor="val_mse", mode="min", factor=0.5, patience=35, min_lr=1e-5, verbose=0),
        ],
        verbose=0,
    )
    vae_time = time.time() - t0
    print(f"VAE done in {vae_time:.1f}s")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(ep, hist_vae.history["recon_loss"], label="Train")
    axes[0].plot(ep, hist_vae.history["val_recon_loss"], label="Val")
    axes[0].set_title("VAE Recon Loss (Sum SE)")
    axes[0].legend()
    axes[1].plot(ep, hist_vae.history["kl_loss"], label="Train")
    axes[1].plot(ep, hist_vae.history["val_kl_loss"], label="Val")
    axes[1].set_title("VAE KL Divergence")
    axes[1].legend()
    axes[2].plot(ep, hist_vae.history["mse"], label="Train MSE")
    axes[2].plot(ep, hist_vae.history["val_mse"], label="Val MSE")
    ax2 = axes[2].twinx()
    ax2.plot(ep, kl_cb.weights, "--", color="gray", alpha=0.7)
    axes[2].set_title("VAE Pixel MSE & KL Warmup")
    axes[2].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "07_vae_training_loss.png"), dpi=130)
    plt.close(fig)

    vae_enc.save(os.path.join(MODEL_DIR, "vae_encoder.keras"))
    vae_dec.save(os.path.join(MODEL_DIR, "vae_decoder.keras"))

    z_mean_test, _, _ = vae_enc.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    vae_pred = np.clip(vae_dec.predict(z_mean_test, batch_size=BATCH_SIZE, verbose=0), 0.0, 1.0)
    vae_res = eval_recons(X_test, vae_pred, y_test, classes)
    print(f"VAE -> MSE: {vae_res['mse']:.5f} | MAE: {vae_res['mae']:.5f} | PSNR: {vae_res['psnr']:.2f} dB | SSIM: {vae_res['ssim']:.4f}")

    show_reconstructions(X_test, vae_pred, y_test, classes, sample_idx,
                         "VAE: Original (Top) vs Reconstructed (Bottom)", "08_vae_reconstructions.png")

    vae_z, _, _ = vae_enc.predict(X, batch_size=BATCH_SIZE, verbose=0)
    vae_lat = plot_latent(vae_z, y, classes, "VAE Latent Space (z_mean)", "09_vae_latent_space.png")

    fig, axes = plt.subplots(2, 8, figsize=(14, 4.4))
    z_rand = np.random.default_rng(SEED + 7).normal(0.0, 1.0, size=(8, LATENT_DIM)).astype(np.float32)
    gen = np.clip(vae_dec.predict(z_rand, verbose=0), 0.0, 1.0)
    for i in range(8):
        axes[0, i].imshow(gen[i])
        axes[0, i].set_title(f"sample {i+1}", fontsize=8)
        axes[0, i].axis("off")

    z_a = z_mean_test[int(np.where(y_test == 0)[0][1])]
    z_o = z_mean_test[int(np.where(y_test == 2)[0][1])]
    alphas = np.linspace(0.0, 1.0, 8)
    z_mix = np.stack([(1 - a) * z_a + a * z_o for a in alphas]).astype(np.float32)
    mix_imgs = np.clip(vae_dec.predict(z_mix, verbose=0), 0.0, 1.0)
    for i, a in enumerate(alphas):
        axes[1, i].imshow(mix_imgs[i])
        axes[1, i].set_title(f"a={a:.2f}", fontsize=8)
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "10_vae_generation_interpolation.png"), dpi=130)
    plt.close(fig)

    print("\n9. Model Comparison (CAE vs VAE)")
    fig, axes = plt.subplots(3, len(sample_idx), figsize=(15, 5.2))
    for i, idx in enumerate(sample_idx):
        cls = classes[y_test[idx]]
        axes[0, i].imshow(X_test[idx])
        axes[0, i].set_title(cls.replace("fresh", ""), fontsize=8.5, color=COLORS[cls])
        axes[0, i].axis("off")
        axes[1, i].imshow(cae_pred[idx])
        axes[1, i].set_title(f"{cae_res['per_img_psnr'][idx]:.1f} dB", fontsize=8)
        axes[1, i].axis("off")
        axes[2, i].imshow(vae_pred[idx])
        axes[2, i].set_title(f"{vae_res['per_img_psnr'][idx]:.1f} dB", fontsize=8)
        axes[2, i].axis("off")
    for r, label in enumerate(["Original", "CAE", "VAE"]):
        axes[r, 0].text(-0.18, 0.5, label, transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "11_comparison_reconstructions.png"), dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    plots = [
        (0, 0, cae_lat["pca"], "CAE PCA"),
        (0, 1, vae_lat["pca"], "VAE PCA"),
        (1, 0, cae_lat["tsne"], f"CAE t-SNE (Sil={cae_lat['sil_tsne']:.3f})"),
        (1, 1, vae_lat["tsne"], f"VAE t-SNE (Sil={vae_lat['sil_tsne']:.3f})"),
    ]
    for r, c, pts, title in plots:
        for i, cls in enumerate(classes):
            mask = y == i
            axes[r, c].scatter(pts[mask, 0], pts[mask, 1], s=28, alpha=0.8, label=NAMES[cls], color=COLORS[cls])
        axes[r, c].set_title(title)
        axes[r, c].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "12_comparison_latent_space.png"), dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    x0 = np.arange(3)
    w = 0.35
    axes[0].bar(x0 - w/2, [cae_res["mse"], cae_res["mae"], cae_res["rmse"]], w, label="CAE")
    axes[0].bar(x0 + w/2, [vae_res["mse"], vae_res["mae"], vae_res["rmse"]], w, label="VAE")
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(["MSE", "MAE", "RMSE"])
    axes[0].set_title("Error Metrics")
    axes[0].legend()

    axes[1].bar(x0 - w/2, [cae_res["per_class"][c]["psnr"] for c in classes], w, label="CAE")
    axes[1].bar(x0 + w/2, [vae_res["per_class"][c]["psnr"] for c in classes], w, label="VAE")
    axes[1].set_xticks(x0)
    axes[1].set_xticklabels(["Apples", "Banana", "Oranges"])
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("Per-Class PSNR")
    axes[1].legend()

    axes[2].bar(x0 - w/2, [cae_res["per_class"][c]["ssim"] for c in classes], w, label="CAE")
    axes[2].bar(x0 + w/2, [vae_res["per_class"][c]["ssim"] for c in classes], w, label="VAE")
    axes[2].set_xticks(x0)
    axes[2].set_xticklabels(["Apples", "Banana", "Oranges"])
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("SSIM")
    axes[2].set_title("Per-Class SSIM")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "13_comparison_metrics.png"), dpi=130)
    plt.close(fig)

    print("\nSummary (Test Set):")
    print(f"CAE -> MSE={cae_res['mse']:.5f}, MAE={cae_res['mae']:.5f}, PSNR={cae_res['psnr']:.2f} dB, SSIM={cae_res['ssim']:.4f}, t-SNE Sil={cae_lat['sil_tsne']:.3f}")
    print(f"VAE -> MSE={vae_res['mse']:.5f}, MAE={vae_res['mae']:.5f}, PSNR={vae_res['psnr']:.2f} dB, SSIM={vae_res['ssim']:.4f}, t-SNE Sil={vae_lat['sil_tsne']:.3f}")


if __name__ == "__main__":
    main()
