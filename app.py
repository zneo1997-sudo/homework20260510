# app.py
# ============================================
# 生成模型课程作业整合版（Streamlit）
# 功能：
# 1) AE 与 VAE 重构对比
# 2) VAE 潜空间可视化、按坐标生成、样本插值
# 3) DCGAN 训练与样本生成
# 4) 支持 MNIST / Fashion-MNIST / 自定义上传图片
# 5) 修复 matplotlib 中文显示问题
#
# 运行：
# streamlit run app.py
#
# 推荐安装：
# pip install streamlit torch torchvision matplotlib pandas plotly pillow
#
# 可选（如果你想扩展文本到图像实验）：
# pip install diffusers transformers accelerate safetensors
# ============================================

import io
import os
import re
import zipfile
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import datasets, transforms
from torchvision.utils import make_grid

# ========= 可选：Diffusers =========
try:
    from diffusers import StableDiffusionPipeline
    DIFFUSERS_AVAILABLE = True
except Exception:
    DIFFUSERS_AVAILABLE = False

# ========= 基础配置 =========
st.set_page_config(
    page_title="生成模型实验平台",
    page_icon="🧠",
    layout="wide"
)

# 修复 matplotlib 中文乱码/口口口
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 28
INPUT_DIM = IMG_SIZE * IMG_SIZE
DATA_ROOT = "./data"

FASHION_LABELS = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


# ============================================
# 工具函数
# ============================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainHistory:
    train_total: list
    val_total: list
    train_recon: list
    val_recon: list
    train_kld: list
    val_kld: list


def to_np_img(x):
    return x.detach().cpu().squeeze().numpy()


def mse_value(a, b):
    return float(np.mean((a - b) ** 2))


def ensure_session_state():
    defaults = {
        "ae_model": None,
        "vae_model": None,
        "ae_history": None,
        "vae_history": None,
        "samples": None,
        "latent_full": None,
        "latent_labels": None,
        "label_names": None,
        "data_info": None,

        "gan_G": None,
        "gan_D": None,
        "gan_history": None,
        "gan_last_noise": None,
        "gan_last_scores": None,
        "gan_last_gen_imgs": None,

        "diff_last_image": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ============================================
# 自定义上传图片数据集
# ============================================
class UploadedImageDataset(Dataset):
    def __init__(self, images, labels, label_names):
        self.images = images  # list of tensors [1,28,28], 0~1
        self.labels = labels  # list of ints
        self.label_names = label_names  # idx -> str

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def infer_label_from_name(path: str):
    """
    规则：
    1. 如果是 zip 内部带目录，如 cat/1.png -> 标签为 cat
    2. 如果文件名类似 3_xxx.png 或 cat-001.png -> 取前缀
    3. 否则返回 未标注
    """
    norm_path = path.replace("\\", "/")
    parts = norm_path.split("/")

    # 如果有父目录
    if len(parts) >= 2 and parts[-2] not in ("", ".", "__MACOSX"):
        parent = parts[-2].strip()
        if parent:
            return parent

    base = os.path.basename(norm_path)
    stem = os.path.splitext(base)[0]

    if "_" in stem:
        prefix = stem.split("_")[0].strip()
        if prefix:
            return prefix
    if "-" in stem:
        prefix = stem.split("-")[0].strip()
        if prefix:
            return prefix

    # 如果文件名是数字或单词，也可直接当标签
    if re.fullmatch(r"[A-Za-z0-9]+", stem):
        return stem

    return "未标注"


def pil_to_tensor_28(img: Image.Image, invert: bool = False):
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE))
    if invert:
        img = ImageOps.invert(img)
    arr = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
    return tensor


def load_custom_dataset(uploaded_images, uploaded_zip, invert=False):
    """
    支持：
    - 多张图片直接上传
    - 一个 zip 包上传
    标签推断：
    - zip 的目录名
    - 文件名前缀
    """
    items = []  # (tensor, label_text)

    # 处理 zip
    if uploaded_zip is not None:
        try:
            zip_bytes = uploaded_zip.read()
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                for name in sorted(zf.namelist()):
                    lower = name.lower()
                    if lower.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                        with zf.open(name) as f:
                            img = Image.open(io.BytesIO(f.read()))
                            tensor = pil_to_tensor_28(img, invert=invert)
                            label_text = infer_label_from_name(name)
                            items.append((tensor, label_text))
        except Exception as e:
            raise ValueError(f"ZIP 文件读取失败：{e}")

    # 处理单独上传的图片
    if uploaded_images:
        for file in uploaded_images:
            try:
                img = Image.open(io.BytesIO(file.read()))
                tensor = pil_to_tensor_28(img, invert=invert)
                label_text = infer_label_from_name(file.name)
                items.append((tensor, label_text))
            except Exception as e:
                raise ValueError(f"图片 {file.name} 读取失败：{e}")

    if len(items) == 0:
        raise ValueError("请先上传图片，或者上传一个 ZIP 图片包。")

    label_texts = [lb for _, lb in items]
    unique_labels = sorted(list(set(label_texts)))
    label_to_idx = {lb: i for i, lb in enumerate(unique_labels)}

    images = [img for img, _ in items]
    labels = [label_to_idx[lb] for _, lb in items]

    return UploadedImageDataset(images, labels, unique_labels)


# ============================================
# 数据准备
# ============================================
def get_builtin_datasets(dataset_name="MNIST"):
    transform = transforms.ToTensor()
    if dataset_name == "MNIST":
        train_ds = datasets.MNIST(DATA_ROOT, train=True, download=True, transform=transform)
        test_ds = datasets.MNIST(DATA_ROOT, train=False, download=True, transform=transform)
        label_names = [str(i) for i in range(10)]
    else:
        train_ds = datasets.FashionMNIST(DATA_ROOT, train=True, download=True, transform=transform)
        test_ds = datasets.FashionMNIST(DATA_ROOT, train=False, download=True, transform=transform)
        label_names = FASHION_LABELS
    return train_ds, test_ds, label_names


def build_loaders_builtin(train_ds, test_ds, batch_size=128, train_limit=10000, test_limit=2000, seed=42):
    if train_limit and train_limit < len(train_ds):
        train_ds = Subset(train_ds, list(range(train_limit)))
    if test_limit and test_limit < len(test_ds):
        test_ds = Subset(test_ds, list(range(test_limit)))

    val_size = max(1, int(0.1 * len(train_ds)))
    train_size = len(train_ds) - val_size

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(train_ds, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    info = {
        "train_count": len(train_subset),
        "val_count": len(val_subset),
        "test_count": len(test_ds),
    }
    return train_loader, val_loader, test_loader, info


def build_loaders_custom(dataset, batch_size=64, seed=42):
    n = len(dataset)
    if n < 10:
        raise ValueError("自定义数据集至少建议上传 10 张图片，最好 30 张以上。")

    test_size = max(1, int(0.1 * n))
    val_size = max(1, int(0.1 * n))
    train_size = n - test_size - val_size

    if train_size < 1:
        raise ValueError("图片数量太少，无法切分为训练/验证/测试集。")

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset, test_subset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=0)

    info = {
        "train_count": len(train_subset),
        "val_count": len(val_subset),
        "test_count": len(test_subset),
    }
    return train_loader, val_loader, test_loader, info


def prepare_data(
    source_mode,
    dataset_name,
    uploaded_images,
    uploaded_zip,
    invert_custom,
    batch_size,
    train_limit,
    test_limit,
    seed
):
    if source_mode == "内置数据集":
        train_ds, test_ds, label_names = get_builtin_datasets(dataset_name)
        train_loader, val_loader, test_loader, info = build_loaders_builtin(
            train_ds, test_ds,
            batch_size=batch_size,
            train_limit=train_limit,
            test_limit=test_limit,
            seed=seed
        )
        info["source"] = dataset_name
        return train_loader, val_loader, test_loader, label_names, info

    else:
        custom_ds = load_custom_dataset(
            uploaded_images=uploaded_images,
            uploaded_zip=uploaded_zip,
            invert=invert_custom
        )
        train_loader, val_loader, test_loader, info = build_loaders_custom(
            custom_ds,
            batch_size=batch_size,
            seed=seed
        )
        info["source"] = "自定义上传图片"
        return train_loader, val_loader, test_loader, custom_ds.label_names, info


# ============================================
# 模型：AE / VAE
# ============================================
class Autoencoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(INPUT_DIM, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, INPUT_DIM), nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon.view(-1, 1, IMG_SIZE, IMG_SIZE), z


class SimpleVAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc1 = nn.Linear(INPUT_DIM, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        self.fc3 = nn.Linear(latent_dim, 128)
        self.fc4 = nn.Linear(128, 256)
        self.fc5 = nn.Linear(256, INPUT_DIM)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc3(z))
        h = F.relu(self.fc4(h))
        out = torch.sigmoid(self.fc5(h))
        return out

    def forward(self, x):
        x = x.view(x.size(0), -1)
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon.view(-1, 1, IMG_SIZE, IMG_SIZE), mu, logvar, z


def ae_loss(recon_x, x):
    return F.mse_loss(recon_x, x, reduction="mean")


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    recon = F.mse_loss(recon_x, x, reduction="mean")
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kld, recon, kld


def train_autoencoder(model, train_loader, val_loader, epochs=10, lr=1e-3, progress_callback=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = TrainHistory([], [], [], [], [], [])

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for x, _ in train_loader:
            x = x.to(DEVICE)
            optimizer.zero_grad()
            recon, _ = model(x)
            loss = ae_loss(recon, x)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val_losses = []
        model.eval()
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(DEVICE)
                recon, _ = model(x)
                val_losses.append(ae_loss(recon, x).item())

        history.train_total.append(float(np.mean(train_losses)))
        history.val_total.append(float(np.mean(val_losses)))
        history.train_recon.append(float(np.mean(train_losses)))
        history.val_recon.append(float(np.mean(val_losses)))
        history.train_kld.append(0.0)
        history.val_kld.append(0.0)

        if progress_callback:
            progress_callback(epoch + 1, epochs, f"AE 第 {epoch + 1}/{epochs} 轮完成")

    return history


def train_vae(model, train_loader, val_loader, epochs=10, lr=1e-3, beta=1.0, progress_callback=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = TrainHistory([], [], [], [], [], [])

    for epoch in range(epochs):
        model.train()
        train_total, train_recon, train_kld = [], [], []
        for x, _ in train_loader:
            x = x.to(DEVICE)
            optimizer.zero_grad()
            recon, mu, logvar, _ = model(x)
            total, recon_loss, kld = vae_loss(recon, x, mu, logvar, beta)
            total.backward()
            optimizer.step()
            train_total.append(total.item())
            train_recon.append(recon_loss.item())
            train_kld.append(kld.item())

        val_total, val_recon, val_kld = [], [], []
        model.eval()
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(DEVICE)
                recon, mu, logvar, _ = model(x)
                total, recon_loss, kld = vae_loss(recon, x, mu, logvar, beta)
                val_total.append(total.item())
                val_recon.append(recon_loss.item())
                val_kld.append(kld.item())

        history.train_total.append(float(np.mean(train_total)))
        history.val_total.append(float(np.mean(val_total)))
        history.train_recon.append(float(np.mean(train_recon)))
        history.val_recon.append(float(np.mean(val_recon)))
        history.train_kld.append(float(np.mean(train_kld)))
        history.val_kld.append(float(np.mean(val_kld)))

        if progress_callback:
            progress_callback(epoch + 1, epochs, f"VAE 第 {epoch + 1}/{epochs} 轮完成")

    return history


@torch.no_grad()
def collect_test_examples(ae_model, vae_model, test_loader, max_items=128):
    ae_model.eval()
    vae_model.eval()

    originals, ae_recons, vae_recons, labels = [], [], [], []

    total_count = 0
    for x, y in test_loader:
        x = x.to(DEVICE)
        ae_out, _ = ae_model(x)
        vae_out, _, _, _ = vae_model(x)

        originals.append(x.cpu())
        ae_recons.append(ae_out.cpu())
        vae_recons.append(vae_out.cpu())
        labels.append(y.cpu())

        total_count += x.size(0)
        if total_count >= max_items:
            break

    originals = torch.cat(originals, dim=0)[:max_items]
    ae_recons = torch.cat(ae_recons, dim=0)[:max_items]
    vae_recons = torch.cat(vae_recons, dim=0)[:max_items]
    labels = torch.cat(labels, dim=0)[:max_items]

    return originals, ae_recons, vae_recons, labels


@torch.no_grad()
def collect_vae_latent(vae_model, data_loader):
    vae_model.eval()
    mus, labels = [], []
    for x, y in data_loader:
        x = x.to(DEVICE)
        mu, _ = vae_model.encode(x.view(x.size(0), -1))
        mus.append(mu.cpu())
        labels.append(y)
    return torch.cat(mus).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def generate_from_latent(vae_model, z):
    vae_model.eval()
    z_tensor = torch.tensor(z, dtype=torch.float32).to(DEVICE).unsqueeze(0)
    out = vae_model.decode(z_tensor).view(IMG_SIZE, IMG_SIZE).cpu().numpy()
    return out


def interpolate(z1, z2, steps=5):
    return [z1 * (1 - a) + z2 * a for a in np.linspace(0, 1, steps)]


# ============================================
# 模型：DCGAN（轻量）
# ============================================
class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.latent_dim = latent_dim
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256), nn.ReLU(True),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512), nn.ReLU(True),

            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024), nn.ReLU(True),

            nn.Linear(1024, IMG_SIZE * IMG_SIZE),
            nn.Tanh()
        )

    def forward(self, z):
        out = self.model(z)
        return out.view(z.size(0), 1, IMG_SIZE, IMG_SIZE)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(IMG_SIZE * IMG_SIZE, 512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.model(x)


def train_dcgan(train_loader, epochs=20, latent_dim=100, lr=2e-4, progress_callback=None):
    G = Generator(latent_dim).to(DEVICE)
    D = Discriminator().to(DEVICE)

    optimizer_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    d_losses, g_losses = [], []

    for epoch in range(epochs):
        epoch_d_losses = []
        epoch_g_losses = []

        for real_imgs, _ in train_loader:
            real_imgs = real_imgs.to(DEVICE)
            real_imgs = real_imgs * 2 - 1  # 0~1 -> -1~1

            batch_size = real_imgs.size(0)

            real_labels = torch.ones(batch_size, 1, device=DEVICE)
            fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

            # ---- 训练判别器 ----
            optimizer_D.zero_grad()
            z = torch.randn(batch_size, latent_dim, device=DEVICE)
            fake_imgs = G(z)

            real_loss = criterion(D(real_imgs), real_labels)
            fake_loss = criterion(D(fake_imgs.detach()), fake_labels)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # ---- 训练生成器 ----
            optimizer_G.zero_grad()
            z = torch.randn(batch_size, latent_dim, device=DEVICE)
            fake_imgs = G(z)
            g_loss = criterion(D(fake_imgs), real_labels)
            g_loss.backward()
            optimizer_G.step()

            epoch_d_losses.append(d_loss.item())
            epoch_g_losses.append(g_loss.item())

        d_losses.append(float(np.mean(epoch_d_losses)))
        g_losses.append(float(np.mean(epoch_g_losses)))

        if progress_callback:
            progress_callback(
                epoch + 1,
                epochs,
                f"DCGAN 第 {epoch + 1}/{epochs} 轮完成 | D: {d_losses[-1]:.4f} | G: {g_losses[-1]:.4f}"
            )

    history = {
        "d_losses": d_losses,
        "g_losses": g_losses,
        "latent_dim": latent_dim,
        "epochs": epochs
    }
    return G, D, history


@torch.no_grad()
def sample_dcgan(G, D, latent_dim=100, n=16):
    G.eval()
    D.eval()

    z = torch.randn(n, latent_dim, device=DEVICE)
    gen_imgs = G(z)
    scores = D(gen_imgs).view(-1).cpu().numpy()
    return z.cpu().numpy(), gen_imgs.cpu(), scores


# ============================================
# 可视化函数
# ============================================
def build_recon_figure(original, ae_rec, vae_rec):
    err_ae = np.abs(original - ae_rec)
    err_vae = np.abs(original - vae_rec)

    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    axes[0, 0].imshow(original, cmap="gray")
    axes[0, 0].set_title("输入图像")

    axes[0, 1].imshow(ae_rec, cmap="gray")
    axes[0, 1].set_title("AE 重构")

    axes[0, 2].imshow(err_ae, cmap="hot")
    axes[0, 2].set_title("AE 误差热力图")

    axes[1, 0].imshow(original, cmap="gray")
    axes[1, 0].set_title("输入图像")

    axes[1, 1].imshow(vae_rec, cmap="gray")
    axes[1, 1].set_title("VAE 重构")

    axes[1, 2].imshow(err_vae, cmap="hot")
    axes[1, 2].set_title("VAE 误差热力图")

    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    return fig


def build_loss_figure(ae_hist, vae_hist):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(ae_hist.train_total, label="AE 训练")
    axes[0].plot(ae_hist.val_total, label="AE 验证")
    axes[0].plot(vae_hist.train_total, label="VAE 训练")
    axes[0].plot(vae_hist.val_total, label="VAE 验证")
    axes[0].set_title("总损失曲线")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(vae_hist.train_recon, label="重构误差（训练）")
    axes[1].plot(vae_hist.val_recon, label="重构误差（验证）")
    axes[1].plot(vae_hist.train_kld, label="KL散度（训练）")
    axes[1].plot(vae_hist.val_kld, label="KL散度（验证）")
    axes[1].set_title("VAE 损失组成")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    return fig


def build_interpolation_figure(imgs):
    fig, axes = plt.subplots(1, len(imgs), figsize=(2 * len(imgs), 2.2))
    if len(imgs) == 1:
        axes = [axes]
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Step {i+1}")
        ax.axis("off")
    fig.tight_layout()
    return fig


def build_gan_loss_figure(d_losses, g_losses):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(d_losses, label="D Loss")
    ax.plot(g_losses, label="G Loss")
    ax.set_title("DCGAN 训练损失曲线")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def build_generated_grid_figure(gen_imgs):
    grid = make_grid(gen_imgs, nrow=4, normalize=True, value_range=(-1, 1))
    grid_np = grid.squeeze().numpy()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid_np, cmap="gray")
    ax.set_title("DCGAN 生成样本网格")
    ax.axis("off")
    fig.tight_layout()
    return fig


# ============================================
# 可选：Diffusers
# ============================================
@st.cache_resource(show_spinner=False)
def load_diffusion_pipeline(model_id):
    pipe = StableDiffusionPipeline.from_pretrained(model_id)
    pipe = pipe.to(DEVICE)
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass
    return pipe


# ============================================
# 主应用
# ============================================
def main():
    ensure_session_state()

    st.title("🧠 生成模型实验平台（AE / VAE / DCGAN）")
    st.caption(f"当前设备：{DEVICE}")

    # -------------------------
    # Sidebar：全局参数
    # -------------------------
    with st.sidebar:
        st.header("全局配置")

        source_mode = st.radio(
            "数据来源",
            ["内置数据集", "自定义上传图片"],
            horizontal=False
        )

        dataset_name = "MNIST"
        uploaded_images = None
        uploaded_zip = None
        invert_custom = False

        if source_mode == "内置数据集":
            dataset_name = st.selectbox("选择数据集", ["MNIST", "FashionMNIST"])
            st.info("内置数据集适合快速演示与复现实验结果。")
        else:
            uploaded_images = st.file_uploader(
                "上传多张图片（可直接多选）",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
                accept_multiple_files=True
            )
            uploaded_zip = st.file_uploader(
                "或者上传一个 ZIP 图片包",
                type=["zip"]
            )
            invert_custom = st.checkbox("自定义图片反色预处理", value=False)
            st.markdown(
                """
                **自定义图片标签规则：**
                - 推荐 ZIP 目录结构：`cat/xxx.png`, `dog/xxx.png`
                - 或者文件名格式：`cat_001.png`, `3_001.png`
                - 如果没有标签，也可以直接上传，系统会按“未标注”处理
                """
            )

        batch_size = st.number_input("Batch Size", min_value=8, max_value=512, value=128, step=8)
        seed = st.number_input("随机种子", min_value=0, max_value=999999, value=42, step=1)

        st.subheader("题 1 / 题 2 参数（AE + VAE）")
        aevae_epochs = st.number_input("AE/VAE Epochs", min_value=1, max_value=500, value=8, step=1)
        lr = st.number_input("AE/VAE 学习率", min_value=0.00001, max_value=1.0, value=0.001, step=0.0001, format="%.5f")
        ae_latent_dim = st.number_input("AE 潜变量维度", min_value=2, max_value=128, value=16, step=1)
        vae_latent_dim = st.number_input("VAE 潜变量维度", min_value=2, max_value=32, value=2, step=1)
        beta = st.number_input("VAE Beta", min_value=0.0, max_value=20.0, value=1.0, step=0.1)

        if source_mode == "内置数据集":
            train_limit = st.number_input("内置训练样本数上限", min_value=100, max_value=60000, value=10000, step=100)
            test_limit = st.number_input("内置测试样本数上限", min_value=32, max_value=10000, value=512, step=32)
        else:
            train_limit = None
            test_limit = None

        st.subheader("题 3 参数（DCGAN）")
        gan_epochs = st.number_input("DCGAN Epochs", min_value=1, max_value=500, value=50, step=1)
        gan_lr = st.number_input("DCGAN 学习率", min_value=0.00001, max_value=1.0, value=0.0002, step=0.0001, format="%.5f")
        gan_latent_dim = st.number_input("GAN 噪声维度", min_value=8, max_value=256, value=100, step=4)

    # -------------------------
    # 选项卡
    # -------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "第一题：AE 与 VAE 重构对比",
        "第二题：VAE 潜空间",
        "第三题：DCGAN 生成实验",
        "可选：Diffusers 文本到图像"
    ])

    # =====================================
    # 第一题：AE 与 VAE
    # =====================================
    with tab1:
        st.subheader("第一题：实现自编码器与 VAE 的重构对比")

        col_a, col_b = st.columns([1, 1])
        with col_a:
            start_aevae = st.button("开始训练 AE + VAE", use_container_width=True)
        with col_b:
            show_data_info_btn = st.button("查看当前数据配置", use_container_width=True)

        if show_data_info_btn:
            try:
                train_loader, val_loader, test_loader, label_names, info = prepare_data(
                    source_mode=source_mode,
                    dataset_name=dataset_name,
                    uploaded_images=uploaded_images,
                    uploaded_zip=uploaded_zip,
                    invert_custom=invert_custom,
                    batch_size=batch_size,
                    train_limit=train_limit,
                    test_limit=test_limit,
                    seed=seed
                )
                st.success("数据集准备成功")
                st.json({
                    "数据来源": info["source"],
                    "训练集数量": info["train_count"],
                    "验证集数量": info["val_count"],
                    "测试集数量": info["test_count"],
                    "标签数": len(label_names)
                })
            except Exception as e:
                st.error(f"数据集准备失败：{e}")

        if start_aevae:
            try:
                set_seed(seed)

                train_loader, val_loader, test_loader, label_names, info = prepare_data(
                    source_mode=source_mode,
                    dataset_name=dataset_name,
                    uploaded_images=uploaded_images,
                    uploaded_zip=uploaded_zip,
                    invert_custom=invert_custom,
                    batch_size=batch_size,
                    train_limit=train_limit,
                    test_limit=test_limit,
                    seed=seed
                )

                st.session_state.label_names = label_names
                st.session_state.data_info = info

                ae_model = Autoencoder(latent_dim=ae_latent_dim).to(DEVICE)
                vae_model = SimpleVAE(latent_dim=vae_latent_dim).to(DEVICE)

                status_text = st.empty()
                progress_bar = st.progress(0)

                def ae_callback(epoch, total, msg):
                    ratio = int(50 * epoch / total)
                    progress_bar.progress(ratio)
                    status_text.info(msg)

                def vae_callback(epoch, total, msg):
                    ratio = 50 + int(50 * epoch / total)
                    progress_bar.progress(ratio)
                    status_text.info(msg)

                status_text.info("开始训练 AE ...")
                ae_history = train_autoencoder(
                    ae_model, train_loader, val_loader,
                    epochs=int(aevae_epochs),
                    lr=float(lr),
                    progress_callback=ae_callback
                )

                status_text.info("开始训练 VAE ...")
                vae_history = train_vae(
                    vae_model, train_loader, val_loader,
                    epochs=int(aevae_epochs),
                    lr=float(lr),
                    beta=float(beta),
                    progress_callback=vae_callback
                )

                samples = collect_test_examples(
                    ae_model, vae_model, test_loader,
                    max_items=min(128, st.session_state.data_info["test_count"])
                )
                latent_full, latent_labels = collect_vae_latent(vae_model, test_loader)

                st.session_state.ae_model = ae_model
                st.session_state.vae_model = vae_model
                st.session_state.ae_history = ae_history
                st.session_state.vae_history = vae_history
                st.session_state.samples = samples
                st.session_state.latent_full = latent_full
                st.session_state.latent_labels = latent_labels

                progress_bar.progress(100)
                status_text.success("AE 与 VAE 训练完成")

            except Exception as e:
                st.error(f"训练失败：{e}")

        if st.session_state.samples is not None:
            originals, ae_recons, vae_recons, labels = st.session_state.samples
            max_idx = len(originals) - 1

            st.markdown("### 重构结果展示")
            sample_idx = st.slider("选择测试样本索引", 0, max_idx, 0, 1)

            original = to_np_img(originals[sample_idx])
            ae_rec = to_np_img(ae_recons[sample_idx])
            vae_rec = to_np_img(vae_recons[sample_idx])

            fig = build_recon_figure(original, ae_rec, vae_rec)
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

            ae_mse = mse_value(original, ae_rec)
            vae_mse = mse_value(original, vae_rec)
            label_id = int(labels[sample_idx].item())
            label_name = (
                st.session_state.label_names[label_id]
                if st.session_state.label_names and label_id < len(st.session_state.label_names)
                else str(label_id)
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("样本标签", label_name)
            c2.metric("AE MSE", f"{ae_mse:.6f}")
            c3.metric("VAE MSE", f"{vae_mse:.6f}")
            c4.metric("当前更优", "AE" if ae_mse < vae_mse else "VAE")

            st.markdown("### Loss 曲线")
            fig_loss = build_loss_figure(st.session_state.ae_history, st.session_state.vae_history)
            st.pyplot(fig_loss, use_container_width=True)
            plt.close(fig_loss)

            if st.session_state.data_info is not None:
                st.markdown("### 当前训练数据集信息")
                st.json({
                    "数据来源": st.session_state.data_info["source"],
                    "训练集数量": st.session_state.data_info["train_count"],
                    "验证集数量": st.session_state.data_info["val_count"],
                    "测试集数量": st.session_state.data_info["test_count"],
                })
        else:
            st.info("请先训练 AE + VAE。")

    # =====================================
    # 第二题：VAE 潜空间
    # =====================================
    with tab2:
        st.subheader("第二题：VAE 二维潜空间散点图、按坐标生成、潜空间插值")

        if st.session_state.vae_model is None or st.session_state.latent_full is None:
            st.info("请先在第一题中训练 VAE。")
        else:
            latent_full = st.session_state.latent_full
            latent_labels = st.session_state.latent_labels
            label_names = st.session_state.label_names or []

            # 只取前 2 维展示
            z1_all = latent_full[:, 0]
            z2_all = latent_full[:, 1]
            label_texts = []
            for lb in latent_labels:
                if lb < len(label_names):
                    label_texts.append(label_names[int(lb)])
                else:
                    label_texts.append(str(int(lb)))

            df = pd.DataFrame({
                "idx": np.arange(len(latent_full)),
                "z1": z1_all,
                "z2": z2_all,
                "label_idx": latent_labels.astype(int),
                "label_text": label_texts
            })

            color_mode = st.radio("散点图着色方式", ["按标签", "按样本编号"], horizontal=True)

            if color_mode == "按标签":
                fig_scatter = px.scatter(
                    df,
                    x="z1",
                    y="z2",
                    color="label_text",
                    hover_data=["idx", "label_idx"],
                    title="VAE 潜空间散点图（前两维）"
                )
            else:
                fig_scatter = px.scatter(
                    df,
                    x="z1",
                    y="z2",
                    color="idx",
                    hover_data=["label_text", "label_idx"],
                    title="VAE 潜空间散点图（前两维）"
                )

            fig_scatter.update_layout(
                xaxis_title="z1",
                yaxis_title="z2",
                legend_title="类别"
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            st.markdown("### 1）按潜空间坐标生成图像")
            col1, col2, col3 = st.columns([1, 1, 1])

            z1_input = col1.number_input("z1 坐标", value=float(np.mean(z1_all)), format="%.4f")
            z2_input = col2.number_input("z2 坐标", value=float(np.mean(z2_all)), format="%.4f")
            gen_btn = col3.button("按坐标生成图像", use_container_width=True)

            if gen_btn:
                latent_dim = st.session_state.vae_model.latent_dim
                z = np.zeros(latent_dim, dtype=np.float32)
                z[0] = float(z1_input)
                z[1] = float(z2_input)
                img = generate_from_latent(st.session_state.vae_model, z)

                fig_gen, ax = plt.subplots(figsize=(3, 3))
                ax.imshow(img, cmap="gray")
                ax.set_title("按坐标生成的图像")
                ax.axis("off")
                st.pyplot(fig_gen)
                plt.close(fig_gen)

            st.markdown("### 2）选择一个测试样本并查看其潜向量位置")
            sample_idx = st.number_input(
                "样本索引",
                min_value=0,
                max_value=len(latent_full) - 1,
                value=0,
                step=1
            )

            sample_z = latent_full[int(sample_idx)]
            st.write(f"该样本前两维潜向量：z1 = {sample_z[0]:.4f}, z2 = {sample_z[1]:.4f}")

            sample_img = generate_from_latent(st.session_state.vae_model, sample_z)
            fig_sample, ax = plt.subplots(figsize=(3, 3))
            ax.imshow(sample_img, cmap="gray")
            ax.set_title("该样本潜向量解码结果")
            ax.axis("off")
            st.pyplot(fig_sample)
            plt.close(fig_sample)

            st.markdown("### 3）选择两张样本进行潜空间插值")
            c1, c2, c3 = st.columns([1, 1, 1])
            idx1 = c1.number_input("样本 1 索引", min_value=0, max_value=len(latent_full)-1, value=0, step=1)
            idx2 = c2.number_input("样本 2 索引", min_value=0, max_value=len(latent_full)-1, value=min(1, len(latent_full)-1), step=1)
            steps = c3.slider("插值步数", min_value=3, max_value=12, value=5, step=1)

            if st.button("生成插值序列", use_container_width=True):
                z_start = latent_full[int(idx1)]
                z_end = latent_full[int(idx2)]
                seq = interpolate(z_start, z_end, steps=steps)
                imgs = [generate_from_latent(st.session_state.vae_model, z) for z in seq]

                fig_interp = build_interpolation_figure(imgs)
                st.pyplot(fig_interp, use_container_width=True)
                plt.close(fig_interp)

                st.caption("插值序列展示了从样本 1 到样本 2 的潜空间连续过渡效果。")

    # =====================================
    # 第三题：DCGAN
    # =====================================
    with tab3:
        st.subheader("第三题：DCGAN 生成实验")

        col1, col2 = st.columns([1, 1])
        train_gan_btn = col1.button("开始训练 DCGAN", use_container_width=True)
        sample_gan_btn = col2.button("生成样本", use_container_width=True)

        if train_gan_btn:
            try:
                set_seed(seed)

                train_loader, val_loader, test_loader, label_names, info = prepare_data(
                    source_mode=source_mode,
                    dataset_name=dataset_name,
                    uploaded_images=uploaded_images,
                    uploaded_zip=uploaded_zip,
                    invert_custom=invert_custom,
                    batch_size=batch_size,
                    train_limit=train_limit,
                    test_limit=test_limit,
                    seed=seed
                )

                st.session_state.data_info = info

                status_text = st.empty()
                progress_bar = st.progress(0)

                def gan_callback(epoch, total, msg):
                    progress_bar.progress(int(100 * epoch / total))
                    status_text.info(msg)

                G, D, history = train_dcgan(
                    train_loader=train_loader,
                    epochs=int(gan_epochs),
                    latent_dim=int(gan_latent_dim),
                    lr=float(gan_lr),
                    progress_callback=gan_callback
                )

                st.session_state.gan_G = G
                st.session_state.gan_D = D
                st.session_state.gan_history = history

                progress_bar.progress(100)
                status_text.success("DCGAN 训练完成")

            except Exception as e:
                st.error(f"DCGAN 训练失败：{e}")

        if st.session_state.gan_history is not None:
            st.markdown("### DCGAN 训练损失曲线")
            fig_gan_loss = build_gan_loss_figure(
                st.session_state.gan_history["d_losses"],
                st.session_state.gan_history["g_losses"]
            )
            st.pyplot(fig_gan_loss, use_container_width=True)
            plt.close(fig_gan_loss)

        if sample_gan_btn:
            if st.session_state.gan_G is None or st.session_state.gan_D is None:
                st.warning("请先训练 DCGAN。")
            else:
                z, gen_imgs, scores = sample_dcgan(
                    st.session_state.gan_G,
                    st.session_state.gan_D,
                    latent_dim=int(gan_latent_dim),
                    n=16
                )
                st.session_state.gan_last_noise = z
                st.session_state.gan_last_gen_imgs = gen_imgs
                st.session_state.gan_last_scores = scores

        if st.session_state.gan_last_gen_imgs is not None:
            st.markdown("### 生成器输入噪声（示例：第 1 个样本前 12 维）")
            st.code(np.array2string(st.session_state.gan_last_noise[0][:12], precision=4))

            st.markdown("### 生成样本网格")
            fig_grid = build_generated_grid_figure(st.session_state.gan_last_gen_imgs)
            st.pyplot(fig_grid)
            plt.close(fig_grid)

            st.markdown("### 判别器分数")
            score_str = ", ".join([f"{s:.3f}" for s in st.session_state.gan_last_scores])
            st.write(score_str)

            st.caption("分数越接近 1，表示判别器越倾向于认为该图像是真实的。")

    # =====================================
    # 可选：Diffusers
    # =====================================
    with tab4:
        st.subheader("可选扩展：Diffusers 文本到图像参数实验")

        if not DIFFUSERS_AVAILABLE:
            st.info("当前环境未安装 diffusers。若需要该功能，请安装：diffusers transformers accelerate safetensors")
        else:
            st.warning("该功能为可选扩展，首次加载模型可能较慢，且需要较多内存。")

            model_id = st.text_input(
                "模型名称",
                value="hf-internal-testing/tiny-stable-diffusion-pipe"
            )

            prompt = st.text_input("Prompt", value="a cute handwritten digit poster, simple black and white")
            negative_prompt = st.text_input("Negative Prompt", value="")
            steps = st.slider("采样步数", min_value=5, max_value=50, value=20, step=1)
            guidance_scale = st.slider("Guidance Scale", min_value=1.0, max_value=15.0, value=7.5, step=0.5)
            seed_diff = st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)

            if st.button("生成文本到图像结果", use_container_width=True):
                try:
                    with st.spinner("正在加载扩散模型并生成图像，请稍候..."):
                        pipe = load_diffusion_pipeline(model_id)
                        generator = torch.Generator(device=str(DEVICE)).manual_seed(int(seed_diff))

                        result = pipe(
                            prompt=prompt,
                            negative_prompt=negative_prompt if negative_prompt.strip() else None,
                            num_inference_steps=int(steps),
                            guidance_scale=float(guidance_scale),
                            generator=generator
                        )
                        image = result.images[0]
                        st.session_state.diff_last_image = image

                    st.success("生成完成")
                except Exception as e:
                    st.error(f"生成失败：{e}")

            if st.session_state.diff_last_image is not None:
                st.image(st.session_state.diff_last_image, caption="Diffusers 生成结果", use_container_width=True)

    # 页脚
    st.markdown("---")
    st.markdown(
        """
        **部署建议：**
        1. 将本文件保存为 `app.py`  
        2. 上传到 GitHub 仓库  
        3. 在 Streamlit Community Cloud 中选择该仓库并运行 `app.py`  
        4. 建议同时提供 `requirements.txt`
        """
    )


if __name__ == "__main__":
    main()