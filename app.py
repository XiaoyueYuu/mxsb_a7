from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10


IMAGE_SIZE = 32
IMAGE_CHANNELS = 3
DATA_DIR = Path("data")
CIFAR_CAT_LABEL = 3
CIFAR_DOG_LABEL = 5
CLASS_NAME_MAP = {
    CIFAR_CAT_LABEL: "猫",
    CIFAR_DOG_LABEL: "狗",
}
ROTATION_LABELS = ["0°", "90°", "180°", "270°"]


@dataclass
class RotationConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    subset_size: int
    noise_std: float
    sample_index: int
    sample_rotation: int
    seed: int = 42


@dataclass
class MAEConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    subset_size: int
    mask_ratio: float
    patch_size: int
    sample_index: int
    seed: int = 42


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@st.cache_data(show_spinner=False)
def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    train_dataset = CIFAR10(root=str(DATA_DIR), train=True, download=True)
    test_dataset = CIFAR10(root=str(DATA_DIR), train=False, download=True)
    images = np.concatenate([train_dataset.data, test_dataset.data], axis=0)
    labels = np.concatenate([np.array(train_dataset.targets), np.array(test_dataset.targets)], axis=0)
    selected = np.isin(labels, [CIFAR_CAT_LABEL, CIFAR_DOG_LABEL])
    filtered_images = images[selected].astype(np.float32) / 255.0
    filtered_labels = labels[selected].astype(np.int64)
    return filtered_images, filtered_labels


def build_split_indices(total_size: int, subset_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    subset_size = max(80, min(subset_size, total_size))
    rng = np.random.default_rng(seed)
    indices = rng.permutation(total_size)[:subset_size]
    val_size = max(16, int(subset_size * 0.2))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    return train_indices, val_indices


def rotate_image(image: np.ndarray, rotation_label: int) -> np.ndarray:
    return np.rot90(image, k=rotation_label).copy()


def add_noise(image: np.ndarray, noise_std: float, seed: int | None = None) -> np.ndarray:
    if noise_std <= 0:
        return image.copy()
    rng = np.random.default_rng(seed)
    noisy = image + rng.normal(0.0, noise_std, image.shape)
    return np.clip(noisy, 0.0, 1.0)


def make_patch_mask(image_size: int, patch_size: int, mask_ratio: float, seed: int | None = None) -> np.ndarray:
    grid_h = image_size // patch_size
    grid_w = image_size // patch_size
    total_patches = grid_h * grid_w
    masked_patches = max(1, min(total_patches - 1, int(round(total_patches * mask_ratio))))
    rng = np.random.default_rng(seed)
    selected = rng.choice(total_patches, size=masked_patches, replace=False)
    patch_mask = np.zeros(total_patches, dtype=np.float32)
    patch_mask[selected] = 1.0
    patch_mask = patch_mask.reshape(grid_h, grid_w)
    return np.repeat(np.repeat(patch_mask, patch_size, axis=0), patch_size, axis=1)


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).contiguous()


def plot_image(axis: Any, image: np.ndarray, title: str) -> None:
    clipped = np.clip(image, 0.0, 1.0)
    if clipped.ndim == 2:
        axis.imshow(clipped, cmap="Blues", vmin=0.0, vmax=1.0)
    else:
        axis.imshow(clipped)
    axis.set_title(title, fontsize=11)
    axis.axis("off")


class RotationDataset(Dataset):
    def __init__(self, images: np.ndarray, indices: np.ndarray, noise_std: float = 0.0) -> None:
        self.images = images
        self.indices = indices
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.indices) * 4

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_index = self.indices[index // 4]
        rotation_label = index % 4
        image = rotate_image(self.images[image_index], rotation_label)
        if self.noise_std > 0:
            image = add_noise(image, self.noise_std)
        tensor = image_to_tensor(image)
        label = torch.tensor(rotation_label, dtype=torch.long)
        return tensor, label


class MaskedImageDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        indices: np.ndarray,
        mask_ratio: float,
        patch_size: int,
        base_seed: int,
        deterministic_masks: bool,
    ) -> None:
        self.images = images
        self.indices = indices
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.base_seed = base_seed
        self.deterministic_masks = deterministic_masks

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_index = int(self.indices[index])
        image = self.images[image_index]
        seed = self.base_seed + image_index if self.deterministic_masks else None
        mask = make_patch_mask(IMAGE_SIZE, self.patch_size, self.mask_ratio, seed=seed)
        masked = image * (1.0 - mask[..., None])
        return (
            image_to_tensor(masked),
            image_to_tensor(image),
            torch.tensor(mask, dtype=torch.float32).unsqueeze(0),
        )


class RotationNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class TinyMAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, IMAGE_CHANNELS, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def masked_reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    squared_error = (prediction - target) ** 2
    masked_error = squared_error * mask
    return masked_error.sum() / mask.sum().clamp_min(1.0)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_rotation(model: RotationNet, image: np.ndarray, device: torch.device) -> dict[str, Any]:
    tensor = image_to_tensor(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    predicted = int(np.argmax(probabilities))
    return {
        "probabilities": probabilities,
        "predicted_label": predicted,
        "predicted_text": ROTATION_LABELS[predicted],
    }


def reconstruct_image(model: TinyMAE, masked_image: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = image_to_tensor(masked_image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        prediction = model(tensor)[0].permute(1, 2, 0).cpu().numpy()
    return prediction


def collect_rotation_gallery(
    model: RotationNet,
    images: np.ndarray,
    val_indices: np.ndarray,
    device: torch.device,
    noise_std: float,
    gallery_size: int = 6,
) -> list[dict[str, Any]]:
    gallery: list[dict[str, Any]] = []
    for position, image_index in enumerate(val_indices[:gallery_size]):
        label = position % 4
        transformed = rotate_image(images[image_index], label)
        transformed = add_noise(transformed, noise_std, seed=position + 13)
        prediction = predict_rotation(model, transformed, device)
        gallery.append(
            {
                "image": transformed,
                "truth": ROTATION_LABELS[label],
                "prediction": prediction["predicted_text"],
            }
        )
    return gallery


def collect_mae_gallery(
    model: TinyMAE,
    images: np.ndarray,
    val_indices: np.ndarray,
    device: torch.device,
    mask_ratio: float,
    patch_size: int,
    gallery_size: int = 6,
) -> list[dict[str, Any]]:
    gallery: list[dict[str, Any]] = []
    for position, image_index in enumerate(val_indices[:gallery_size]):
        source = images[image_index]
        mask = make_patch_mask(IMAGE_SIZE, patch_size, mask_ratio, seed=100 + position)
        masked = source * (1.0 - mask[..., None])
        prediction = reconstruct_image(model, masked, device)
        gallery.append(
            {
                "original": source,
                "masked": masked,
                "prediction": prediction,
            }
        )
    return gallery


def train_rotation_experiment(config: RotationConfig) -> dict[str, Any]:
    set_seed(config.seed)
    images, labels = load_dataset()
    train_indices, val_indices = build_split_indices(len(images), config.subset_size, config.seed)
    train_dataset = RotationDataset(images, train_indices, noise_std=config.noise_std)
    val_dataset = RotationDataset(images, val_indices, noise_std=0.0)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    device = get_device()
    model = RotationNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    sample_index = config.sample_index % len(images)
    sample_original = images[sample_index]
    sample_original_label = CLASS_NAME_MAP[int(labels[sample_index])]
    sample_input = rotate_image(sample_original, config.sample_rotation)
    sample_input = add_noise(sample_input, config.noise_std, seed=config.seed + 1)
    sample_before = predict_rotation(model, sample_input, device)

    start_time = time.perf_counter()
    for _ in range(config.epochs):
        model.train()
        batch_losses = []
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                logits = model(inputs)
                val_loss = F.cross_entropy(logits, labels)
                val_losses.append(float(val_loss.item()))
                predictions = logits.argmax(dim=1)
                correct += int((predictions == labels).sum().item())
                total += int(labels.numel())

        history["train_loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(float(np.mean(val_losses)))
        history["val_acc"].append(correct / max(total, 1))

    elapsed = time.perf_counter() - start_time
    sample_after = predict_rotation(model, sample_input, device)
    gallery = collect_rotation_gallery(model, images, val_indices, device, config.noise_std)
    return {
        "task": "rotation",
        "config": config,
        "history": history,
        "sample_original": sample_original,
        "sample_original_label": sample_original_label,
        "sample_input": sample_input,
        "sample_before": sample_before,
        "sample_after": sample_after,
        "gallery": gallery,
        "final_metric": history["val_acc"][-1],
        "best_metric": max(history["val_acc"]),
        "elapsed": elapsed,
        "device": str(device),
    }


def train_mae_experiment(config: MAEConfig) -> dict[str, Any]:
    set_seed(config.seed)
    images, labels = load_dataset()
    train_indices, val_indices = build_split_indices(len(images), config.subset_size, config.seed)
    train_dataset = MaskedImageDataset(
        images,
        train_indices,
        mask_ratio=config.mask_ratio,
        patch_size=config.patch_size,
        base_seed=config.seed,
        deterministic_masks=False,
    )
    val_dataset = MaskedImageDataset(
        images,
        val_indices,
        mask_ratio=config.mask_ratio,
        patch_size=config.patch_size,
        base_seed=config.seed + 999,
        deterministic_masks=True,
    )
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    device = get_device()
    model = TinyMAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = {"train_loss": [], "val_loss": []}

    sample_index = config.sample_index % len(images)
    sample_original = images[sample_index]
    sample_original_label = CLASS_NAME_MAP[int(labels[sample_index])]
    sample_mask = make_patch_mask(IMAGE_SIZE, config.patch_size, config.mask_ratio, seed=config.seed + 7)
    sample_input = sample_original * (1.0 - sample_mask[..., None])
    sample_before = reconstruct_image(model, sample_input, device)

    start_time = time.perf_counter()
    for _ in range(config.epochs):
        model.train()
        batch_losses = []
        for masked, targets, masks in train_loader:
            masked = masked.to(device)
            targets = targets.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            predictions = model(masked)
            loss = masked_reconstruction_loss(predictions, targets, masks)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for masked, targets, masks in val_loader:
                masked = masked.to(device)
                targets = targets.to(device)
                masks = masks.to(device)
                predictions = model(masked)
                val_loss = masked_reconstruction_loss(predictions, targets, masks)
                val_losses.append(float(val_loss.item()))

        history["train_loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(float(np.mean(val_losses)))

    elapsed = time.perf_counter() - start_time
    sample_after = reconstruct_image(model, sample_input, device)
    gallery = collect_mae_gallery(model, images, val_indices, device, config.mask_ratio, config.patch_size)
    return {
        "task": "mae",
        "config": config,
        "history": history,
        "sample_original": sample_original,
        "sample_original_label": sample_original_label,
        "sample_input": sample_input,
        "sample_before": sample_before,
        "sample_after": sample_after,
        "sample_mask": sample_mask,
        "gallery": gallery,
        "final_metric": history["val_loss"][-1],
        "best_metric": min(history["val_loss"]),
        "elapsed": elapsed,
        "device": str(device),
    }


def image_panel_figure(items: list[tuple[str, np.ndarray]]) -> plt.Figure:
    figure, axes = plt.subplots(1, len(items), figsize=(4 * len(items), 3.4))
    if len(items) == 1:
        axes = [axes]
    for axis, (title, image) in zip(axes, items):
        plot_image(axis, image, title)
    figure.tight_layout()
    return figure


def history_figure(
    primary: dict[str, Any],
    secondary: dict[str, Any] | None,
    metric_name: str,
    title: str,
) -> plt.Figure:
    figure, ax1 = plt.subplots(figsize=(8, 4))
    epochs = np.arange(1, len(primary["history"]["train_loss"]) + 1)
    ax1.plot(epochs, primary["history"]["train_loss"], color="#0d47a1", linewidth=2, label="训练损失")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("训练损失", color="#0d47a1")
    ax1.tick_params(axis="y", labelcolor="#0d47a1")
    ax1.grid(alpha=0.25, linestyle="--")

    ax2 = ax1.twinx()
    ax2.plot(epochs, primary["history"][metric_name], color="#42a5f5", linewidth=2, label="主设置指标")
    if secondary is not None:
        ax2.plot(
            epochs,
            secondary["history"][metric_name],
            color="#90caf9",
            linewidth=2,
            linestyle="--",
            label="对比设置指标",
        )
    ax2.set_ylabel(title, color="#1565c0")
    ax2.tick_params(axis="y", labelcolor="#1565c0")
    figure.suptitle(title, fontsize=13)
    figure.tight_layout()
    return figure


def mae_history_figure(primary: dict[str, Any], secondary: dict[str, Any] | None) -> plt.Figure:
    figure, ax = plt.subplots(figsize=(8, 4))
    epochs = np.arange(1, len(primary["history"]["train_loss"]) + 1)
    ax.plot(epochs, primary["history"]["train_loss"], color="#0d47a1", linewidth=2, label="主设置训练损失")
    ax.plot(epochs, primary["history"]["val_loss"], color="#42a5f5", linewidth=2, label="主设置验证损失")
    if secondary is not None:
        ax.plot(
            epochs,
            secondary["history"]["val_loss"],
            color="#90caf9",
            linewidth=2,
            linestyle="--",
            label="对比设置验证损失",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked MSE")
    ax.set_title("MAE 遮挡重建损失变化")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False)
    figure.tight_layout()
    return figure


def probability_figure(before: dict[str, Any], after: dict[str, Any]) -> plt.Figure:
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    positions = np.arange(len(ROTATION_LABELS))
    for axis, title, result, color in [
        (axes[0], "训练前预测", before, "#90caf9"),
        (axes[1], "训练后预测", after, "#1565c0"),
    ]:
        axis.bar(positions, result["probabilities"], color=color)
        axis.set_title(title)
        axis.set_xticks(positions, ROTATION_LABELS)
        axis.set_ylim(0.0, 1.0)
        axis.grid(axis="y", alpha=0.2, linestyle="--")
    figure.tight_layout()
    return figure


def gallery_figure_rotation(gallery: list[dict[str, Any]]) -> plt.Figure:
    columns = 3
    rows = math.ceil(len(gallery) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(10, 3.3 * rows))
    axes = np.array(axes).reshape(rows, columns)
    for axis in axes.flatten():
        axis.axis("off")
    for axis, item in zip(axes.flatten(), gallery):
        plot_image(axis, item["image"], f"真值: {item['truth']} | 预测: {item['prediction']}")
    figure.tight_layout()
    return figure


def gallery_figure_mae(gallery: list[dict[str, Any]]) -> plt.Figure:
    figure, axes = plt.subplots(len(gallery), 3, figsize=(9, 2.7 * len(gallery)))
    if len(gallery) == 1:
        axes = np.array([axes])
    for row_axes, item in zip(axes, gallery):
        for axis, title, image in [
            (row_axes[0], "原图", item["original"]),
            (row_axes[1], "遮挡输入", item["masked"]),
            (row_axes[2], "重建输出", item["prediction"]),
        ]:
            plot_image(axis, image, title)
    figure.tight_layout()
    return figure


def dataset_gallery_figure(
    images: np.ndarray,
    labels: np.ndarray,
    start_index: int,
    sample_count: int = 12,
) -> plt.Figure:
    columns = 4
    rows = math.ceil(sample_count / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(10, 2.5 * rows))
    axes = np.array(axes).reshape(rows, columns)
    for axis in axes.flatten():
        axis.axis("off")

    end_index = min(len(images), start_index + sample_count)
    selected_images = images[start_index:end_index]
    selected_labels = labels[start_index:end_index]
    for offset, (axis, image, label) in enumerate(zip(axes.flatten(), selected_images, selected_labels)):
        plot_image(axis, image, f"{CLASS_NAME_MAP[int(label)]} | 样本 {start_index + offset}")

    figure.tight_layout()
    return figure


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f7fbff 0%, #eaf4ff 100%);
            color: #0d2b4d;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #d9ecff 0%, #f8fcff 100%);
            border-right: 1px solid rgba(21, 101, 192, 0.18);
        }
        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid rgba(66, 165, 245, 0.25);
            border-radius: 14px;
            padding: 12px 14px;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3 {
            color: #0d47a1;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_overview(images: np.ndarray, labels: np.ndarray) -> None:
    st.subheader("内置实验数据集")
    st.write(
        "当前网页内置使用 `CIFAR-10` 中的 `cat / dog` 子集作为猫狗数据集。"
        "这些彩色图片会直接作为后续“图像变换类自监督学习”和“MAE 遮挡重建”两个实验的训练输入。"
        "也就是说，左侧后面两个训练模块默认就是基于这里的猫狗图片来完成实验。"
    )

    info_columns = st.columns(4)
    info_columns[0].metric("样本总数", f"{len(images)}")
    info_columns[1].metric("图像尺寸", "32 × 32")
    info_columns[2].metric("通道数", "3")
    info_columns[3].metric("实验用途", "旋转预测 + MAE")

    preview_columns = st.columns([1.1, 1.2])
    with preview_columns[0]:
        sample_index = st.slider("查看单张样本索引", min_value=0, max_value=len(images) - 1, value=8, step=1)
        st.pyplot(
            image_panel_figure(
                [
                    (f"当前样本：{CLASS_NAME_MAP[int(labels[sample_index])]}", images[sample_index]),
                ]
            ),
            clear_figure=True,
        )
    with preview_columns[1]:
        start_index = st.slider("数据集画廊起始索引", min_value=0, max_value=max(0, len(images) - 12), value=0, step=4)
        st.pyplot(dataset_gallery_figure(images, labels, start_index=start_index, sample_count=12), clear_figure=True)

    st.markdown("### 数据集如何支撑后续功能")
    demo_image = images[sample_index]
    rotation_preview = rotate_image(demo_image, 1)
    mask_preview = make_patch_mask(IMAGE_SIZE, patch_size=2, mask_ratio=0.5, seed=42)
    masked_preview = demo_image * (1.0 - mask_preview[..., None])
    st.pyplot(
        image_panel_figure(
            [
                ("原始猫狗样本", demo_image),
                ("旋转预测输入示例", rotation_preview),
                ("MAE 遮挡输入示例", masked_preview),
            ]
        ),
        clear_figure=True,
    )
    st.caption(
        "上面这组预览说明：同一批猫狗图片既可以生成旋转标签做自监督分类，也可以做遮挡重建输入，"
        "因此它能够直接支撑本网页中的 4 个实验功能。"
    )


def render_visualization_overview(results: dict[str, Any]) -> None:
    st.subheader("可视化结果展示")
    st.write(
        "这里集中展示输入图像、变换或遮挡后的图像、模型输出结果，以及训练过程中的 loss 或准确率变化。"
    )

    has_rotation = "rotation" in results
    has_mae = "mae" in results
    if not has_rotation and not has_mae:
        st.info("请先在左侧前两个实验页面完成训练，这里会自动汇总可视化结果。")
        return

    if has_rotation:
        rotation = results["rotation"]["primary"]
        st.markdown("### 旋转预测可视化")
        st.pyplot(
            image_panel_figure(
                [
                    (f"原图：{rotation['sample_original_label']}", rotation["sample_original"]),
                    ("旋转/增强后输入", rotation["sample_input"]),
                ]
            ),
            clear_figure=True,
        )
        st.pyplot(probability_figure(rotation["sample_before"], rotation["sample_after"]), clear_figure=True)
        st.pyplot(
            history_figure(rotation, None, metric_name="val_acc", title="旋转预测验证准确率变化"),
            clear_figure=True,
        )

    if has_mae:
        mae = results["mae"]["primary"]
        st.markdown("### MAE 重建可视化")
        st.pyplot(
            image_panel_figure(
                [
                    (f"原图：{mae['sample_original_label']}", mae["sample_original"]),
                    ("遮挡输入", mae["sample_input"]),
                    ("训练后重建", mae["sample_after"]),
                ]
            ),
            clear_figure=True,
        )
        st.pyplot(mae_history_figure(mae, None), clear_figure=True)


def render_compare_overview(results: dict[str, Any]) -> None:
    st.subheader("效果对比")
    st.write(
        "这里汇总展示两类实验在不同设置下的效果，用于完成课程要求中的“简单对比两种设置的效果”。"
    )

    has_rotation = "rotation" in results
    has_mae = "mae" in results
    if not has_rotation and not has_mae:
        st.info("请先在左侧进入“图像变换类自监督学习”或“MAE遮挡重建”页面完成训练，这里会自动汇总对比结果。")
        return

    if has_rotation:
        rotation = results["rotation"]
        primary = rotation["primary"]
        secondary = rotation["secondary"]
        st.markdown("### 旋转预测对比")
        metric_columns = st.columns(3)
        metric_columns[0].metric("主设置准确率", f"{primary['final_metric'] * 100:.1f}%")
        metric_columns[1].metric(
            "对比设置准确率",
            f"{secondary['final_metric'] * 100:.1f}%" if secondary is not None else "未开启",
        )
        metric_columns[2].metric("训练前后预测", f"{primary['sample_before']['predicted_text']} → {primary['sample_after']['predicted_text']}")
        if secondary is not None:
            st.caption(
                f"旋转预测对比设置：主设置噪声强度 {primary['config'].noise_std:.2f}，"
                f"对比设置噪声强度 {secondary['config'].noise_std:.2f}。"
            )
        st.pyplot(
            history_figure(primary, secondary, metric_name="val_acc", title="旋转预测验证准确率变化"),
            clear_figure=True,
        )
        st.pyplot(
            image_panel_figure(
                [
                    (f"原图：{primary['sample_original_label']}", primary["sample_original"]),
                    ("旋转输入", primary["sample_input"]),
                ]
            ),
            clear_figure=True,
        )

    if has_mae:
        mae = results["mae"]
        primary = mae["primary"]
        secondary = mae["secondary"]
        st.markdown("### MAE 重建对比")
        metric_columns = st.columns(3)
        metric_columns[0].metric("主设置验证损失", f"{primary['final_metric']:.4f}")
        metric_columns[1].metric(
            "对比设置验证损失",
            f"{secondary['final_metric']:.4f}" if secondary is not None else "未开启",
        )
        metric_columns[2].metric("训练前后效果", "重建前后对比")
        if secondary is not None:
            st.caption(
                f"MAE 对比设置：主设置遮挡比例 {primary['config'].mask_ratio:.2f}，"
                f"对比设置遮挡比例 {secondary['config'].mask_ratio:.2f}。"
            )
        st.pyplot(mae_history_figure(primary, secondary), clear_figure=True)
        st.pyplot(
            image_panel_figure(
                [
                    (f"原图：{primary['sample_original_label']}", primary["sample_original"]),
                    ("遮挡输入", primary["sample_input"]),
                    ("重建输出", primary["sample_after"]),
                ]
            ),
            clear_figure=True,
        )


def render_rotation_results(primary: dict[str, Any], secondary: dict[str, Any] | None) -> None:
    st.subheader("旋转预测结果")
    metric_columns = st.columns(4)
    metric_columns[0].metric("最终验证准确率", f"{primary['final_metric'] * 100:.1f}%")
    metric_columns[1].metric("最佳验证准确率", f"{primary['best_metric'] * 100:.1f}%")
    metric_columns[2].metric("训练耗时", f"{primary['elapsed']:.1f}s")
    metric_columns[3].metric("运行设备", primary["device"])

    st.pyplot(
        image_panel_figure(
            [
                (f"原图：{primary['sample_original_label']}", primary["sample_original"]),
                ("旋转/增强后输入", primary["sample_input"]),
            ]
        ),
        clear_figure=True,
    )
    st.pyplot(probability_figure(primary["sample_before"], primary["sample_after"]), clear_figure=True)
    st.caption(
        f"当前样例是一张{primary['sample_original_label']}图像，训练后角度预测为 "
        f"{primary['sample_after']['predicted_text']}，真实角度为 {ROTATION_LABELS[primary['config'].sample_rotation]}。"
    )

    st.pyplot(
        history_figure(primary, secondary, metric_name="val_acc", title="旋转预测验证准确率变化"),
        clear_figure=True,
    )

    if secondary is not None:
        compare_columns = st.columns(2)
        compare_columns[0].metric("主设置噪声强度", f"{primary['config'].noise_std:.2f}")
        compare_columns[1].metric("对比设置噪声强度", f"{secondary['config'].noise_std:.2f}")
        st.caption(
            f"主设置最终准确率 {primary['final_metric'] * 100:.1f}% ，"
            f"对比设置最终准确率 {secondary['final_metric'] * 100:.1f}% 。"
        )
        compare_view = st.columns(2)
        with compare_view[0]:
            st.write("主设置样例输出")
            st.pyplot(
                image_panel_figure(
                    [
                        ("输入", primary["sample_input"]),
                        (f"参考原图：{primary['sample_original_label']}", primary["sample_original"]),
                    ]
                ),
                clear_figure=True,
            )
            st.caption(f"预测角度：{primary['sample_after']['predicted_text']}")
        with compare_view[1]:
            st.write("对比设置样例输出")
            st.pyplot(
                image_panel_figure(
                    [
                        ("输入", secondary["sample_input"]),
                        (f"参考原图：{secondary['sample_original_label']}", secondary["sample_original"]),
                    ]
                ),
                clear_figure=True,
            )
            st.caption(f"预测角度：{secondary['sample_after']['predicted_text']}")

    st.subheader("验证集样例")
    st.pyplot(gallery_figure_rotation(primary["gallery"]), clear_figure=True)


def render_mae_results(primary: dict[str, Any], secondary: dict[str, Any] | None) -> None:
    st.subheader("MAE 遮挡重建结果")
    metric_columns = st.columns(4)
    metric_columns[0].metric("最终验证损失", f"{primary['final_metric']:.4f}")
    metric_columns[1].metric("最佳验证损失", f"{primary['best_metric']:.4f}")
    metric_columns[2].metric("训练耗时", f"{primary['elapsed']:.1f}s")
    metric_columns[3].metric("运行设备", primary["device"])

    st.pyplot(
        image_panel_figure(
            [
                (f"原图：{primary['sample_original_label']}", primary["sample_original"]),
                ("遮挡输入", primary["sample_input"]),
                ("训练前重建", primary["sample_before"]),
                ("训练后重建", primary["sample_after"]),
            ]
        ),
        clear_figure=True,
    )

    st.pyplot(mae_history_figure(primary, secondary), clear_figure=True)

    if secondary is not None:
        compare_columns = st.columns(2)
        compare_columns[0].metric("主设置遮挡比例", f"{primary['config'].mask_ratio:.2f}")
        compare_columns[1].metric("对比设置遮挡比例", f"{secondary['config'].mask_ratio:.2f}")
        st.caption(
            f"主设置最终验证损失 {primary['final_metric']:.4f} ，"
            f"对比设置最终验证损失 {secondary['final_metric']:.4f} 。"
        )
        compare_view = st.columns(2)
        with compare_view[0]:
            st.write("主设置重建")
            st.pyplot(
                image_panel_figure(
                    [
                        ("遮挡输入", primary["sample_input"]),
                        ("训练后重建", primary["sample_after"]),
                    ]
                ),
                clear_figure=True,
            )
        with compare_view[1]:
            st.write("对比设置重建")
            st.pyplot(
                image_panel_figure(
                    [
                        ("遮挡输入", secondary["sample_input"]),
                        ("训练后重建", secondary["sample_after"]),
                    ]
                ),
                clear_figure=True,
            )

    st.subheader("验证集重建样例")
    st.pyplot(gallery_figure_mae(primary["gallery"]), clear_figure=True)


def main() -> None:
    st.set_page_config(page_title="自监督学习演示平台", layout="wide")
    inject_css()
    st.title("图像自监督学习交互演示")
    st.write(
        "这个网页按课程要求组织为 4 个功能模块：图像变换类自监督学习示例、MAE 简化示例、可视化结果展示、效果对比。"
        "实验图片默认来自 `CIFAR-10` 的 `cat / dog` 子集，首次运行时会自动下载数据。"
    )
    st.caption("面向在线部署时，建议先用默认参数体验；如果要展示更明显的效果，再逐步增大训练轮数或样本数量。")

    if "experiment_results" not in st.session_state:
        st.session_state["experiment_results"] = {}

    images, labels = load_dataset()
    sidebar = st.sidebar
    sidebar.title("功能侧边栏")
    sidebar.markdown(
        "### 四个功能\n"
        "1. 图像变换类自监督学习\n"
        "2. MAE 简化示例\n"
        "3. 可视化结果展示\n"
        "4. 效果对比"
    )
    page = sidebar.radio(
        "选择功能模块",
        ["1. 图像变换类自监督学习", "2. MAE 简化示例", "3. 可视化结果展示", "4. 效果对比"],
        index=0,
    )

    if page == "3. 可视化结果展示":
        render_visualization_overview(st.session_state["experiment_results"])
        return

    if page == "4. 效果对比":
        render_compare_overview(st.session_state["experiment_results"])
        return

    sidebar.markdown("### 通用训练参数")
    if sidebar.button("清空当前结果", use_container_width=True):
        st.session_state["experiment_results"] = {}
        st.rerun()

    compare_mode = sidebar.checkbox("启用双设置对比", value=False)
    epochs = sidebar.slider("训练轮数", min_value=3, max_value=15, value=4, step=1)
    batch_size = sidebar.select_slider("Batch Size", options=[16, 32, 64, 128], value=64)
    learning_rate = sidebar.select_slider("学习率", options=[1e-4, 5e-4, 1e-3, 2e-3], value=1e-3)
    subset_size = sidebar.slider("训练样本数量", min_value=200, max_value=len(images), value=600, step=100)
    sample_index = sidebar.slider("展示样本索引", min_value=0, max_value=len(images) - 1, value=8, step=1)

    if page == "1. 图像变换类自监督学习":
        with st.expander("实验数据集说明", expanded=True):
            render_dataset_overview(images, labels)
        sidebar.markdown("### 旋转预测设置")
        sample_rotation = sidebar.select_slider(
            "展示图像旋转角度",
            options=[0, 1, 2, 3],
            value=1,
            format_func=lambda x: ROTATION_LABELS[x],
        )
        primary_noise = sidebar.select_slider("主设置噪声强度", options=[0.0, 0.05, 0.10, 0.15], value=0.05)
        secondary_noise = None
        if compare_mode:
            secondary_noise = sidebar.select_slider("对比设置噪声强度", options=[0.0, 0.05, 0.10, 0.15], value=0.15)

        if sidebar.button("开始训练旋转预测模型", use_container_width=True):
            primary_config = RotationConfig(
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                subset_size=subset_size,
                noise_std=primary_noise,
                sample_index=sample_index,
                sample_rotation=sample_rotation,
            )
            secondary_config = None
            if compare_mode:
                secondary_config = RotationConfig(
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    subset_size=subset_size,
                    noise_std=secondary_noise if secondary_noise is not None else primary_noise,
                    sample_index=sample_index,
                    sample_rotation=sample_rotation,
                )
            with st.spinner("正在训练旋转预测模型..."):
                primary_result = train_rotation_experiment(primary_config)
                secondary_result = train_rotation_experiment(secondary_config) if secondary_config else None
            st.session_state["experiment_results"]["rotation"] = {
                "primary": primary_result,
                "secondary": secondary_result,
            }

        results = st.session_state["experiment_results"].get("rotation")
        if results is not None:
            render_rotation_results(results["primary"], results["secondary"])
        else:
            st.info("点击左侧按钮后会在这里展示旋转预测的训练结果、可视化样例和准确率变化。")
        return

    with st.expander("实验数据集说明", expanded=True):
        render_dataset_overview(images, labels)
    sidebar.markdown("### MAE 设置")
    primary_mask = sidebar.slider("主设置遮挡比例", min_value=0.20, max_value=0.80, value=0.50, step=0.05)
    patch_size = sidebar.select_slider("遮挡块大小", options=[1, 2, 4], value=2)
    secondary_mask = None
    if compare_mode:
        secondary_mask = sidebar.slider("对比设置遮挡比例", min_value=0.20, max_value=0.80, value=0.70, step=0.05)

    if sidebar.button("开始训练 MAE 模型", use_container_width=True):
        primary_config = MAEConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            subset_size=subset_size,
            mask_ratio=primary_mask,
            patch_size=patch_size,
            sample_index=sample_index,
        )
        secondary_config = None
        if compare_mode:
            secondary_config = MAEConfig(
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                subset_size=subset_size,
                mask_ratio=secondary_mask if secondary_mask is not None else primary_mask,
                patch_size=patch_size,
                sample_index=sample_index,
            )
        with st.spinner("正在训练 MAE 遮挡重建模型..."):
            primary_result = train_mae_experiment(primary_config)
            secondary_result = train_mae_experiment(secondary_config) if secondary_config else None
        st.session_state["experiment_results"]["mae"] = {
            "primary": primary_result,
            "secondary": secondary_result,
        }

    results = st.session_state["experiment_results"].get("mae")
    if results is not None:
        render_mae_results(results["primary"], results["secondary"])
    else:
        st.info("点击左侧按钮后会在这里展示 MAE 遮挡重建的训练结果、前后对比和损失变化。")


if __name__ == "__main__":
    main()
