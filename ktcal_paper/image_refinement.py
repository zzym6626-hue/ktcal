"""Offline image-conditioned correction. No labels enter these functions."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.ndimage import median_filter, gaussian_filter1d
from models.local_refinement import LocalCNNResidual, LocalHeatmapResidual


def load_refiner(path, architecture, device):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != 1 or checkpoint.get("architecture") != architecture:
        raise ValueError(f"Unexpected refinement checkpoint: {path}")
    constructor = {
        "local_heatmap_v1": LocalHeatmapResidual,
        "local_cnn_v1": LocalCNNResidual,
    }[architecture]
    model = constructor().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


def load_heatmap(path, device):
    return load_refiner(path, "local_heatmap_v1", device)


def load_cnn(path, device):
    return load_refiner(path, "local_cnn_v1", device)


def refine_coordinates(frames, predicted, model):
    if frames.ndim != 5 or tuple(frames.shape[2:]) != (2, 60, 80):
        raise ValueError("Expected [N,T,2,60,80] event frames")
    n, t = frames.shape[:2]
    if np.asarray(predicted).shape != (n, t, 2) or not np.isfinite(predicted).all():
        raise ValueError("Expected finite [N,T,2] pixel coordinates")
    flat = frames.reshape(-1, 2, 60, 80)
    coordinates = np.asarray(predicted).reshape(-1, 2)
    device = next(model.parameters()).device
    offsets = torch.arange(-16, 17, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
    base = torch.stack((xx, yy), -1)
    corrections = []
    for begin in range(0, len(coordinates), 512):
        ids = np.arange(begin, min(begin + 512, len(coordinates)))
        record, current = ids // t, ids % t
        # Neighbor frames stay inside their own input sequence.
        image = torch.cat(
            [
                flat[record * t + np.clip(current + delta, 0, t - 1)]
                for delta in (-1, 0, 1)
            ],
            dim=1,
        ).to(device, dtype=torch.float32)
        center = torch.from_numpy(coordinates[ids].astype(np.float32)).to(device)
        grid = base[None] + center[:, None, None]
        grid = grid / grid.new_tensor([79.0, 59.0]) * 2 - 1
        crop = nn.functional.grid_sample(
            image, grid, align_corners=True, padding_mode="zeros"
        )
        # Match the patch precision used when fitting the frozen refiners.
        crop = torch.log1p(crop.clamp_min(0)).half().float()
        corrections.append(model(crop).detach().cpu().numpy())
    return predicted + np.concatenate(corrections).reshape(predicted.shape)


def refine_tracker_output(
    frames, raw, heatmap, cnn, heatmap_weight=0.5, cnn_weight=0.25
):
    if (
        not np.isfinite([heatmap_weight, cnn_weight]).all()
        or min(heatmap_weight, cnn_weight) < 0
        or heatmap_weight + cnn_weight > 1
    ):
        raise ValueError(
            "Refinement weights must be nonnegative and sum to at most one"
        )
    heatmap_delta = refine_coordinates(frames, raw, heatmap) - raw
    cnn_delta = refine_coordinates(frames, raw, cnn) - raw
    return (
        raw + heatmap_weight * heatmap_delta + cnn_weight * cnn_delta,
        heatmap_delta,
        cnn_delta,
    )


def post_smooth(coordinates, median_window=15, sigma=2.0):
    if (
        median_window < 1
        or median_window % 2 != 1
        or not np.isfinite(sigma)
        or sigma <= 0
    ):
        raise ValueError("Expected an odd median window and positive Gaussian sigma")
    return gaussian_filter1d(
        median_filter(coordinates, size=(1, median_window, 1), mode="nearest"),
        sigma,
        axis=1,
        mode="nearest",
    )
