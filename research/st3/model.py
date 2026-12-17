"""ST3 fixed-feature models and the visual residual head."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F

TARGET_LANGUAGE = "Swahili"


def pixel_features(image_root, names):
    """Small CPU control based only on visible color and spatial composition."""
    features = {}
    for name in sorted(set(names)):
        with Image.open(Path(image_root) / name) as source:
            rgb = np.asarray(source.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR))
        color = rgb.astype(np.float32) / 255
        lightness = color @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        regions = lightness.reshape(4, 8, 4, 8).mean(axis=(1, 3)).ravel()
        histogram = np.concatenate([
            np.bincount((rgb[:, :, channel] // 32).ravel(), minlength=8) / 1024
            for channel in range(3)
        ])
        gradients = [np.abs(np.diff(lightness, axis=axis)).mean() for axis in (0, 1)]
        features[name] = np.array([
            *color.mean(axis=(0, 1)), *color.std(axis=(0, 1)), *histogram,
            *regions, *gradients,
        ], dtype=np.float32)
    return features


def language_matrix(features, language, vocabulary_size):
    """Sparse equivalent of the organizer CLIP logistic design matrix."""
    valid = language < vocabulary_size
    row = np.flatnonzero(valid)
    one_hot = sparse.csr_matrix((np.ones(len(row)), (row, language[valid])),
                                shape=(len(features), vocabulary_size))
    n_features = features.shape[1]
    interactions = sparse.csr_matrix(
        (features[valid].ravel(), (
            np.repeat(row, n_features),
            (language[valid, None] * n_features + np.arange(n_features)).ravel(),
        )),
        shape=(len(features), vocabulary_size * n_features),
    )
    return sparse.hstack((sparse.csr_matrix(features), one_hot, interactions), format="csr")


def fit_logistic(features, language, k, n, vocabulary_size, seed):
    design = language_matrix(features, language, vocabulary_size)
    model = LogisticRegression(C=0.3, max_iter=3000, random_state=seed)
    model.fit(sparse.vstack((design, design), format="csr"),
              np.repeat([1, 0], len(language)), sample_weight=np.r_[k, n - k])
    return model


class ResidualHead(nn.Module):
    def __init__(self, n_features, priors, width, dropout):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(n_features, width), nn.LayerNorm(width),
                                   nn.GELU(), nn.Dropout(dropout))
        self.shared = nn.Linear(width, 1, bias=False)
        self.interaction = nn.Embedding(len(priors), width, padding_idx=len(priors) - 1)
        nn.init.zeros_(self.interaction.weight)
        self.language = nn.Embedding.from_pretrained(
            torch.tensor(logit(priors), dtype=torch.float32).unsqueeze(1), freeze=False
        )
        self.scale = width ** -0.5

    def forward(self, features, language):
        hidden = self.image(features)
        shared = self.shared(hidden).squeeze(1)
        interaction = (hidden * self.interaction(language)).sum(dim=1) * self.scale
        return self.language(language).squeeze(1) + shared + interaction


def fit_residual(features, language, k, n, priors, *, device, seed, epochs,
                 batch_size, width, dropout, lr, weight_decay, swahili_index, swahili_weight):
    """Fit a small head to positive/negative vote counts with fixed epochs."""
    model = ResidualHead(features.shape[1], priors, width, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    x, l, k, n = (torch.as_tensor(array, device=device) for array in (features, language, k, n))
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for cpu_indices in torch.randperm(len(l), generator=generator).split(batch_size):
            indices = cpu_indices.to(device)
            logits = model(x[indices], l[indices])
            positive, total = k[indices], n[indices]
            lang_weights = torch.where(l[indices] == swahili_index, swahili_weight, 1.0)
            group_loss = (positive * F.softplus(-logits)
                          + (total - positive) * F.softplus(logits))
            loss = (lang_weights * group_loss).sum() / (lang_weights * total).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()
