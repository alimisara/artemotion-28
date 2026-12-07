"""Frozen AfroXLMR and SigLIP 2 with trainable gated residual heads."""
import argparse
from itertools import chain
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from research.data import load_phase
from research.runtime import run_manifest, save_manifest, set_seed
from .evaluate import LABELS, TARGET, frames, save_evaluation, save_phase

TEXT_MODEL = "Davlan/afro-xlmr-base"
TEXT_REVISION = "25f27299c247a6b73a767bd82d12444138b19337"
MAX_LENGTH = 96


class GatedHeads(nn.Module):
    def __init__(self, text_dim, image_dim, width=192):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width), nn.GELU())
        self.classifier = nn.Linear(width, len(LABELS))
        self.visual = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, width), nn.GELU())
        self.residual = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(),
                                      nn.Dropout(0.1), nn.Linear(width, len(LABELS)))
        self.gate = nn.Sequential(nn.Linear(2 * width, 1), nn.Sigmoid())

    def forward(self, text, image=None):
        h = self.text(text)
        logits = self.classifier(h)
        if image is None:
            return logits
        z = self.visual(image)
        features = torch.cat((h, z, h * z), dim=1)
        gate = self.gate(torch.cat((h, z), dim=1))
        return logits + gate * self.residual(features)


def encode_text(captions, device, batch_size):
    from transformers import AutoModel, AutoTokenizer

    names = list(dict.fromkeys(captions))
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
    model = AutoModel.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, use_safetensors=True)
    model = model.to(device).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(names), batch_size):
            batch = names[start:start + batch_size]
            tokens = tokenizer(batch, max_length=MAX_LENGTH, truncation=True, padding=True,
                               return_tensors="pt").to(device)
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vectors.append(nn.functional.normalize(mean, dim=1).float().cpu().numpy())
    # Rebuild as ordinary CPU tensors outside inference mode.
    values = torch.from_numpy(np.concatenate(vectors))
    return pd.Index(names), values


def optimize(model, rows, features, parameters, device, epochs, batch_size, rate, seed,
             multimodal):
    if not epochs:
        return []
    text_index, text, image_index, images = features
    caption_ids = torch.from_numpy(text_index.get_indexer(rows["caption"]))
    image_ids = torch.from_numpy(image_index.get_indexer(rows["image"]))
    labels = torch.from_numpy(pd.Index(LABELS).get_indexer(rows["emotion"]))
    counts = torch.bincount(labels, minlength=len(LABELS)).float()
    weights = counts.clamp_min(1).rsqrt()
    weights = (weights / weights.mean()).to(device)
    optimizer = torch.optim.AdamW(parameters, lr=rate, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        running_loss = torch.zeros((), device=device)
        for ids in torch.randperm(len(labels), generator=rng).split(batch_size):
            t = text[caption_ids[ids]].to(device)
            v = images[image_ids[ids]].to(device) if multimodal else None
            optimizer.zero_grad(set_to_none=True)
            logits = model(t, v)
            loss = nn.functional.cross_entropy(logits, labels[ids].to(device), weight=weights)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * len(ids)
        history.append(running_loss.item() / len(labels))
    return history


def train_heads(train, features, device, *, batch_size, transfer_epochs, adapt_epochs, seed):
    _, text, _, images = features
    model = GatedHeads(text.shape[1], images.shape[1]).to(device).train()
    swahili = train.loc[train["language"].eq(TARGET)]
    text_params = list(chain(model.text.parameters(), model.classifier.parameters()))
    visual_params = list(chain(model.visual.parameters(), model.residual.parameters(),
                               model.gate.parameters()))
    history = []
    for modality, parameters, use_image in (("text", text_params, False),
                                            ("multimodal", visual_params, True)):
        for parameter in text_params:
            parameter.requires_grad_(not use_image)
        for stage, rows, epochs, rate in (
                ("transfer", train, transfer_epochs, 1e-3),
                ("swahili", swahili, adapt_epochs, 3e-4)):
            losses = optimize(model, rows, features, parameters, device, epochs, batch_size,
                              rate, seed, use_image)
            history.extend({"modality": modality, "stage": stage, "epoch": epoch, "loss": loss}
                           for epoch, loss in enumerate(losses, 1))
    return model.eval(), history


def predict_both(model, rows, features, device, batch_size):
    text_index, text, image_index, images = features
    # Compute each unique caption's text label once so repeated captions match
    # bit for bit, regardless of their images, positions, and batch padding.
    caption_ids = text_index.get_indexer(rows["caption"])
    unique_ids, inverse = np.unique(caption_ids, return_inverse=True)
    image_ids = image_index.get_indexer(rows["image"])
    text_predictions, multimodal_predictions = [], []
    with torch.inference_mode():
        for batch in np.array_split(unique_ids, max(1, (len(unique_ids) + batch_size - 1) // batch_size)):
            logits = model(text[batch].to(device))
            text_predictions.extend(logits.argmax(dim=1).cpu().tolist())
        for start in range(0, len(rows), batch_size):
            t = text[caption_ids[start:start + batch_size]].to(device)
            v = images[image_ids[start:start + batch_size]].to(device)
            multimodal_predictions.extend(model(t, v).argmax(dim=1).cpu().tolist())
    labels = np.asarray(LABELS)
    return labels[np.asarray(text_predictions)[inverse]], labels[multimodal_predictions]


def run(config):
    from research.siglip import SIGLIP_ID, SIGLIP_REVISION, siglip_features

    started = time.monotonic()
    root, directory = Path(config.root), Path(config.output)
    phase = load_phase(root, "st1", config.phase)
    train, real, decoy = frames(root, config.seed)
    if config.transfer_rows is not None:
        other = train.loc[~train["language"].eq(TARGET)]
        keep = other.sample(min(config.transfer_rows, len(other)), random_state=config.seed)
        train = pd.concat((train.loc[train["language"].eq(TARGET)], keep)).sort_index()
    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if (device.type == "cpu" and config.device is None) or (
            device.type == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError("Enable a Colab GPU or explicitly select --device cpu for a controlled run")
    set_seed(config.seed, torch_deterministic=device.type == "cuda")
    directory.mkdir(parents=True, exist_ok=False)
    image_names = set(chain(train["image"], real["image"], decoy["image"], phase["image"]))
    vision = siglip_features(root / "images", image_names, config.cache_dir,
                             batch_size=config.feature_batch, device=str(device))
    image_index = pd.Index(sorted(vision))
    images = torch.from_numpy(np.stack([vision[name] for name in image_index]).astype(np.float32))
    del vision
    text_index, text = encode_text(chain(train["caption"], real["caption"], phase["caption"]),
                                  device, config.feature_batch)
    features = (text_index, text, image_index, images)
    model, history = train_heads(train, features, device, batch_size=config.train_batch,
                                 transfer_epochs=config.transfer_epochs,
                                 adapt_epochs=config.adapt_epochs, seed=config.seed)
    torch.save({"state_dict": model.state_dict(), "text_dim": text.shape[1],
                "image_dim": images.shape[1], "labels": LABELS}, directory / "heads.pt")
    pd.DataFrame(history).to_csv(directory / "loss_history.csv", index=False)

    def predict(rows):
        return predict_both(model, rows, features, device, config.train_batch)

    predictions = {mode: (a, b) for mode, a, b in
                   zip(("text", "multimodal"), predict(real), predict(decoy))}
    scores = save_evaluation(directory, real, decoy["image"], predictions)
    save_manifest(directory / "metrics.json", scores)
    archive = save_phase(directory, root, config.phase, predict)
    manifest = run_manifest(root, seed=config.seed, inputs=(
        "annotations/artelingo28_train_val.csv", f"phase_inputs/{config.phase}/st1_test.csv"))
    manifest.update(configuration=vars(config), text_model=TEXT_MODEL, text_revision=TEXT_REVISION,
                    visual_model=SIGLIP_ID, visual_revision=SIGLIP_REVISION,
                    siglip_module_sha256=hashlib.sha256(
                        (root / "research/siglip.py").read_bytes()).hexdigest(),
                    max_length=MAX_LENGTH, runtime_device=str(device),
                    gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    train_rows=len(train), train_sw_rows=int(train["language"].eq(TARGET).sum()),
                    validation_rows=len(real), duration_seconds=time.monotonic() - started)
    save_manifest(directory / "manifest.json", manifest)
    print(json.dumps(scores, indent=2))
    print(f"Validated archive written to {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--phase", choices=("dev", "test"), default="dev")
    parser.add_argument("--device")
    parser.add_argument("--feature-batch", type=int, default=32)
    parser.add_argument("--train-batch", type=int, default=256)
    parser.add_argument("--transfer-rows", type=int, default=16000)
    parser.add_argument("--transfer-epochs", type=int, default=5)
    parser.add_argument("--adapt-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    config = parser.parse_args()
    if config.feature_batch < 1 or config.train_batch < 1 or config.transfer_rows < 0:
        parser.error("batch sizes must be positive and transfer rows must be nonnegative")
    if config.transfer_epochs < 1 or config.adapt_epochs < 0:
        parser.error("transfer epochs must be positive and adaptation epochs nonnegative")
    run(config)


if __name__ == "__main__":
    main()
