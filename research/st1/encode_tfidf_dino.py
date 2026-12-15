"""Encode the official Train/Dev images for the TF–IDF + DINOv2 ST1 recipe."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from research.data import load_annotations, load_phase, sentiment_groups

SOURCE_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHTS_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
SIZE = 168


def select_paintings(root: Path):
    """Recreate the 1,654-painting coverage of the December 15 feature bank."""
    annotations = load_annotations(root)
    groups = sentiment_groups(annotations, min_votes=5)
    dev = load_phase(root, "st2", "dev")
    keys = sorted(set(dev.painting) | set(groups.loc[groups.split.eq("train"), "painting"]))
    paths = annotations[["painting", "image_name"]].drop_duplicates().set_index("painting").image_name
    if not paths.index.is_unique:
        raise ValueError("Expected one image per painting key.")
    return keys, paths


def extract(root: Path, source: Path, weights: Path, output: Path, threads: int = 5):
    source, root = source.resolve(), root.resolve()
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if head != SOURCE_REVISION:
        raise ValueError(f"Expected DINOv2 source {SOURCE_REVISION}; observed {head}")
    with weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"Unexpected DINOv2 weights SHA-256: {digest}")
    sys.path.insert(0, str(source))
    import torch
    import torch.nn.functional as F
    from dinov2.hub.backbones import dinov2_vits14

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    keys, paths = select_paintings(root)
    encoder = dinov2_vits14(pretrained=False)
    encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    encoder.eval()
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]

    def load(key):
        with Image.open(root / "images" / paths.loc[key]) as image:
            boxed = ImageOps.pad(image.convert("RGB"), (SIZE, SIZE), method=Image.Resampling.BICUBIC,
                                 color=(124, 116, 104))
            return np.asarray(boxed, dtype=np.float32) / 255

    vectors = []
    for start in range(0, len(keys), 24):
        image_keys = keys[start : start + 24]
        pixels = (torch.from_numpy(np.stack([load(k) for k in image_keys])).permute(0, 3, 1, 2) - mean) / std
        with torch.inference_mode():
            pooled = F.normalize(encoder.forward_features(pixels)["x_norm_clstoken"], dim=1).numpy()
        if pooled.shape != (len(image_keys), 384) or not np.isfinite(pooled).all():
            raise ValueError("Invalid DINOv2 pooled feature matrix.")
        vectors.append(pooled)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        np.savez_compressed(handle, paintings=keys, features=np.concatenate(vectors))
    manifest = dict(model="dinov2_vits14", input_size=SIZE, letterbox=True,
                    weights_sha256=digest, source_revision=head, paintings=len(keys))
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source", type=Path, required=True, help="local Meta DINOv2 checkout at the pinned revision")
    parser.add_argument("--weights", type=Path, required=True, help="official ViT-S/14 weights")
    parser.add_argument("--out", type=Path, required=True, help="output NPZ path (keep off GitHub)")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    extract(args.root, args.source, args.weights, args.out, args.threads)


if __name__ == "__main__":
    main()
