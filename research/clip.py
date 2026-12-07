"""Frozen CLIP projection features with per-image, content-addressed caching."""
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile

import numpy as np

CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def clip_features(image_root, names, cache_dir, *, batch_size=32, device=None,
                  model_id=CLIP_ID, revision=CLIP_REVISION):
    """Return {relative image path: normalized float32 feature} for unique names."""
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel, __version__

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Pin a model commit SHA for reproducible caching")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = json.dumps([model_id, revision, __version__, Image.__version__,
                         str(torch.__version__), device.type,
                         "RGB slow processor normalized projection float32 v1"])
    directory = Path(cache_dir) / sha256(config.encode()).hexdigest()[:24]
    directory.mkdir(parents=True, exist_ok=True)
    features, pending, aliases = {}, {}, {}
    for name in sorted(set(names)):
        image_path = Path(image_root) / name
        key = sha256(image_path.read_bytes()).hexdigest()
        cached_path = directory / f"{key}.npy"
        aliases.setdefault(key, []).append(name)
        if cached_path.is_file():
            features[key] = np.load(cached_path, allow_pickle=False)
        else:
            pending[key] = image_path

    if pending:
        processor = CLIPImageProcessor.from_pretrained(model_id, revision=revision)
        model = CLIPModel.from_pretrained(model_id, revision=revision).to(device).eval()
        entries = list(pending.items())
        for start in range(0, len(entries), batch_size):
            batch = entries[start:start + batch_size]
            images = []
            for _, path in batch:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.inference_mode():
                projected = model.get_image_features(**inputs)
                vectors = torch.nn.functional.normalize(projected.float(), dim=-1).cpu().numpy()
            for (key, _), vector in zip(batch, vectors):
                features[key] = vector
                # Readers see a complete file, including during concurrent runs.
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
                    temporary = Path(handle.name)
                    try:
                        np.save(handle, vector, allow_pickle=False)
                        handle.close()
                        os.replace(temporary, directory / f"{key}.npy")
                    finally:
                        temporary.unlink(missing_ok=True)
    return {name: features[key] for key, paths in aliases.items() for name in paths}
