"""Frozen CLIP projection features with per-image, content-addressed caching."""
from ._vision_cache import cached_vision_features

CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def _load_clip(model_id, revision, device):
    from transformers import CLIPImageProcessor, CLIPModel

    processor = CLIPImageProcessor.from_pretrained(model_id, revision=revision)
    model = CLIPModel.from_pretrained(model_id, revision=revision).to(device).eval()

    def encode(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        return model.get_image_features(**inputs)

    return encode


def clip_features(image_root, names, cache_dir, *, batch_size=32, device=None,
                  model_id=CLIP_ID, revision=CLIP_REVISION):
    """Return normalized float32 CLIP embeddings indexed by relative image path."""
    return cached_vision_features(
        image_root, names, cache_dir, model_id=model_id, revision=revision,
        feature_kind="RGB slow processor normalized projection float32 v1",
        load_encoder=_load_clip, batch_size=batch_size, device=device,
    )
