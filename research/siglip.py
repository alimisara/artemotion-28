"""Frozen SigLIP 2 pooling features shared by ST1 and ST3."""
from ._vision_cache import cached_vision_features

SIGLIP_ID = "google/siglip2-base-patch16-224"
SIGLIP_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"


def _load_siglip(model_id, revision, device):
    from transformers import Siglip2ImageProcessor, Siglip2VisionModel

    processor = Siglip2ImageProcessor.from_pretrained(model_id, revision=revision)
    model = Siglip2VisionModel.from_pretrained(model_id, revision=revision).to(device).eval()

    def encode(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        return model(**inputs).pooler_output

    return encode


def siglip_features(image_root, names, cache_dir, *, batch_size=32, device=None,
                    model_id=SIGLIP_ID, revision=SIGLIP_REVISION):
    """Return normalized float32 SigLIP 2 embeddings indexed by relative image path."""
    return cached_vision_features(
        image_root, names, cache_dir, model_id=model_id, revision=revision,
        feature_kind="RGB SigLIP2 pooling normalized float32 v1",
        load_encoder=_load_siglip, batch_size=batch_size, device=device,
    )
