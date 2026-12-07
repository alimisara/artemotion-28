"""Frozen SigLIP 2 pooling features shared by ST1 and ST3."""
from ._vision_cache import cached_vision_features

SIGLIP_ID = "google/siglip2-base-patch16-224"
SIGLIP_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"


def _load_siglip(model_id, revision, device):
    from transformers import (AutoConfig, Siglip2ImageProcessor, Siglip2VisionModel,
                              SiglipImageProcessor, SiglipVisionModel)

    config = AutoConfig.from_pretrained(model_id, revision=revision)
    vision_config = config.vision_config
    # Fixed-resolution SigLIP 2 releases use the SigLIP convolutional patch stem.
    # NaFlex releases use SigLIP2VisionModel and accept flattened patches.
    if vision_config.model_type == "siglip_vision_model":
        processor_class, model_class = SiglipImageProcessor, SiglipVisionModel
    elif vision_config.model_type == "siglip2_vision_model":
        processor_class, model_class = Siglip2ImageProcessor, Siglip2VisionModel
    else:
        raise ValueError(f"Unsupported SigLIP vision architecture: {vision_config.model_type}")

    processor = processor_class.from_pretrained(model_id, revision=revision)
    model, loading = model_class.from_pretrained(
        model_id, revision=revision, config=vision_config,
        use_safetensors=True, output_loading_info=True,
    )
    problems = {key: loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")
                if loading.get(key)}
    if problems:
        raise RuntimeError(f"Cannot fully load vision weights for {model_id}@{revision}: {problems}")
    model = model.to(device).eval()

    def encode(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        return model(**inputs).pooler_output

    return encode


def siglip_features(image_root, names, cache_dir, *, batch_size=32, device=None,
                    model_id=SIGLIP_ID, revision=SIGLIP_REVISION):
    """Return normalized float32 SigLIP 2 embeddings indexed by relative image path."""
    return cached_vision_features(
        image_root, names, cache_dir, model_id=model_id, revision=revision,
        feature_kind="RGB SigLIP config-selected vision pooling normalized float32 v2",
        load_encoder=_load_siglip, batch_size=batch_size, device=device,
    )
