"""Offline regression for SigLIP 2 checkpoint layout and processor selection."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.siglip import _load_siglip


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"),
                     "Requires the vision dependencies")
class SiglipCheckpointTest(unittest.TestCase):
    def test_fixed_resolution_siglip2_loads_convolutional_weights(self):
        import torch
        from PIL import Image
        from transformers import SiglipConfig, SiglipImageProcessor, SiglipModel

        # The pinned 224 release declares these SigLIP config model types.
        # Shrink the dimensions for a real, offline save/load of its layout.
        small = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                     num_attention_heads=4)
        config = SiglipConfig(
            vision_config={**small, "image_size": 32, "patch_size": 16},
            text_config={**small, "vocab_size": 32, "max_position_embeddings": 8},
        )
        model = SiglipModel(config).eval()
        processor = SiglipImageProcessor(size={"height": 32, "width": 32})
        image = Image.new("RGB", (40, 24), (40, 110, 200))
        self.assertEqual(tuple(model.vision_model.embeddings.patch_embedding.weight.shape),
                         (16, 3, 16, 16))

        with TemporaryDirectory() as directory:
            model.save_pretrained(directory, safe_serialization=True)
            processor.save_pretrained(directory)
            encode = _load_siglip(directory, "0" * 40, "cpu")
            with torch.inference_mode():
                expected = model.get_image_features(
                    **processor(images=[image], return_tensors="pt"))
                torch.testing.assert_close(encode([image]), expected)

            from safetensors.torch import load_file, save_file

            weights_path = str(Path(directory) / "model.safetensors")
            weights = load_file(weights_path)
            del weights["vision_model.embeddings.patch_embedding.weight"]
            save_file(weights, weights_path, metadata={"format": "pt"})
            with self.assertRaisesRegex(RuntimeError, "patch_embedding.weight"):
                _load_siglip(directory, "0" * 40, "cpu")
