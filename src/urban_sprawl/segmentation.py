from dataclasses import dataclass

import numpy as np


BACKGROUND = 0
URBAN = 1
VEGETATION = 2
WATER = 3
BARREN = 4


@dataclass
class BaselineSegmenter:
    """Rule-based segmenter used as a local demo before a trained model is attached."""

    urban_threshold: float = 0.58

    def predict(self, image: np.ndarray) -> np.ndarray:
        red = image[..., 0]
        green = image[..., 1]
        blue = image[..., 2]
        nir = image[..., 3]

        ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
        ndwi = (green - nir) / np.maximum(green + nir, 1e-6)
        brightness = (red + green + blue) / 3

        mask = np.full(image.shape[:2], BARREN, dtype=np.uint8)
        mask[ndvi > 0.25] = VEGETATION
        mask[ndwi > 0.35] = WATER
        mask[(brightness > self.urban_threshold) & (ndvi < 0.05)] = URBAN
        return mask


class DeepLearningSegmenter:
    """Adapter placeholder for U-Net, Attention U-Net, DeepLabv3+, or transformer models."""

    def __init__(self, model_path: str, architecture: str = "attention_unet"):
        self.model_path = model_path
        self.architecture = architecture
        self.model = None

    def predict(self, image: np.ndarray) -> np.ndarray:
        try:
            import torch

            from .models import build_model
        except ImportError as exc:
            raise ImportError("Install torch to run a trained segmentation model.") from exc

        if self.model is None:
            checkpoint = torch.load(self.model_path, map_location="cpu")
            architecture = checkpoint.get("architecture", self.architecture)
            self.model = build_model(architecture, in_channels=image.shape[-1], num_classes=5)
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.eval()

        tensor = torch.from_numpy(image.astype("float32").transpose(2, 0, 1)).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
        return logits.argmax(dim=1).squeeze(0).numpy().astype(np.uint8)


def segment_stack(stack: np.ndarray, segmenter: BaselineSegmenter) -> np.ndarray:
    return np.stack([segmenter.predict(image) for image in stack])
