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
    """Map logits from a training checkpoint back to project land-use IDs."""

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

        if image.ndim != 3:
            raise ValueError("Expected an image with height, width and channels.")
        if self.model is None:
            checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
                raise ValueError("Expected a checkpoint with a model state_dict.")
            architecture = checkpoint.get("architecture", self.architecture)
            classes = checkpoint.get("num_classes")
            offset = checkpoint.get("label_offset")
            channels = checkpoint.get("in_channels", 4)  # Earlier project checkpoints used four bands.
            if type(classes) is not int or type(offset) is not int or (classes, offset) not in ((4, 1), (5, 0)):
                raise ValueError("Invalid checkpoint class mapping: expected (4, 1) or (5, 0).")
            if type(channels) is not int or channels <= 0 or image.shape[-1] != channels:
                raise ValueError(f"Checkpoint expects {channels} image channels.")
            model = build_model(architecture, in_channels=channels, num_classes=classes)
            model.load_state_dict(checkpoint["state_dict"])
            self.model = model.eval()
            self.in_channels, self.label_offset = channels, offset
        elif image.shape[-1] != self.in_channels:
            raise ValueError(f"Checkpoint expects {self.in_channels} image channels.")

        tensor = torch.from_numpy(image.astype("float32").transpose(2, 0, 1)).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
        return (logits.argmax(dim=1).squeeze(0).numpy() + self.label_offset).astype(np.uint8)


def segment_stack(stack: np.ndarray, segmenter: BaselineSegmenter) -> np.ndarray:
    return np.stack([segmenter.predict(image) for image in stack])
