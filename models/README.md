# Model Artifacts

Trained checkpoints are saved here by `src/urban_sprawl/training.py`.

Recommended comparison:

- `attention_unet.pt`
- `deeplabv3_plus.pt`

Each checkpoint stores:

- architecture name
- PyTorch state dictionary
- validation metrics

The current repository includes a deterministic baseline segmenter so the full workflow, dashboard, and tests run before downloading the larger public satellite datasets.
