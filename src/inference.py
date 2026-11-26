"""Shared inference contract: identical preprocessing and operating threshold."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .preprocessing import preprocess_rgb

ROOT = Path(__file__).resolve().parents[1]


def load_metadata():
    data = json.loads((ROOT / 'assets' / 'metrics.json').read_text(encoding='utf-8'))
    if data['input_size'] != 128 or data['input_range'] != [0, 255]:
        raise ValueError('Unexpected model input contract')
    if data['labels'] != {'0': 'Uninfected', '1': 'Parasitized'}:
        raise ValueError('Unexpected label mapping')
    if not 0 <= float(data['threshold']) <= 1:
        raise ValueError('Invalid operating threshold')
    return data


def read_image(source):
    """Read one image, correct EXIF orientation, reject excessive dimensions."""
    with Image.open(source) as im:
        if im.format not in {'PNG', 'JPEG'}:
            raise ValueError('Please choose a PNG or JPEG image.')
        if im.width * im.height > 16_000_000:
            raise ValueError('Image exceeds 16 megapixels; crop to a single cell.')
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))


def load_model():
    from tensorflow import keras
    model = keras.models.load_model(ROOT / 'models' / 'malaria_model.keras', compile=False)
    if tuple(model.input_shape[1:]) != (128, 128, 3) or model.output_shape[-1] != 1:
        raise ValueError('Unexpected model input/output shape')
    for layer in ('cam_features', 'infection_logit'):
        model.get_layer(layer)
    return model


def classify(model, rgb, threshold):
    processed, steps = preprocess_rgb(rgb, return_steps=True)
    batch = processed.astype(np.float32)[None, ...]  # Model includes normalization.
    score = float(np.asarray(model(batch, training=False)).reshape(-1)[0])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid model score')
    label = int(score >= float(threshold))
    return score, label, processed, steps
