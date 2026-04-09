"""
Simple color-based pH strip classifier.
Red dominant   → acidic  (pH < 6)
Green dominant → neutral (pH 6–8)
Blue dominant  → alkaline / possible microbial hotspot (pH > 8)
"""

import io
from PIL import Image
import numpy as np


def analyze_ph_strip(file_storage) -> dict:
    """
    file_storage: Flask FileStorage object
    Returns dict: {category, ph_estimate, r, g, b}
    """
    img_bytes = file_storage.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    # Crop center 40% of image to focus on strip color
    w, h = img.size
    crop_box = (int(w*0.3), int(h*0.3), int(w*0.7), int(h*0.7))
    img_crop = img.crop(crop_box)

    arr = np.array(img_crop, dtype=float)
    r_mean = arr[:, :, 0].mean()
    g_mean = arr[:, :, 1].mean()
    b_mean = arr[:, :, 2].mean()

    # Normalize
    total = r_mean + g_mean + b_mean + 1e-6
    r_n = r_mean / total
    g_n = g_mean / total
    b_n = b_mean / total

    if r_n > 0.40:
        category = "acidic"
        ph_estimate = round(3 + r_n * 6, 1)
    elif b_n > 0.38:
        category = "alkaline"
        ph_estimate = round(8 + b_n * 4, 1)
    else:
        category = "neutral"
        ph_estimate = round(6 + g_n * 2, 1)

    return {
        "category": category,
        "ph_estimate": ph_estimate,
        "r": round(r_mean, 1),
        "g": round(g_mean, 1),
        "b": round(b_mean, 1),
    }
