"""
ml_model.py — Edge-AI Classification Engine

1. classify_environment() — Rule-based scoring (SAFE / NORMAL / POSSIBLE HOTSPOT / UNSAFE)
2. analyze_ph_opencv()    — OpenCV color-centroid pH strip classifier
"""

import logging
import os

log = logging.getLogger("ml_model")

# ── Environment Classifier ────────────────────────────────────────────────────

_THRESHOLDS = {
    "temperature": {"warn": 32, "alert": 40, "critical": 48},
    "gas":         {"warn": 500, "alert": 750, "critical": 1000},
}


def classify_environment(temperature: float, gas: float) -> dict:
    """
    Scoring system:
      Each parameter contributes 0–3 points.
      Total 0–6 → maps to classification + confidence.

    Returns:
        {label, score, confidence, reason}
    """
    score = 0
    reasons = []

    # Temperature scoring
    t = temperature
    if t > _THRESHOLDS["temperature"]["critical"]:
        score += 3; reasons.append(f"critical temp {t:.1f}°C")
    elif t > _THRESHOLDS["temperature"]["alert"]:
        score += 2; reasons.append(f"high temp {t:.1f}°C")
    elif t > _THRESHOLDS["temperature"]["warn"]:
        score += 1; reasons.append(f"elevated temp {t:.1f}°C")

    # Gas scoring
    g = gas
    if g > _THRESHOLDS["gas"]["critical"]:
        score += 3; reasons.append(f"critical gas {g:.0f} ppm")
    elif g > _THRESHOLDS["gas"]["alert"]:
        score += 2; reasons.append(f"high gas {g:.0f} ppm")
    elif g > _THRESHOLDS["gas"]["warn"]:
        score += 1; reasons.append(f"elevated gas {g:.0f} ppm")

    # Map score → label
    if score >= 5:
        label = "UNSAFE"
        color = "#ff2244"
    elif score >= 3:
        label = "POSSIBLE HOTSPOT"
        color = "#ffaa00"
    elif score >= 1:
        label = "NORMAL"
        color = "#00d4ff"
    else:
        label = "SAFE"
        color = "#00ff88"

    confidence = min(100, int((score / 6) * 100))

    return {
        "label":      label,
        "score":      score,
        "max_score":  6,
        "confidence": confidence,
        "color":      color,
        "reason":     "; ".join(reasons) if reasons else "All parameters nominal",
    }


# ── pH Strip Analyzer (OpenCV) ────────────────────────────────────────────────

def analyze_ph_opencv(image_path: str) -> dict:
    """
    Analyzes the color centroid of a captured pH strip image.

    Color → pH mapping:
        Deep red / orange  → Acidic   (pH < 6)
        Yellow-green       → Neutral  (pH 6–7.5)
        Blue / purple      → Alkaline (pH > 7.5) → possible microbial hotspot

    Returns:
        {category, ph_estimate, r, g, b, confidence, hotspot_risk}
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        log.warning("OpenCV not installed — using basic PIL fallback")
        return _analyze_ph_pil(image_path)

    try:
        img = cv2.imread(image_path)
        if img is None:
            return _error_result("Could not read image")

        h, w = img.shape[:2]

        # Crop center 40% to focus on strip area
        y1, y2 = int(h * 0.3), int(h * 0.7)
        x1, x2 = int(w * 0.3), int(w * 0.7)
        crop = img[y1:y2, x1:x2]

        # Convert to HSV for better color discrimination
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bgr_mean = crop.mean(axis=(0, 1))   # B, G, R
        hsv_mean = hsv.mean(axis=(0, 1))    # H, S, V

        h_val = float(hsv_mean[0])   # Hue 0–179 in OpenCV
        s_val = float(hsv_mean[1])   # Saturation
        b, g, r = float(bgr_mean[0]), float(bgr_mean[1]), float(bgr_mean[2])

        # Classification by hue
        # OpenCV hue: 0-10=red, 11-25=orange, 26-34=yellow, 35-77=green, 78-130=blue, 131-160=purple
        if h_val < 15 or h_val > 160:        # Red range
            category = "acidic"
            ph_est   = round(3.5 + (r / 255) * 2, 1)
            confidence = int(s_val / 255 * 100)
        elif 15 <= h_val < 35:                # Orange-yellow
            category = "acidic"
            ph_est   = round(5.0 + (h_val - 15) / 20, 1)
            confidence = int(s_val / 255 * 90)
        elif 35 <= h_val < 78:               # Yellow-green → neutral
            category = "neutral"
            ph_est   = round(6.0 + (h_val - 35) / 43 * 2, 1)
            confidence = int(s_val / 255 * 95)
        else:                                 # Blue-purple → alkaline
            category = "alkaline"
            ph_est   = round(8.0 + (h_val - 78) / 82 * 4, 1)
            confidence = int(s_val / 255 * 90)

        hotspot_risk = category == "alkaline" and ph_est > 8.5

        return {
            "category":     category,
            "ph_estimate":  ph_est,
            "r":            round(r, 1),
            "g":            round(g, 1),
            "b":            round(b, 1),
            "hue":          round(h_val, 1),
            "saturation":   round(s_val, 1),
            "confidence":   confidence,
            "hotspot_risk": hotspot_risk,
            "method":       "opencv_hsv",
        }

    except Exception as e:
        log.error("OpenCV analysis failed: %s", e)
        return _error_result(str(e))


def _analyze_ph_pil(image_path: str) -> dict:
    """PIL fallback if OpenCV not installed."""
    try:
        from PIL import Image
        import numpy as np

        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        crop = img.crop((int(w * 0.3), int(h * 0.3), int(w * 0.7), int(h * 0.7)))
        arr = np.array(crop, dtype=float)
        r = arr[:, :, 0].mean()
        g = arr[:, :, 1].mean()
        b = arr[:, :, 2].mean()
        total = r + g + b + 1e-6

        if r / total > 0.40:
            category, ph_est = "acidic", round(3 + (r / total) * 6, 1)
        elif b / total > 0.38:
            category, ph_est = "alkaline", round(8 + (b / total) * 4, 1)
        else:
            category, ph_est = "neutral", round(6 + (g / total) * 2, 1)

        return {
            "category": category, "ph_estimate": ph_est,
            "r": round(r, 1), "g": round(g, 1), "b": round(b, 1),
            "confidence": 70, "hotspot_risk": category == "alkaline",
            "method": "pil_rgb",
        }
    except Exception as e:
        return _error_result(str(e))


def _error_result(msg: str) -> dict:
    return {
        "category": "unknown", "ph_estimate": 7.0,
        "r": 0, "g": 0, "b": 0, "confidence": 0,
        "hotspot_risk": False, "error": msg, "method": "error",
    }
