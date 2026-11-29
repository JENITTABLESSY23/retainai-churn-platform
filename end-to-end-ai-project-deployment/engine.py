import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger('engine')

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / 'model.json'

_MODEL_CACHE: Optional[Dict[str, Any]] = None


def load_model(path: Optional[Path] = None) -> Dict[str, Any]:
    global _MODEL_CACHE
    target_path = Path(path) if path else DEFAULT_MODEL_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Model file not found: {target_path}")
    try:
        data = json.loads(target_path.read_text(encoding='utf-8'))
        # Validate required schema keys
        required_keys = {'version', 'weights', 'bias', 'mean', 'scale', 'threshold'}
        missing = required_keys - set(data.keys())
        if missing:
            raise ValueError(f"Model configuration missing keys: {missing}")
        _MODEL_CACHE = data
        return _MODEL_CACHE
    except Exception as exc:
        _MODEL_CACHE = None
        logger.error(f"Failed to load model from {target_path}: {exc}")
        raise


def get_model() -> Dict[str, Any]:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = load_model()
    return _MODEL_CACHE


def is_model_ready() -> bool:
    try:
        m = get_model()
        return m is not None and 'version' in m
    except Exception:
        return False


def get_model_metadata() -> Dict[str, Any]:
    model = get_model()
    return {
        'version': model.get('version', 'unknown'),
        'features': model.get('features', ['tenure_months', 'monthly_charges_usd']),
        'threshold': model.get('threshold', 0.5),
        'is_baseline_educational': 'toy' in model.get('version', '').lower(),
    }


def predict(tenure_months: Any, monthly_charges_usd: Any) -> Dict[str, Any]:
    values = [tenure_months, monthly_charges_usd]
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Inputs must be finite numbers and non-boolean')
    if not (0 <= tenure_months <= 120) or not (0.0 <= monthly_charges_usd <= 500.0):
        raise ValueError('Inputs outside supported range: tenure [0, 120], monthly charges [0.0, 500.0]')

    model = get_model()
    weights = model['weights']
    means = model['mean']
    scales = model['scale']
    bias = model['bias']
    threshold = model['threshold']

    # Standardize and compute linear combination
    z = bias + sum(w * (v - m) / s for w, v, m, s in zip(weights, values, means, scales))
    prob = 1.0 / (1.0 + math.exp(-z))
    is_churn = int(prob >= threshold)
    predicted_class = "Likely to Churn" if is_churn == 1 else "Unlikely to Churn"

    return {
        'churn_probability': round(prob, 4),
        'prediction': is_churn,
        'predicted_class': predicted_class,
        'model_version': model.get('version', 'toy-churn-1'),
    }


# Initialize model on module import for quick readiness
try:
    MODEL = get_model()
except Exception:
    MODEL = None
