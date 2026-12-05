"""LAPS: decide horizontal expansion only; no sampling, padding or model calls."""
import math
from .settings import LAPSConfig


def latitude_alpha(cy, height, epsilon=0.2, alpha_max=1.5):
    if height <= 0 or not math.isfinite(cy):
        raise ValueError('Invalid image height / target center')
    phi = math.pi / 2 - math.pi * min(height, max(0, cy)) / height
    alpha = min(alpha_max, max(1.0, 1.0 / max(abs(math.cos(phi)), epsilon)))
    return phi, alpha


def expansion(cy, height, config: LAPSConfig):
    phi, adaptive = latitude_alpha(cy, height, config.epsilon, config.alpha_max)
    alpha = 1.0 if not config.enabled else (
        config.fixed_alpha if config.strategy == 'fixed' else adaptive)
    return {'latitude_radians': phi, 'latitude_degrees': math.degrees(phi),
            'alpha': float(alpha), 'strategy': config.strategy if config.enabled else 'disabled'}
