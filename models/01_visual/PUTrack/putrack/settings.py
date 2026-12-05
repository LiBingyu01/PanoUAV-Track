"""Strict, serializable inference settings, independent of PUTrack's training YAML."""
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class LAPSConfig:
    enabled: bool = True
    strategy: str = 'latitude_adaptive'
    fixed_alpha: float = 1.25
    alpha_max: float = 1.5
    epsilon: float = 0.2

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('laps.enabled must be a JSON boolean')
        if self.strategy not in ('fixed', 'latitude_adaptive'):
            raise ValueError('laps.strategy: fixed | latitude_adaptive')
        for key in ('fixed_alpha', 'alpha_max'):
            v = getattr(self, key)
            if not isinstance(v, (float, int)) or isinstance(v, bool) or not math.isfinite(v) or v < 1:
                raise ValueError(f'laps.{key} must be finite and >= 1')
        if not isinstance(self.epsilon, (float, int)) or isinstance(self.epsilon, bool) or not 0 < self.epsilon <= 1:
            raise ValueError('laps.epsilon must be in (0, 1]')


@dataclass(frozen=True)
class SASCConfig:
    enabled: bool = True
    method: str = 'periodic_bilinear'
    dual_psr_margin: float = 0.0
    dual_min_support: float = 0.5
    bfov_projection: str = 'auto'

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('sasc.enabled must be a JSON boolean')
        if self.method not in ('constant', 'replicate', 'reflection', 'periodic_nearest',
                               'periodic_bilinear', 'bfov', 'dual_view'):
            raise ValueError(f'Unknown SASC method: {self.method}')
        if self.bfov_projection not in ('auto', 'perspective', 'spherical'):
            raise ValueError('bfov_projection: auto | perspective | spherical')
        if not math.isfinite(self.dual_psr_margin) or self.dual_psr_margin < 0:
            raise ValueError('dual_psr_margin must be finite and >= 0')
        if not math.isfinite(self.dual_min_support) or not 0 <= self.dual_min_support <= 1:
            raise ValueError('dual_min_support must be in [0, 1]')


@dataclass(frozen=True)
class PUTrackConfig:
    laps: LAPSConfig = field(default_factory=LAPSConfig)
    sasc: SASCConfig = field(default_factory=SASCConfig)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) - {'laps', 'sasc'}:
            raise ValueError('PUTrack settings must contain only laps and sasc objects')
        for key, kind in (('laps', LAPSConfig), ('sasc', SASCConfig)):
            group = value.get(key, {})
            if not isinstance(group, dict) or set(group) - {f.name for f in fields(kind)}:
                raise ValueError(f'Unknown or malformed {key} settings: {group}')
        return cls(LAPSConfig(**value.get('laps', {})), SASCConfig(**value.get('sasc', {})))


def load_config(path=None, overrides=()):
    value = PUTrackConfig().to_dict() if path is None else json.loads(Path(path).read_text())
    for item in overrides:
        key, raw = item.split('=', 1)
        group, name = key.split('.', 1)
        if group not in ('laps', 'sasc'):
            raise ValueError(f'Unknown option: {key}')
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
        value.setdefault(group, {})[name] = parsed
    return PUTrackConfig.from_dict(value)
