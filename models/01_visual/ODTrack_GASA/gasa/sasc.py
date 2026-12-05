"""SASC: assemble a single search crop and invert its geometry into ERP xywh.

LAPS supplies alpha; this module never decides latitude expansion or forwards a
model. Horizontal periodicity is W, vertical overflow is constant padded.
"""
from dataclasses import asdict, dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class SearchGeometry:
    cx: float
    cy: float
    crop_w: int
    crop_h: int
    x1: int
    y1: int
    output_size: int
    width: int
    height: int
    alpha: float

    @property
    def crosses_seam(self):
        return self.x1 < 0 or self.x1 + self.crop_w > self.width

    @property
    def rx(self):
        return self.output_size / self.crop_w

    @property
    def ry(self):
        return self.output_size / self.crop_h

    def to_dict(self):
        return {**asdict(self), 'crosses_seam': self.crosses_seam, 'rx': self.rx, 'ry': self.ry}


def search_geometry(state, shape, search_factor, output_size, alpha=1.0):
    x, y, w, h = map(float, state)
    height, width = shape[:2]
    if not all(math.isfinite(v) for v in (x, y, w, h, search_factor, alpha)) or min(w, h, search_factor) <= 0 or alpha < 1:
        raise ValueError('Invalid search geometry')
    if min(height, width, output_size) < 2:
        raise ValueError('Image and output dimensions must be >= 2')
    base = math.ceil(math.sqrt(w * h) * search_factor)
    crop_w = max(1, round(alpha * base))
    cx, cy = (x + w / 2) % width, y + h / 2
    return SearchGeometry(cx, cy, crop_w, base, round(cx - crop_w / 2),
                          round(cy - base / 2), int(output_size), width, height, alpha)


@dataclass
class SearchView:
    patch: np.ndarray
    mask: np.ndarray
    geometry: SearchGeometry
    method: str
    periodic: bool = False
    bfov_context: object = None

    def map_box(self, box, margin=10):
        """box is local output-pixel cxcywh. Periodic boxes may extend past W."""
        g = self.geometry
        if self.method == 'bfov':
            return _map_bfov(box, self.bfov_context, g, margin)
        cx, cy, w, h = map(float, box)
        # Legacy OSTrack/LAPS continuous inverse for planar crops. SSFM's
        # stitched crop uses its actual integer raster origin.
        ox = g.x1 if self.periodic else g.cx - g.alpha * g.crop_h / 2
        oy = g.y1 if self.periodic else g.cy - g.crop_h / 2
        mapped = [ox + (cx - w / 2) / g.rx, oy + (cy - h / 2) / g.ry, w / g.rx, h / g.ry]
        return clip_erp_box(mapped, g.width, g.height, self.periodic, margin)


def clip_erp_box(box, width, height, circular, margin=10):
    if not all(math.isfinite(v) for v in box) or min(box[2:]) <= 0:
        raise ValueError(f'Invalid predicted box: {box}')
    x, y, w, h = box
    mx, my = min(margin, width), min(margin, height)
    y1, y2 = min(max(0., y), height - my), min(max(my, y + h), height)
    if circular:
        # Clamp width around the predicted center, preserving seam crossings.
        new_w = min(width, max(mx, w))
        return [(x + w / 2 - new_w / 2) % width, y1, new_w, max(my, y2 - y1)]
    x1, x2 = min(max(0., x), width - mx), min(max(mx, x + w), width)
    return [x1, y1, max(mx, x2 - x1), max(my, y2 - y1)]


def _planar_constant(image, g):
    # Deliberately keep OSTrack's right/bottom +1 convention for S0 parity.
    lp, rp = max(0, -g.x1), max(0, g.x1 + g.crop_w - g.width + 1)
    tp, bp = max(0, -g.y1), max(0, g.y1 + g.crop_h - g.height + 1)
    crop = image[g.y1 + tp:g.y1 + g.crop_h - bp, g.x1 + lp:g.x1 + g.crop_w - rp]
    patch = cv2.copyMakeBorder(crop, tp, bp, lp, rp, cv2.BORDER_CONSTANT)
    mask = np.ones(patch.shape[:2], dtype=np.float64)
    mask[tp:(-bp if bp else None), lp:(-rp if rp else None)] = 0
    return patch, mask


def sample_search(image, geometry, method='periodic_bilinear', bfov_projection='auto'):
    g = geometry
    if method == 'dual_view':
        raise ValueError('Dual-view orchestration belongs to the tracker; request each actual view explicitly')
    if method == 'bfov':
        return _sample_bfov(image, g, bfov_projection)
    if method not in ('constant', 'replicate', 'reflection', 'periodic_nearest', 'periodic_bilinear'):
        raise ValueError(f'Unknown sampler {method}')
    periodic = method.startswith('periodic') and g.crosses_seam
    if method == 'constant' or (method.startswith('periodic') and not periodic):
        patch, mask = _planar_constant(image, g)
    else:
        columns = g.x1 + np.arange(g.crop_w)
        if periodic:
            columns %= g.width
        elif method == 'replicate':
            columns = columns.clip(0, g.width - 1)
        else:  # OpenCV BORDER_REFLECT_101 (without repeated edge pixels).
            period = 2 * (g.width - 1)
            columns %= period
            columns = np.minimum(columns, period - columns)
        patch = np.zeros((g.crop_h, g.crop_w, 3), dtype=image.dtype)
        mask = np.ones((g.crop_h, g.crop_w), dtype=np.float64)
        sy, ey = max(0, g.y1), min(g.height, g.y1 + g.crop_h)
        if ey > sy:
            patch[sy - g.y1:ey - g.y1] = image[sy:ey, columns]
            mask[sy - g.y1:ey - g.y1] = 0
    interpolation = cv2.INTER_NEAREST if method == 'periodic_nearest' else cv2.INTER_LINEAR
    patch = cv2.resize(patch, (g.output_size, g.output_size), interpolation=interpolation)
    mask = cv2.resize(mask, (g.output_size, g.output_size), interpolation=interpolation).astype(bool)
    return SearchView(patch, mask, g, method, periodic)


def _sample_bfov(image, g, projection):
    from third_party.vot360.omni import OmniCam, OmniImage
    from third_party.vot360.utils import Bfov
    # crop_bfov does not need the full-resolution xyz array that __init__ builds.
    cam = OmniImage.__new__(OmniImage)
    OmniCam.__init__(cam, g.width, g.height)
    lon, lat = cam.uv2lonlat(g.cx, g.cy)
    fh, fv = min(360., g.crop_w / g.width * 360), min(180., g.crop_h / g.height * 180)
    if projection == 'perspective' and max(fh, fv) >= 179:
        raise ValueError('Perspective BFoV requires both FOVs < 179 degrees; use auto/spherical')
    kind = {'auto': None, 'perspective': 0, 'spherical': 2}[projection]
    bfov = Bfov(np.degrees(lon), np.degrees(lat), fh, fv)
    patch, u, v = cam.crop_bfov(image, bfov, projection_type=kind,
                               num_sample_h=g.output_size, num_sample_v=g.output_size)
    return SearchView(patch, np.zeros(patch.shape[:2], dtype=bool), g, 'bfov',
                      bfov_context=(cam, u, v, bfov.todict()))


def _map_bfov(box, context, g, margin):
    from third_party.vot360.utils import Bbox
    cam, u, v, _ = context
    cx, cy, w, h = map(float, box)
    # The official localBbox2Bbox wraps out-of-view local coordinates. Clip to
    # the visible local image first so invalid predictions cannot wrap locally.
    limit = g.output_size - 1
    left, right = np.clip([cx - w / 2, cx + w / 2], 0, limit)
    top, bottom = np.clip([cy - h / 2, cy + h / 2], 0, limit)
    bw, bh = max(1., right - left), max(1., bottom - top)
    left, top = min(left, limit - bw), min(top, limit - bh)
    local = Bbox(left + bw / 2, top + bh / 2, bw, bh)
    result = cam.localBbox2Bbox(local, u, v, need_rotation=False)
    return clip_erp_box(list(result.tolist_xywh()), g.width, g.height, True, margin)


def candidate_quality(response, box, view):
    """PSR at the decoded peak, excluding a 5x5 neighborhood; no GT input."""
    r = np.asarray(response, dtype=float).squeeze()
    if r.ndim != 2 or not np.isfinite(r).all():
        raise ValueError('Expected a finite 2D response map')
    iy, ix = np.unravel_index(r.argmax(), r.shape)
    sidelobe = np.ones(r.shape, dtype=bool)
    sidelobe[max(0, iy-2):iy+3, max(0, ix-2):ix+3] = False
    side = r[sidelobe]
    psr = float((r[iy, ix] - side.mean()) / max(float(side.std()), 1e-6)) if side.size else 0.
    cx, cy, w, h = map(float, box)
    n = view.geometry.output_size
    x1, x2 = np.clip([math.floor(cx-w/2), math.ceil(cx+w/2)], 0, n).astype(int)
    y1, y2 = np.clip([math.floor(cy-h/2), math.ceil(cy+h/2)], 0, n).astype(int)
    valid_pixels = int((~view.mask[y1:y2, x1:x2]).sum())
    # Out-of-view or padded area counts as unsupported; masks never use GT.
    area = max(1., (math.ceil(cx+w/2)-math.floor(cx-w/2)) * (math.ceil(cy+h/2)-math.floor(cy-h/2)))
    return {'psr': psr, 'peak': float(r[iy, ix]), 'support': min(1., valid_pixels / area)}


def select_candidate(original, periodic, config):
    """Validity first, then response PSR with a configurable absolute margin."""
    a, b = original['quality'], periodic['quality']
    av, bv = a['support'] >= config.dual_min_support, b['support'] >= config.dual_min_support
    if bv and not av:
        return 1, 'only_periodic_supported'
    if av and not bv:
        return 0, 'only_original_supported'
    if av and bv and b['psr'] > a['psr'] + config.dual_psr_margin:
        return 1, 'periodic_psr_exceeds_margin'
    return 0, 'original_tie_or_margin_or_neither_supported'
