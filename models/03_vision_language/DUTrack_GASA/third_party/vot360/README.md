# 360VOT reference

Source: https://github.com/HuajianUP/360VOT
Pinned commit: `a729a743d3f5c43c4ab409189620ceb35dda18d1` (MIT, see LICENSE).
Vendored files: `lib/omni.py`, `lib/utils.py`, upstream LICENSE.
Only source edit: `from utils import *` becomes `from .utils import *` for namespace isolation.

GASA S5 calls the official `crop_bfov` and `localBbox2Bbox(need_rotation=False)`.
The wrapper skips allocation of the unused full-panorama xyz grid and clips the
predicted local box before inverse mapping, preventing the official local
BORDER_WRAP from wrapping invalid out-of-view predictions.

This is a **360VOT-style reference comparator**, not a reproduction of a tracker
or published result from 360VOT. Its BFoV center comes from the previous predicted
ERP box and its FOV from the current search rectangle: w/W*360, h/H*180, bounded
by 360/180. Auto projection follows upstream: perspective up to 90 degrees,
spherical above. Official nearest-neighbor remapping and pixel-center, W-1/H-1
modulo conventions are retained; they differ from SASC's horizontal x modulo W.
These choices and the FOV cap must be reported when comparing S5 to S4.
