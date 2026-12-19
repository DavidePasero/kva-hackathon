"""Onboard RGB image -> decoded Code128 SKUs and read errors. No simulator, no ground truth.

A read error is a barcode zxing-cpp located but could not decode (blur, glare, cut off, too small):
the mission retries a viewpoint until a frame has none.
"""
from dataclasses import dataclass, field

import numpy as np
import zxingcpp


@dataclass
class Code:
    sku: str
    center_px: tuple[float, float]     # (u, v) image pixels
    corners_px: np.ndarray             # (4, 2)


@dataclass
class ScanResult:
    codes: list[Code] = field(default_factory=list)
    errors: int = 0                    # barcodes found but not decoded

    @property
    def skus(self) -> list[str]:
        return sorted({c.sku for c in self.codes})


def _corners(pos) -> np.ndarray:
    return np.array([[p.x, p.y] for p in (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)], float)


def read(image: np.ndarray) -> ScanResult:
    """Decode every Code128 barcode in an RGB (H, W, 3) uint8 image; 8-digit SKUs only."""
    out, seen = ScanResult(), set()
    for b in zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.Code128, return_errors=True):
        if not b.valid:
            out.errors += 1
            continue
        if not (len(b.text) == 8 and b.text.isdigit()) or b.text in seen:
            continue
        seen.add(b.text)
        c = _corners(b.position)
        out.codes.append(Code(b.text, tuple(c.mean(axis=0)), c))
    return out


def pixel_ray(u: float, v: float, cam_pos: np.ndarray, cam_mat: np.ndarray, fovy_deg: float,
              width: int, height: int) -> np.ndarray:
    """World-frame unit ray through pixel (u, v) of a MuJoCo camera (looks along its -z, +y up)."""
    f = 0.5 * height / np.tan(np.radians(fovy_deg) / 2)
    d_cam = np.array([(u - width / 2) / f, -(v - height / 2) / f, -1.0])
    d = np.asarray(cam_mat).reshape(3, 3) @ d_cam
    return d / np.linalg.norm(d)


def locate_on_plane(ray_origin: np.ndarray, ray_dir: np.ndarray, axis: int, value: float) -> np.ndarray | None:
    """Intersect a ray with the plane {p[axis] == value} (a rack face); None if parallel or behind."""
    if abs(ray_dir[axis]) < 1e-6:
        return None
    s = (value - ray_origin[axis]) / ray_dir[axis]
    return None if s <= 0 else ray_origin + s * ray_dir
