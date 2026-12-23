"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Angle of linear polarization (AoLP) maps of the PolarSens dataset: hue
convention, physically consistent geometric augmentation and Stokes encoding.

The AoLP map saved by Baumer Camera Explorer is a colour image: the hue encodes
the polarization angle over the full colour circle (0 and 180 deg share a hue),
the value channel follows the degree of polarization (correlation 0.98 with the
DoLP map v4), the saturation is ~1. Only the hue carries the angle.

Convention (all angles in degrees, AoLP defined modulo 180):
    A    polarization angle measured on the displayed image, counter-clockwise
         from the image x axis (pointing right), as seen on the screen.
    hue  = 2 * d * (A - offset)  (mod 360)
    d    +1 if the hue grows when the polarizer turns counter-clockwise on the
         screen, -1 otherwise. offset = angle A whose hue is 0 (red).
Both were measured on a linearly polarized source and are stored in a JSON file
(configs/aolp_convention.json)
{"direction": +1|-1, "offset_deg": float or null, ...}. With offset_deg null
(direction known, offset not measured) rotations are corrected and mirrors are
refused; the Stokes encoding then uses offset 0, i.e. (S1, S2) expressed in a
frame rotated by a fixed unknown angle, identical for every image.

What each image transform does to the angle (screen frame):
    rotation of the content by phi counter-clockwise   A -> A + phi
    horizontal or vertical mirror                       A -> -A
so, on the hue,
    rotation   hue -> hue + 2 d phi          (needs d only; phi = 90 needs nothing)
    mirror     hue -> -hue - 4 d offset      (needs d and offset)
Shear has no counterpart on the angle and is never applied to AoLP.

The transforms are the dicts of build_multimap_variants.py: flips first, then
k counter-clockwise 90-degree rotations (np.rot90), then crop/zoom and a
rotation by `angle` in pixel coordinates (y pointing down), i.e. a clockwise
rotation by `angle` on the screen.

Run the self-test:
    python scripts/aolp.py
"""
import json
import math
import os
import random
import sys
from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------
# convention
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Convention:
    direction: int              # +1 or -1
    offset_deg: float = None    # screen angle (CCW from x axis) encoded as hue 0; None = not measured

    def __post_init__(self):
        if self.direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")

    @property
    def _off(self):
        return 0.0 if self.offset_deg is None else self.offset_deg

    def hue_from_angle(self, a):
        return np.mod(2.0 * self.direction * (np.asarray(a, dtype=np.float64) - self._off), 360.0)

    def angle_from_hue(self, hue):
        return np.mod(self.direction * np.asarray(hue, dtype=np.float64) / 2.0 + self._off, 180.0)


def load_convention(path: str) -> Convention:
    with open(path) as f:
        d = json.load(f)
    off = d.get("offset_deg")
    return Convention(int(d["direction"]), None if off is None else float(off))


# --------------------------------------------------------------------------
# colour <-> (hue, saturation, value) in float
# --------------------------------------------------------------------------
def to_hsv(img_bgr: np.ndarray):
    """uint8 BGR -> hue in [0, 360), saturation and value in [0, 1] (float32)."""
    hsv = cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2HSV)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def from_hsv(hue, sat, val) -> np.ndarray:
    hsv = np.dstack([np.mod(hue, 360.0), np.clip(sat, 0, 1), np.clip(val, 0, 1)]).astype(np.float32)
    return np.clip(np.rint(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * 255.0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# augmentation
# --------------------------------------------------------------------------
def screen_rotation_deg(t: dict) -> float:
    """Counter-clockwise rotation of the content on the screen produced by t."""
    return 90.0 * t["rot90"] - t["angle"]


def hue_correction(hue, t: dict, conv: Convention):
    """Hue of the transformed polarization field (pointwise, after resampling)."""
    if tuple(t.get("shear", (0.0, 0.0))) != (0.0, 0.0):
        raise ValueError("shear has no counterpart on the AoLP: set it to (0, 0)")
    d = conv.direction
    if (int(t["hflip"]) + int(t["vflip"])) % 2:
        if conv.offset_deg is None:
            raise ValueError("a mirror of the AoLP needs the hue offset, which was not measured")
        hue = -hue - 4.0 * d * conv.offset_deg
    return np.mod(hue + 2.0 * d * screen_rotation_deg(t), 360.0)


def transform_aolp(img_bgr: np.ndarray, polys: list, t: dict, conv: Convention, apply_geom):
    """Geometric transform t of an AoLP map with the angle corrected.

    The hue is resampled through (cos, sin) to avoid artefacts where it wraps
    around (0/360), then corrected for the rotation/mirror of t.
    apply_geom(img, polys, t) is the geometric transform of build_multimap_variants.
    """
    hue, sat, val = to_hsv(img_bgr)
    rad = np.deg2rad(hue)
    stack = np.dstack([np.cos(rad), np.sin(rad), sat, val]).astype(np.float32)
    out, polys = apply_geom(stack, polys, t)
    new_hue = np.rad2deg(np.arctan2(out[..., 1], out[..., 0]))
    new_hue = hue_correction(new_hue, t, conv)
    return from_hsv(new_hue, out[..., 2], out[..., 3]), polys


# --------------------------------------------------------------------------
# Stokes representation
# --------------------------------------------------------------------------
def stokes_image(intensity: np.ndarray, dolp: np.ndarray, aolp_bgr: np.ndarray,
                 conv: Convention) -> np.ndarray:
    """3-channel uint8 image (S0, s1, s2) from the intensity, DoLP and AoLP maps,
    with s1 = S1/S0 and s2 = S2/S0 the normalized Stokes parameters.

    S0 = intensity / 255, p = DoLP / 255 (the DoLP map's own scale), A from the
    AoLP hue; s1 = p cos 2A, s2 = p sin 2A in the screen frame.
    Channels: S0 * 255, then s1 and s2 mapped from [-1, 1] to [0, 255].
    Normalized because S0 * p is small on these images (median 0.02 on the
    training maps): unnormalized S1, S2 would use ~3 of the 127 grey levels.
    """
    s0 = intensity.astype(np.float32) / 255.0
    p = dolp.astype(np.float32) / 255.0
    hue, _, _ = to_hsv(aolp_bgr)
    two_a = np.deg2rad(2.0 * conv.angle_from_hue(hue))
    s1, s2 = p * np.cos(two_a), p * np.sin(two_a)
    chans = [s0 * 255.0, (s1 + 1.0) * 127.5, (s2 + 1.0) * 127.5]
    return np.clip(np.rint(np.dstack(chans)), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------
def _circ_err180(a, b):
    """Absolute difference of axial angles (degrees, modulo 180)."""
    return np.abs((np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0)


def _radial_field(h, w):
    """AoLP pointing away from the image centre (screen angle), invariant
    under rotations and mirrors about the centre."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ang = np.rad2deg(np.arctan2(-(yy - cy), xx - cx)) % 180.0
    r = np.hypot(xx - cx, yy - cy)
    return ang, r


def _random_t(rng, crop=True):
    return dict(hflip=rng.random() < 0.5, vflip=rng.random() < 0.5, rot90=rng.randrange(4),
                crop=rng.uniform(0.0, 0.2) if crop else 0.0, crop_pos=(rng.random(), rng.random()),
                angle=rng.uniform(-15.0, 15.0), shear=(0.0, 0.0))


def selftest() -> bool:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from build_multimap_variants import apply  # noqa: E402
    rng = random.Random(0)
    convs = [Convention(1, 0.0), Convention(1, 37.0), Convention(-1, 37.0), Convention(-1, 123.0)]
    ok = True

    # 1) uniform field: A0 -> +-A0 + phi everywhere
    h, w = 120, 160
    worst = 0.0
    for conv in convs:
        for _ in range(25):
            a0 = rng.uniform(0, 180)
            img = from_hsv(np.full((h, w), conv.hue_from_angle(a0)), np.ones((h, w)), np.ones((h, w)))
            t = _random_t(rng)
            out, _ = transform_aolp(img, [], t, conv, apply)
            hue, _, val = to_hsv(out)
            m = val > 0.99  # away from the black border of the warp
            mirrored = (int(t["hflip"]) + int(t["vflip"])) % 2
            expect = (-a0 if mirrored else a0) + screen_rotation_deg(t)
            worst = max(worst, float(_circ_err180(conv.angle_from_hue(hue[m]), expect).max()))
    print(f"uniform field: max angle error {worst:.2f} deg")
    ok &= worst < 1.0

    # 2) radial field: pixel mapping and angle correction must agree
    h, w = 240, 320
    ang, r = _radial_field(h, w)
    for wrong in (None, "direction", "offset"):
        worst = 0.0
        for conv in convs:
            img = from_hsv(conv.hue_from_angle(ang), np.ones((h, w)), np.ones((h, w)))
            for _ in range(10):
                t = _random_t(rng, crop=False)
                t["angle"] = rng.choice([-1, 1]) * rng.uniform(5.0, 15.0)
                used = conv
                if wrong == "direction":
                    used = Convention(-conv.direction, conv.offset_deg)
                elif wrong == "offset":  # only mirrors depend on the offset
                    used = Convention(conv.direction, conv.offset_deg + 30.0)
                    t["hflip"], t["vflip"] = True, False
                out, _ = transform_aolp(img, [], t, used, apply)
                hue, _, val = to_hsv(out)
                ang2, r2 = _radial_field(*out.shape[:2])
                m = (r2 > 30) & (r2 < 90) & (val > 0.99)
                err = _circ_err180(conv.angle_from_hue(hue[m]), ang2[m])
                worst = max(worst, float(np.percentile(err, 99)))
        if wrong:
            print(f"radial field, wrong {wrong} (must fail): 99th pct error {worst:.1f} deg")
            ok &= worst > 5.0
        else:
            print(f"radial field: 99th percentile angle error {worst:.2f} deg")
            ok &= worst < 2.0

    # 3) Stokes signs: A = 0 -> S1 > 0; A = 45 -> S2 > 0; A = 90 -> S1 < 0
    conv = Convention(-1, 37.0)
    for a0, ch, sign in ((0, 1, 1), (45, 2, 1), (90, 1, -1), (135, 2, -1)):
        aolp = from_hsv(np.full((4, 4), conv.hue_from_angle(a0)), np.ones((4, 4)), np.ones((4, 4)))
        st = stokes_image(np.full((4, 4), 255, np.uint8), np.full((4, 4), 255, np.uint8), aolp, conv)
        v = st[..., ch].astype(float).mean() - 127.5
        good = np.sign(v) == sign and abs(v) > 100
        print(f"Stokes A={a0:3d}: S{ch} channel {st[..., ch].mean():.0f} {'ok' if good else 'WRONG'}")
        ok &= bool(good)

    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return bool(ok)


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
