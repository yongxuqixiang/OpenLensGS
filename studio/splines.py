"""Smooth camera + optical parameter keyframe spline interpolation for OpenLensGS Studio & MP4 exporter.

Supports Catmull-Rom cubic splines on camera orbit/pose (with shortest-arc yaw unwrapping) and
physically linear diopter (1/focus_dist) interpolation so focus pulls feel cinematographically smooth
across both close-up macro and infinity distances.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence


@dataclass
class OpticalKeyframe:
    """Single camera + physical lens keyframe."""
    t: float = 0.0                    # normalized time in [0, 1] or seconds (auto-normalized on eval)
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    dolly: float = 1.0                # orbit distance multiplier (>0)
    pan_x: float = 0.0
    pan_y: float = 0.0
    focal_mm: float = 50.0
    focus_dist: float = 2.0           # meters (>0.05)
    f_number: float = 1.8
    exposure: float = 1.0
    lens_preset: str = "canon_ef50_f18"
    iris_blades: int = 0              # 0 = circular, else 5/6/7/9
    split_mode: str = "single"        # single | split
    split_left: str = "depth25d"      # pinhole | depth25d | openlens
    split_right: str = "openlens"     # pinhole | depth25d | openlens
    split_pos: float = 0.5

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OpticalKeyframe":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        clean = {k: v for k, v in d.items() if k in valid}
        return cls(**clean)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def ease_time(u: float, mode: str = "smoothstep") -> float:
    u = max(0.0, min(1.0, float(u)))
    if mode == "linear":
        return u
    if mode == "ease_in_out":
        return 0.5 - 0.5 * math.cos(math.pi * u)
    # Default: quintic smootherstep (C2 continuous acceleration!)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _catmull_rom(p0: float, p1: float, p2: float, p3: float, s: float) -> float:
    """Centripetal-like damped Catmull-Rom segment between p1 (s=0) and p2 (s=1)."""
    s2 = s * s
    s3 = s2 * s
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * s
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * s2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * s3
    )


def _unwrap_angles_deg(angles: Sequence[float]) -> List[float]:
    if not angles:
        return []
    out = [float(angles[0])]
    for a in angles[1:]:
        prev = out[-1]
        diff = ((float(a) - prev + 180.0) % 360.0) - 180.0
        out.append(prev + diff)
    return out


def interpolate_keyframes(
    keyframes: Sequence[OpticalKeyframe],
    num_frames: int,
    easing: str = "smoothstep",
    loop: bool = False,
) -> List[OpticalKeyframe]:
    """Sample `num_frames` smooth interpolated keyframes along a multi-keyframe optical trajectory.

    - Angles (`yaw_deg`) are unwrapped along shortest arc.
    - Focus distance is interpolated in inverse-depth diopters (1 / z) so rack-focus velocity is
      optically constant in Circle-of-Confusion radius!
    - Aperture `f_number`, `focal_mm`, `dolly`, and `exposure` are interpolated in log-space so
      f-stops (`f/1.4 -> f/2.8 -> f/5.6`) and focal zooms (`35 -> 70 -> 140mm`) advance at constant
      perceptual stops!
    """
    kfs = list(keyframes)
    if not kfs:
        raise ValueError("At least 1 keyframe is required")
    if len(kfs) == 1 or num_frames <= 1:
        return [OpticalKeyframe(**kfs[0].to_dict()) for _ in range(max(1, num_frames))]

    if loop:
        # Close trajectory seamlessly back to keyframe 0
        kfs = kfs + [OpticalKeyframe(**kfs[0].to_dict())]

    n = len(kfs)
    # Assign uniform or explicit monotonic knot times in [0, 1]
    ts = [float(k.t) for k in kfs]
    if max(ts) - min(ts) < 1e-6 or any(ts[i + 1] <= ts[i] for i in range(n - 1)):
        ts = [i / float(n - 1) for i in range(n)]
    else:
        t0, t1 = ts[0], ts[-1]
        ts = [(x - t0) / (t1 - t0) for x in ts]

    yaws = _unwrap_angles_deg([k.yaw_deg for k in kfs])
    pitches = [float(k.pitch_deg) for k in kfs]
    log_dolly = [math.log(max(float(k.dolly), 1e-3)) for k in kfs]
    pan_x = [float(k.pan_x) for k in kfs]
    pan_y = [float(k.pan_y) for k in kfs]
    log_focal = [math.log(max(float(k.focal_mm), 8.0)) for k in kfs]
    diopter = [1.0 / max(float(k.focus_dist), 0.05) for k in kfs]
    log_fnum = [math.log(max(float(k.f_number), 0.7)) for k in kfs]
    log_exp = [math.log(max(float(k.exposure), 1e-4)) for k in kfs]
    split_pos = [float(k.split_pos) for k in kfs]

    def sample_curve(vals: List[float], seg: int, s: float) -> float:
        i0 = (seg - 1) % (n - 1) if loop else max(0, seg - 1)
        i1 = seg
        i2 = seg + 1
        i3 = (seg + 2) % (n - 1) if loop else min(n - 1, seg + 2)
        return _catmull_rom(vals[i0], vals[i1], vals[i2], vals[i3], s)

    out: List[OpticalKeyframe] = []
    denom = float(num_frames) if loop else float(num_frames - 1)
    for fi in range(num_frames):
        u_raw = fi / max(denom, 1.0)
        u = u_raw if loop else ease_time(u_raw, easing)
        # Find active segment [seg, seg+1]
        seg = 0
        for j in range(n - 1):
            if u <= ts[j + 1] or j == n - 2:
                seg = j
                break
        dt = max(ts[seg + 1] - ts[seg], 1e-8)
        s = max(0.0, min(1.0, (u - ts[seg]) / dt))

        z_inv = max(sample_curve(diopter, seg, s), 1e-4)
        base_kf = kfs[seg] if s < 0.5 else kfs[seg + 1]
        out.append(
            OpticalKeyframe(
                t=u_raw,
                yaw_deg=sample_curve(yaws, seg, s),
                pitch_deg=max(-85.0, min(85.0, sample_curve(pitches, seg, s))),
                dolly=max(0.15, min(8.0, math.exp(sample_curve(log_dolly, seg, s)))),
                pan_x=sample_curve(pan_x, seg, s),
                pan_y=sample_curve(pan_y, seg, s),
                focal_mm=max(12.0, min(300.0, math.exp(sample_curve(log_focal, seg, s)))),
                focus_dist=max(0.08, min(2000.0, 1.0 / z_inv)),
                f_number=max(0.95, min(22.0, math.exp(sample_curve(log_fnum, seg, s)))),
                exposure=max(0.01, min(20.0, math.exp(sample_curve(log_exp, seg, s)))),
                lens_preset=base_kf.lens_preset,
                iris_blades=base_kf.iris_blades,
                split_mode=base_kf.split_mode,
                split_left=base_kf.split_left,
                split_right=base_kf.split_right,
                split_pos=max(0.0, min(1.0, sample_curve(split_pos, seg, s))),
            )
        )
    return out
