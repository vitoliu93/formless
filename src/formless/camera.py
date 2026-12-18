"""Pinhole camera orbiting a target. World axes: X right, Y up, Z toward the front view."""

from dataclasses import dataclass
from math import cos, isfinite, radians, sin

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Camera:
    """Yaw turns the camera toward +X, pitch lifts it; both in degrees."""

    target: Point
    distance: float
    yaw: float
    pitch: float
    focal: float
    center: tuple[float, float]

    def __post_init__(self):
        if len(self.target) != 3 or len(self.center) != 2:
            raise ValueError("target needs 3 coordinates and center needs 2")
        values = (*self.target, self.distance, self.yaw, self.pitch, self.focal)
        if not all(map(isfinite, (*values, *self.center))):
            raise ValueError("camera parameters must be finite")
        if self.distance <= 0 or self.focal <= 0:
            raise ValueError("distance and focal must be positive")

    def project(self, point: Point) -> Point:
        """Return pixel u, pixel v (down) and depth along the view axis."""
        x, y, z = (p - t for p, t in zip(point, self.target, strict=True))
        yaw, pitch = radians(self.yaw), radians(self.pitch)
        right = x * cos(yaw) - z * sin(yaw)
        ahead = x * sin(yaw) + z * cos(yaw)
        up = y * cos(pitch) - ahead * sin(pitch)
        depth = self.distance - y * sin(pitch) - ahead * cos(pitch)
        if not all(map(isfinite, (right, up, depth))):
            raise ValueError("point must be finite")
        if depth <= self.distance * 1e-9:
            raise ValueError("point must be in front of the camera")
        scale = self.focal / depth
        return self.center[0] + right * scale, self.center[1] - up * scale, depth
