"""MediaPipe Pose body connectivity (33 landmarks)."""

from __future__ import annotations

# Body chain used for masking, tracking display, and 3D rendering.
# Face landmarks stay in the arrays but are not drawn as a dense mesh.
BODY_EDGES: list[tuple[int, int]] = [
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
    (0, 11),
    (0, 12),
]

LEFT_HIP = 23
RIGHT_HIP = 24
JOINT_COUNT = 33
