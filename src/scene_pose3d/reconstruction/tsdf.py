"""TSDF fusion with Open3D's voxel-block grid.

Open3D 0.20's legacy ``ScalableTSDFVolume`` integrated frames but extracted an
empty cloud on this machine. The tensor voxel-block grid produces a colored
cloud from the same RGB-D frames, so that is what the pipeline uses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene_pose3d.geometry import Camera, invert_se3


class TSDFFusion:
    def __init__(self, camera: Camera, voxel_length: float, max_depth: float, block_count: int = 12000) -> None:
        import open3d as o3d

        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        self.camera = camera
        self.max_depth = float(max_depth)
        self._o3d = o3d
        self.device = o3d.core.Device("CPU:0")
        self.intrinsic = o3d.core.Tensor(camera.matrix(), dtype=o3d.core.Dtype.Float64)
        self.volume = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
            attr_channels=((1,), (1,), (3,)),
            voxel_size=float(voxel_length),
            block_resolution=16,
            block_count=int(block_count),
            device=self.device,
        )

    def integrate(self, rgb: np.ndarray, depth_u16: np.ndarray, pose_wc: np.ndarray) -> None:
        o3d = self._o3d
        depth_image = o3d.t.geometry.Image(np.ascontiguousarray(depth_u16)).to(self.device)
        color_image = o3d.t.geometry.Image(np.ascontiguousarray(rgb)).to(self.device)
        extrinsic = o3d.core.Tensor(invert_se3(pose_wc), dtype=o3d.core.Dtype.Float64)
        coords = self.volume.compute_unique_block_coordinates(
            depth_image,
            self.intrinsic,
            extrinsic,
            float(self.camera.depth_factor),
            self.max_depth,
        )
        if int(coords.shape[0]) == 0:
            return
        self.volume.integrate(
            coords,
            depth_image,
            color_image,
            self.intrinsic,
            extrinsic,
            float(self.camera.depth_factor),
            self.max_depth,
        )

    def save(self, output_ply: Path) -> tuple[int, int]:
        output_ply = Path(output_ply)
        output_ply.parent.mkdir(parents=True, exist_ok=True)
        o3d = self._o3d
        cloud = self.volume.extract_point_cloud(weight_threshold=0.2)
        positions = cloud.point.positions.numpy()
        legacy = o3d.geometry.PointCloud()
        legacy.points = o3d.utility.Vector3dVector(positions)
        if "colors" in cloud.point and positions.shape[0]:
            legacy.colors = o3d.utility.Vector3dVector(cloud.point.colors.numpy())
        o3d.io.write_point_cloud(str(output_ply), legacy)

        triangle_count = 0
        try:
            mesh = self.volume.extract_triangle_mesh(weight_threshold=0.2)
            vertices = mesh.vertex.positions.numpy()
            triangles = mesh.triangle.indices.numpy()
            legacy_mesh = o3d.geometry.TriangleMesh()
            legacy_mesh.vertices = o3d.utility.Vector3dVector(vertices)
            legacy_mesh.triangles = o3d.utility.Vector3iVector(triangles)
            if "colors" in mesh.vertex and len(vertices):
                legacy_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh.vertex.colors.numpy())
            o3d.io.write_triangle_mesh(str(output_ply.with_name("mesh.ply")), legacy_mesh)
            triangle_count = int(len(triangles))
        except Exception:
            triangle_count = 0
        return int(positions.shape[0]), triangle_count


def load_cloud(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    if len(points) == 0:
        return points.reshape(0, 3), np.zeros((0, 3))
    if colors.size == 0:
        colors = np.full((len(points), 3), 0.7, dtype=np.float64)
    elif float(np.nanmax(colors)) > 1.5:
        colors = colors / 255.0
    return points, np.clip(colors, 0.0, 1.0)
