"""Download and extract TUM RGB-D sequences."""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

from scene_pose3d.datasets.tum import SEQUENCES


def download_sequence(name: str, data_root: Path, archive_root: Path) -> Path:
    if name not in SEQUENCES:
        known = ", ".join(sorted(SEQUENCES))
        raise SystemExit(f"unknown sequence {name!r}; expected one of: {known}")
    spec = SEQUENCES[name]
    folder = data_root / spec["folder"]
    if (folder / "rgb.txt").is_file() and (folder / "groundtruth.txt").is_file():
        print(f"already extracted: {folder}")
        return folder
    archive_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    archive = archive_root / spec["archive"]
    if not archive.is_file() or archive.stat().st_size < 1_000_000:
        print(f"downloading {spec['url']}")
        urllib.request.urlretrieve(spec["url"], archive)
    print(f"extracting {archive} -> {data_root}")
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(data_root)
    if not (folder / "rgb.txt").is_file():
        raise SystemExit(f"extraction finished but {folder / 'rgb.txt'} is missing")
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download TUM RGB-D sequences used by ScenePose3D.")
    parser.add_argument(
        "--seq",
        nargs="+",
        default=["fr1_xyz", "fr1_desk", "fr3_walking_xyz"],
        help="Sequence keys",
    )
    parser.add_argument("--data-root", default="data/tum")
    parser.add_argument("--archive-root", default="data/raw")
    args = parser.parse_args(argv)
    for name in args.seq:
        download_sequence(name, Path(args.data_root), Path(args.archive_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
