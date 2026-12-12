#!/usr/bin/env python3
"""Visualize exported CAD mesh and weld-path CSV with Open3D.

Example:
  python3 visualize_weld_assets.py model_pose.obj model_weld_paths.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import open3d as o3d


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Exported pose OBJ/STL mesh")
    parser.add_argument("weld_csv", type=Path, help="Exported weld path CSV")
    parser.add_argument("--normal-length", type=float, default=0.025,
                        help="Displayed normal arrow length in metres")
    parser.add_argument("--tangent-length", type=float, default=0.015,
                        help="Displayed tangent arrow length in metres")
    parser.add_argument("--stride", type=int, default=10,
                        help="Draw direction arrows at every Nth CSV point")
    return parser.parse_args()


def vector(row, prefix, axis_separator="_"):
    return np.array(
        [float(row[f"{prefix}{axis_separator}{axis}"]) for axis in "xyz"],
        dtype=float,
    )


def add_arrows(geometries, points, directions, color, length, stride):
    for point, direction in zip(points[::stride], directions[::stride]):
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            continue
        start = point
        end = point + direction / norm * length
        line = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector([start, end]),
            lines=o3d.utility.Vector2iVector([[0, 1]]),
        )
        line.colors = o3d.utility.Vector3dVector([color])
        geometries.append(line)


def main():
    args = parse_args()
    if args.normal_length <= 0 or args.tangent_length <= 0 or args.stride <= 0:
        raise SystemExit("arrow lengths and stride must be positive")

    mesh = o3d.io.read_triangle_mesh(str(args.mesh), enable_post_processing=True)
    if mesh.is_empty() or len(mesh.triangles) == 0:
        raise SystemExit(f"Could not read triangle mesh: {args.mesh}")
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.72, 0.74, 0.78])

    grouped = defaultdict(list)
    with args.weld_csv.open(newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            required = {"seam_id", "point_index", "x_m", "y_m", "z_m",
                        "tangent_x", "tangent_y", "tangent_z",
                        "surface_a_nx", "surface_a_ny", "surface_a_nz",
                        "surface_b_nx", "surface_b_ny", "surface_b_nz"}
            missing = required.difference(row)
            if missing:
                raise SystemExit(f"CSV missing columns: {', '.join(sorted(missing))}")
            grouped[row["seam_id"]].append(row)

    if not grouped:
        raise SystemExit("No weld path rows in CSV")

    geometries = [mesh, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.04)]
    colors = ([0.95, 0.08, 0.05], [0.05, 0.35, 1.0], [0.1, 0.85, 0.2], [1.0, 0.55, 0.0])
    for seam_index, (seam_id, rows) in enumerate(sorted(grouped.items())):
        rows.sort(key=lambda row: int(row["point_index"]))
        positions = np.array([[float(r[f"{axis}_m"]) for axis in "xyz"] for r in rows])
        tangents = np.array([vector(r, "tangent") for r in rows])
        normals_a = np.array([vector(r, "surface_a_n", "") for r in rows])
        normals_b = np.array([vector(r, "surface_b_n", "") for r in rows])

        line = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(positions),
            lines=o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(positions) - 1)]),
        )
        seam_color = colors[seam_index % 2]
        line.colors = o3d.utility.Vector3dVector([seam_color] * max(0, len(positions) - 1))
        points = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(positions))
        points.paint_uniform_color(seam_color)
        geometries.extend((line, points))

        add_arrows(geometries, positions, tangents, [1.0, 0.0, 1.0], args.tangent_length, args.stride)
        add_arrows(geometries, positions, normals_a, colors[2], args.normal_length, args.stride)
        add_arrows(geometries, positions, normals_b, colors[3], args.normal_length, args.stride)

        lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        tangent_norms = np.linalg.norm(tangents, axis=1)
        normal_a_norms = np.linalg.norm(normals_a, axis=1)
        normal_b_norms = np.linalg.norm(normals_b, axis=1)
        if not (np.allclose(tangent_norms, 1.0, atol=1e-4)
                and np.allclose(normal_a_norms, 1.0, atol=1e-4)
                and np.allclose(normal_b_norms, 1.0, atol=1e-4)):
            print(f"WARNING {seam_id}: one or more direction vectors are not unit length")
        print(f"{seam_id}: points={len(rows)}, length={lengths.sum():.4f} m, "
              f"segment range={lengths.min():.4f}..{lengths.max():.4f} m")
        print(f"  surfaces: {rows[0].get('surface_a_id')} / {rows[0].get('surface_b_id')}")
        print(f"  first={positions[0]}, last={positions[-1]}")
        print("  arrows: tangent=magenta, surface A=green, surface B=orange")

    print("Open3D controls: drag to rotate, scroll to zoom, press Q to close.")
    o3d.visualization.draw_geometries(
        geometries,
        window_name="CAD weld paths (magenta tangent, green/orange surface normals)",
        mesh_show_back_face=True,
    )


if __name__ == "__main__":
    main()
