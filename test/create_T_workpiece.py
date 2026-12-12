"""Create a static T-joint workpiece and export pose/weld-path assets.

Run this file with Isaac Sim's Python launcher, for example::

    /isaac-sim/python.sh welding_robot_usd/test/create_T_workpiece.py --headless

The generated USD contains only the two steel plates and two separate logical
weld paths. Weld-bead geometry is intentionally not created, because the
plate/web geometry is the CAD model that should be used for pose estimation.
The script also writes plate-only OBJ/STL meshes, a sampled CAD surface cloud
with normals for point-cloud registration, a CSV containing both weld paths,
and JSON frame metadata. Every exported asset uses the same model frame as USD.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    print(repo_root)
    default_output = (
        repo_root
        / "src"
        / "welding_robot_scene"
        / "workpieces"
        / "t_joint_fillet.usd"
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Output USD path (default: %(default)s)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening the Isaac Sim GUI",
    )
    parser.add_argument(
        "--pose-obj",
        type=Path,
        default=None,
        help="Pose-estimation OBJ path (default: next to the USD)",
    )
    parser.add_argument(
        "--pose-stl",
        type=Path,
        default=None,
        help="Pose-estimation STL path (default: next to the USD)",
    )
    parser.add_argument(
        "--pose-cloud-ply",
        type=Path,
        default=None,
        help="Sampled CAD point-cloud PLY with normals (default: next to the USD)",
    )
    parser.add_argument(
        "--model-metadata",
        type=Path,
        default=None,
        help="JSON metadata for model frame, units, components and seams (default: next to the USD)",
    )
    parser.add_argument(
        "--weld-paths-csv",
        type=Path,
        default=None,
        help="CSV path for both weld paths (default: next to the USD)",
    )
    parser.add_argument(
        "--sample-spacing",
        type=float,
        default=0.005,
        help="Weld-path sample spacing in metres (default: %(default)s)",
    )
    parser.add_argument(
        "--pose-cloud-spacing",
        type=float,
        default=0.005,
        help="Approximate surface sample spacing for the registration PLY in metres (default: %(default)s)",
    )
    return parser.parse_args()


def box_mesh(center: tuple[float, float, float], size: tuple[float, float, float]):
    """Return box vertices and outward-wound triangles in the model frame."""
    cx, cy, cz = center
    sx, sy, sz = (component / 2.0 for component in size)
    vertices = [
        (cx - sx, cy - sy, cz - sz),
        (cx + sx, cy - sy, cz - sz),
        (cx + sx, cy + sy, cz - sz),
        (cx - sx, cy + sy, cz - sz),
        (cx - sx, cy - sy, cz + sz),
        (cx + sx, cy - sy, cz + sz),
        (cx + sx, cy + sy, cz + sz),
        (cx - sx, cy + sy, cz + sz),
    ]
    quads = [
        (0, 3, 2, 1),  # bottom (-Z)
        (4, 5, 6, 7),  # top (+Z)
        (0, 1, 5, 4),  # -Y
        (3, 7, 6, 2),  # +Y
        (0, 4, 7, 3),  # -X
        (1, 2, 6, 5),  # +X
    ]
    triangles = []
    for a, b, c, d in quads:
        triangles.extend(((a, b, c), (a, c, d)))
    return vertices, triangles


def write_pose_obj(path: Path, box_specs) -> None:
    """Write a plate-only OBJ with outward face normals, in metres/model frame."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex_offset = 1
    normal_offset = 1
    with path.open("w", encoding="utf-8", newline="\n") as obj:
        obj.write("# T-joint plate-only pose mesh; units: metres; frame: /World/TJoint\n")
        for name, center, size in box_specs:
            vertices, triangles = box_mesh(center, size)
            obj.write(f"o {name}\n")
            for vertex in vertices:
                obj.write("v {:.9g} {:.9g} {:.9g}\n".format(*vertex))
            for ia, ib, ic in triangles:
                normal = triangle_normal(vertices[ia], vertices[ib], vertices[ic])
                obj.write("vn {:.9g} {:.9g} {:.9g}\n".format(*normal))
            for triangle_index, (ia, ib, ic) in enumerate(triangles):
                ni = normal_offset + triangle_index
                obj.write(
                    f"f {vertex_offset + ia}//{ni} {vertex_offset + ib}//{ni} "
                    f"{vertex_offset + ic}//{ni}\n"
                )
            vertex_offset += len(vertices)
            normal_offset += len(triangles)


def triangle_normal(a, b, c):
    """Return a unit outward normal for an outward-wound triangle."""
    ab = tuple(b[i] - a[i] for i in range(3))
    ac = tuple(c[i] - a[i] for i in range(3))
    normal = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    norm = math.sqrt(sum(component * component for component in normal))
    if norm == 0:
        raise ValueError("Pose mesh contains a degenerate triangle")
    return tuple(component / norm for component in normal)


def is_exposed_surface_sample(point, normal, box_specs, owner_index) -> bool:
    """Reject samples whose outward side is covered by another solid box."""
    probe_offset = 1e-7
    probe = tuple(point[i] + probe_offset * normal[i] for i in range(3))
    for other_index, (_, center, size) in enumerate(box_specs):
        if other_index == owner_index:
            continue
        half = tuple(component / 2.0 for component in size)
        if all(
            center[axis] - half[axis] + 1e-9 < probe[axis]
            < center[axis] + half[axis] - 1e-9
            for axis in range(3)
        ):
            return False
    return True


def write_pose_cloud_ply(path: Path, box_specs, spacing: float) -> int:
    """Write deterministic, area-uniform CAD surface samples with face normals."""
    rng = random.Random(0)
    samples = []
    for owner_index, (_, center, size) in enumerate(box_specs):
        vertices, triangles = box_mesh(center, size)
        for ia, ib, ic in triangles:
            a, b, c = vertices[ia], vertices[ib], vertices[ic]
            ab = tuple(b[i] - a[i] for i in range(3))
            ac = tuple(c[i] - a[i] for i in range(3))
            cross = (
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            )
            area = 0.5 * math.sqrt(sum(component * component for component in cross))
            normal = triangle_normal(a, b, c)
            count = max(1, math.ceil(area / (spacing * spacing)))
            for _ in range(count):
                root = math.sqrt(rng.random())
                r = rng.random()
                weights = (1.0 - root, root * (1.0 - r), root * r)
                point = tuple(
                    weights[0] * a[i] + weights[1] * b[i] + weights[2] * c[i]
                    for i in range(3)
                )
                if not is_exposed_surface_sample(point, normal, box_specs, owner_index):
                    continue
                samples.append((*point, *normal))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as ply:
        ply.write("ply\nformat ascii 1.0\n")
        ply.write(f"element vertex {len(samples)}\n")
        for field in ("x", "y", "z", "nx", "ny", "nz"):
            ply.write(f"property float {field}\n")
        ply.write("end_header\n")
        for sample in samples:
            ply.write("{:.9g} {:.9g} {:.9g} {:.9g} {:.9g} {:.9g}\n".format(*sample))
    return len(samples)


def write_pose_stl(path: Path, box_specs) -> None:
    """Write an ASCII STL; STL has no unit metadata, so coordinates are metres."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as stl:
        stl.write("solid t_joint_workpiece_pose\n")
        for _, center, size in box_specs:
            vertices, triangles = box_mesh(center, size)
            for ia, ib, ic in triangles:
                a, b, c = vertices[ia], vertices[ib], vertices[ic]
                ab = tuple(b[i] - a[i] for i in range(3))
                ac = tuple(c[i] - a[i] for i in range(3))
                normal = (
                    ab[1] * ac[2] - ab[2] * ac[1],
                    ab[2] * ac[0] - ab[0] * ac[2],
                    ab[0] * ac[1] - ab[1] * ac[0],
                )
                norm = math.sqrt(sum(component * component for component in normal))
                if norm:
                    normal = tuple(component / norm for component in normal)
                stl.write(
                    "  facet normal {:.9g} {:.9g} {:.9g}\n".format(*normal)
                )
                stl.write("    outer loop\n")
                for vertex in (a, b, c):
                    stl.write(
                        "      vertex {:.9g} {:.9g} {:.9g}\n".format(*vertex)
                    )
                stl.write("    endloop\n  endfacet\n")
        stl.write("endsolid t_joint_workpiece_pose\n")


def write_weld_paths_csv(path: Path, weld_paths, surface_specs) -> None:
    """Write seam curves, tangents and adjacent CAD surface normals in model frame."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seam_id", "point_index", "arc_length_m", "x_m", "y_m", "z_m",
        "tangent_x", "tangent_y", "tangent_z",
        "surface_a_id", "surface_a_nx", "surface_a_ny", "surface_a_nz",
        "surface_b_id", "surface_b_nx", "surface_b_ny", "surface_b_nz",
    ]
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for side_name, points in weld_paths.items():
            spec = surface_specs[side_name]
            arc_length = 0.0
            for index, point in enumerate(points):
                if index:
                    arc_length += math.dist(points[index - 1], point)
                before = points[max(0, index - 1)]
                after = points[min(len(points) - 1, index + 1)]
                tangent = tuple(after[i] - before[i] for i in range(3))
                norm = math.sqrt(sum(component * component for component in tangent))
                if norm == 0:
                    raise ValueError(f"Seam {side_name} has duplicate adjacent points")
                tangent = tuple(component / norm for component in tangent)
                row = {
                    "seam_id": side_name,
                    "point_index": index,
                    "arc_length_m": f"{arc_length:.9g}",
                    "x_m": f"{point[0]:.9g}",
                    "y_m": f"{point[1]:.9g}",
                    "z_m": f"{point[2]:.9g}",
                    "tangent_x": f"{tangent[0]:.9g}",
                    "tangent_y": f"{tangent[1]:.9g}",
                    "tangent_z": f"{tangent[2]:.9g}",
                    "surface_a_id": spec["surface_a_id"],
                    "surface_b_id": spec["surface_b_id"],
                }
                for label, normal in (("surface_a", spec["normal_a"]), ("surface_b", spec["normal_b"])):
                    for axis, value in zip(("nx", "ny", "nz"), normal):
                        row[f"{label}_{axis}"] = f"{value:.9g}"
                writer.writerow(row)


def write_model_metadata(path: Path, box_specs, seam_specs, sample_spacing: float,
                         pose_cloud_spacing: float) -> None:
    """Record the shared CAD/CSV/USD frame and the semantics of seam normals."""
    components = []
    for name, center, size in box_specs:
        half = tuple(value / 2.0 for value in size)
        components.append({
            "id": name,
            "center_m": list(center),
            "size_m": list(size),
            "bounds_min_m": [center[i] - half[i] for i in range(3)],
            "bounds_max_m": [center[i] + half[i] for i in range(3)],
        })
    seams = []
    for seam_id, spec in seam_specs.items():
        seams.append({
            "seam_id": seam_id,
            "surface_a_id": spec["surface_a_id"],
            "surface_a_normal_outward": list(spec["normal_a"]),
            "surface_b_id": spec["surface_b_id"],
            "surface_b_normal_outward": list(spec["normal_b"]),
            "csv_frame": "/World/TJoint",
        })
    metadata = {
        "schema_version": 1,
        "model_frame": {
            "usd_prim": "/World/TJoint",
            "handedness": "right",
            "up_axis": "Z",
            "units": "m",
            "origin": "center of base-plate footprint at its bottom face",
        },
        "pose_mesh": {
            "contains_weld_bead": False,
            "components": components,
            "sample_cloud_spacing_m": pose_cloud_spacing,
        },
        "weld_path": {
            "sample_spacing_m": sample_spacing,
            "normal_convention": "surface normals point outward from each plate",
            "seams": seams,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(metadata, output, indent=2, ensure_ascii=False)
        output.write("\n")


args = parse_args()
print(f"Creating T-joint workpiece with sample spacing {args.sample_spacing} m")

# This must happen before importing omni.usd or pxr modules.
from isaacsim import SimulationApp


simulation_app = SimulationApp({"headless": args.headless})

try:
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    if args.sample_spacing <= 0:
        raise ValueError("--sample-spacing must be greater than zero")
    if args.pose_cloud_spacing <= 0:
        raise ValueError("--pose-cloud-spacing must be greater than zero")

    context = omni.usd.get_context()
    context.new_stage()
    simulation_app.update()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim created no USD stage")

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    ROOT = "/World/TJoint"

    # Dimensions are in metres.
    length = 0.300
    base_width = 0.200
    base_thickness = 0.010
    web_thickness = 0.010
    web_height = 0.100

    # The model frame is /World/TJoint: its origin is at the centre of the
    # plate footprint, and its bottom face is Z=0. These points are also used
    # verbatim by the OBJ/STL and CSV exporters below.
    x_start = -length / 2.0 + 0.020
    x_end = length / 2.0 - 0.020
    sample_count = max(2, math.ceil((x_end - x_start) / args.sample_spacing) + 1)
    weld_paths = {
        "PositiveY": [
            (
                x_start + (x_end - x_start) * i / (sample_count - 1),
                web_thickness / 2.0,
                base_thickness,
            )
            for i in range(sample_count)
        ],
        "NegativeY": [
            (
                x_start + (x_end - x_start) * i / (sample_count - 1),
                -web_thickness / 2.0,
                base_thickness,
            )
            for i in range(sample_count)
        ],
    }
    # Normals are outward normals of the two plate surfaces meeting at each
    # seam. Keep both normals; downstream code can apply process-specific
    # working/travel angles without hard-coding a T-joint orientation rule.
    seam_surface_specs = {
        "PositiveY": {
            "surface_a_id": "BasePlate.Top",
            "normal_a": (0.0, 0.0, 1.0),
            "surface_b_id": "VerticalPlate.PositiveY",
            "normal_b": (0.0, 1.0, 0.0),
        },
        "NegativeY": {
            "surface_a_id": "BasePlate.Top",
            "normal_a": (0.0, 0.0, 1.0),
            "surface_b_id": "VerticalPlate.NegativeY",
            "normal_b": (0.0, -1.0, 0.0),
        },
    }

    box_specs = [
        (
            "BasePlate",
            (0.0, 0.0, base_thickness / 2.0),
            (length, base_width, base_thickness),
        ),
        (
            "VerticalPlate",
            (0.0, 0.0, base_thickness + web_height / 2.0),
            (length, web_thickness, web_height),
        ),
    ]

    UsdGeom.Xform.Define(stage, ROOT)
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    def create_material(path, color, metallic, roughness):
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput(
            "diffuseColor", Sdf.ValueTypeNames.Color3f
        ).Set(Gf.Vec3f(*color))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        return material

    steel = create_material(
        ROOT + "/Materials/Steel", (0.32, 0.35, 0.38), 0.75, 0.32
    )

    def create_box(name, position, size, material):
        cube = UsdGeom.Cube.Define(stage, ROOT + "/" + name)
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        # No RigidBodyAPI is applied: these are static colliders.
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        return cube

    for name, position, size in box_specs:
        create_box(name, position, size, steel)

    # Keep paths as planning data, not weld-bead geometry. Each side is a
    # separate BasisCurves prim so consumers can select one or both seams.
    paths_root = ROOT + "/WeldPaths"
    UsdGeom.Xform.Define(stage, paths_root)
    for side_name, points in weld_paths.items():
        path = UsdGeom.BasisCurves.Define(stage, paths_root + "/" + side_name)
        path.CreateTypeAttr("linear")
        path.CreateCurveVertexCountsAttr([len(points)])
        path.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
        path.CreateWidthsAttr([0.002])
        path.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.05, 0.02)])

    output_path = args.output.expanduser().resolve()
    print(f"Saving USD to {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(output_path)):
        raise RuntimeError(f"Failed to save USD: {output_path}")

    pose_obj_path = (args.pose_obj or output_path.with_name(
        output_path.stem + "_pose.obj"
    )).expanduser().resolve()
    pose_stl_path = (args.pose_stl or output_path.with_name(
        output_path.stem + "_pose.stl"
    )).expanduser().resolve()
    pose_cloud_path = (args.pose_cloud_ply or output_path.with_name(
        output_path.stem + "_pose_cloud.ply"
    )).expanduser().resolve()
    weld_csv_path = (args.weld_paths_csv or output_path.with_name(
        output_path.stem + "_weld_paths.csv"
    )).expanduser().resolve()
    metadata_path = (args.model_metadata or output_path.with_name(
        output_path.stem + "_model.json"
    )).expanduser().resolve()

    write_pose_obj(pose_obj_path, box_specs)
    write_pose_stl(pose_stl_path, box_specs)
    pose_cloud_count = write_pose_cloud_ply(
        pose_cloud_path, box_specs, args.pose_cloud_spacing
    )
    write_weld_paths_csv(weld_csv_path, weld_paths, seam_surface_specs)
    write_model_metadata(
        metadata_path,
        box_specs,
        seam_surface_specs,
        args.sample_spacing,
        args.pose_cloud_spacing,
    )

    print(f"T-joint created at {ROOT}")
    print(f"USD saved to {output_path}")
    print(f"Pose mesh (OBJ) saved to {pose_obj_path}")
    print(f"Pose mesh (STL) saved to {pose_stl_path}")
    print(f"Registration surface cloud (PLY) saved to {pose_cloud_path}")
    print(f"Registration cloud points: {pose_cloud_count}")
    print(f"Separate weld paths (CSV) saved to {weld_csv_path}")
    print(f"Model frame metadata (JSON) saved to {metadata_path}")
    print(f"Weld samples per side: {sample_count}")
finally:
    simulation_app.close()
