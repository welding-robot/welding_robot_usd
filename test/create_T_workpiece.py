"""Create a static T-joint fillet-weld workpiece as a USD asset.

Run this file with Isaac Sim's Python launcher, for example:

    /isaac-sim/python.sh welding_robot_usd/test/create_T_workpiece.py --headless

Isaac Sim must be started before importing ``omni`` or ``pxr`` modules.  This
is why ``SimulationApp`` is initialized near the top of the file.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_output = (
        repo_root
        / "src"
        / "welding_robot_description"
        / "weldingrobot"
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
    return parser.parse_args()


args = parse_args()

# This must happen before importing omni.usd, UsdGeom, or any other Kit module.
from isaacsim import SimulationApp


simulation_app = SimulationApp({"headless": args.headless})

try:
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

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
    length = 0.400
    base_width = 0.200
    base_thickness = 0.010
    web_thickness = 0.010
    web_height = 0.100
    weld_leg = 0.006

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
    weld_material = create_material(
        ROOT + "/Materials/WeldMetal", (0.18, 0.20, 0.22), 0.85, 0.22
    )

    def create_box(name, position, size, material):
        cube = UsdGeom.Cube.Define(stage, ROOT + "/" + name)
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        return cube

    # The bottom of the horizontal plate is at Z=0.
    create_box(
        "BasePlate",
        (0.0, 0.0, base_thickness / 2.0),
        (length, base_width, base_thickness),
        steel,
    )

    # The vertical plate is centered on Y=0 and starts at the top of the base.
    create_box(
        "VerticalPlate",
        (0.0, 0.0, base_thickness + web_height / 2.0),
        (length, web_thickness, web_height),
        steel,
    )

    def create_fillet_weld(name, side):
        """Create a triangular-prism fillet weld on one side of the web."""
        y_root = side * web_thickness / 2.0
        y_toe = side * (web_thickness / 2.0 + weld_leg)
        z_root = base_thickness
        z_toe = base_thickness + weld_leg
        x0 = -length / 2.0
        x1 = length / 2.0

        points = [
            Gf.Vec3f(x0, y_root, z_root),
            Gf.Vec3f(x0, y_toe, z_root),
            Gf.Vec3f(x0, y_root, z_toe),
            Gf.Vec3f(x1, y_root, z_root),
            Gf.Vec3f(x1, y_toe, z_root),
            Gf.Vec3f(x1, y_root, z_toe),
        ]
        face_counts = [3, 3, 4, 4, 4]
        face_indices = [
            0, 2, 1,
            3, 4, 5,
            0, 1, 4, 3,
            1, 2, 5, 4,
            2, 0, 3, 5,
        ]

        mesh = UsdGeom.Mesh.Define(stage, ROOT + "/" + name)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr(face_counts)
        mesh.CreateFaceVertexIndicesAttr(face_indices)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)

        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        collision = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        collision.CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(weld_material)
        return mesh

    create_fillet_weld("FilletWeld_PositiveY", +1)
    create_fillet_weld("FilletWeld_NegativeY", -1)

    # Logical weld path for trajectory planning and visual inspection.
    path = UsdGeom.BasisCurves.Define(stage, ROOT + "/WeldPath")
    path.CreateTypeAttr("linear")
    path.CreateCurveVertexCountsAttr([2])
    path.CreatePointsAttr(
        [
            Gf.Vec3f(
                -length / 2.0 + 0.020,
                web_thickness / 2.0,
                base_thickness,
            ),
            Gf.Vec3f(
                length / 2.0 - 0.020,
                web_thickness / 2.0,
                base_thickness,
            ),
        ]
    )
    path.CreateWidthsAttr([0.002])
    path.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.05, 0.02)])

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(output_path)):
        raise RuntimeError(f"Failed to save USD: {output_path}")

    print(f"T-joint created at {ROOT}")
    print(f"USD saved to {output_path}")
finally:
    simulation_app.close()
