#!/usr/bin/env python3
"""Build an authentic ATAL-style (AUV-IITK) parametric CAD model in SolidCraft.

Design inspired by ATAL (AUV-IITK's 3rd-gen RoboSub vehicle):
  - Central machined aluminum pressure hull with bolted end-cap flanges
  - Front optical viewport dome + anodized bezel
  - Open anodized-aluminum octagonal frame & skids with side trim pods
  - Bottom Waterlinked-style DVL puck
  - 8x T200-style shrouded thrusters with motor hubs matching config/thruster_layout.yaml

Generates:
  - atal_auv.sc
  - atal_auv.step
  - auv_chassis.stl, central_hull.stl, trim_pods.stl, camera_dome.stl,
    thruster_ducts.stl, thruster_hubs.stl
"""

import json
import math
import subprocess
from pathlib import Path


def _cyl_centered(center, axis, radius, length, **kwargs):
    axis_map = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
    ax = axis_map[axis.upper()] if isinstance(axis, str) else [float(v) for v in axis]
    norm = math.sqrt(sum(v * v for v in ax))
    u = [v / norm for v in ax]
    base = [round(center[i] - 0.5 * length * u[i], 4) for i in range(3)]
    params = {
        "base": base,
        "axis": [round(v, 6) for v in u],
        "radius": float(radius),
        "height": float(length),
    }
    params.update(kwargs)
    return {"command": "solid.cylinder", "params": params}


def build_solidcraft_script(out_dir: Path) -> list:
    steps = []

    # 1. Editable CAD parameters
    for name, expr, comment in [
        ("frame_len", "450 mm", "AUV chassis length"),
        ("frame_width", "430 mm", "AUV chassis width"),
        ("hull_radius", "76 mm", "Central aluminum hull radius"),
        ("hull_len", "290 mm", "Central aluminum hull length"),
        ("duct_outer_r", "43 mm", "T200 shroud outer radius"),
        ("duct_inner_r", "34 mm", "T200 shroud bore radius"),
    ]:
        steps.append({
            "command": "parameters.add",
            "params": {"name": name, "expression": expr, "comment": comment},
        })

    # 2. Central Machined Aluminum Pressure Hull (`central_hull`)
    steps.append(_cyl_centered(
        [0, 0, 12], "X", 76, 290,
        name="MainAluminumHull",
        body_name="central_hull",
        operation="new",
    ))
    # Front & rear machined flange end-cap rings
    for sx in (-1, 1):
        steps.append(_cyl_centered(
            [sx * 138, 0, 12], "X", 84, 18,
            name=f"EndFlange_{'F' if sx > 0 else 'B'}",
            operation="join",
            targets=["central_hull"],
        ))
        steps.append(_cyl_centered(
            [sx * 60, 0, 12], "X", 80, 10,
            name=f"ClampRing_{'F' if sx > 0 else 'B'}",
            operation="join",
            targets=["central_hull"],
        ))

    # Front Camera Dome (`camera_dome`)
    steps.append({
        "command": "solid.sphere",
        "params": {
            "name": "FrontViewportDome",
            "body_name": "camera_dome",
            "center": [146, 0, 12],
            "radius": 62,
            "operation": "new",
        },
    })

    # 3. Open Anodized Aluminum Exoskeleton Frame (`auv_chassis`)
    # Mid structural deck plate (with central bay cutout for the pressure hull)
    steps.append({
        "command": "solid.box",
        "params": {
            "name": "MidFramePlate",
            "body_name": "auv_chassis",
            "center": [0, 0, -24],
            "length": 440,
            "width": 410,
            "height": 12,
            "operation": "new",
        },
    })
    # Central cutout & weight-relief side cutouts
    steps.append({
        "command": "solid.box",
        "params": {
            "name": "HullBayCutout",
            "center": [0, 0, -24],
            "length": 240,
            "width": 164,
            "height": 20,
            "operation": "cut",
            "targets": ["auv_chassis"],
        },
    })
    for sx in (-1, 1):
        for sy in (-1, 1):
            steps.append({
                "command": "solid.box",
                "params": {
                    "center": [sx * 212, sy * 198, -24],
                    "length": 58,
                    "width": 58,
                    "height": 20,
                    "operation": "cut",
                    "targets": ["auv_chassis"],
                },
            })

    # Risers first (connected to MidFramePlate), then skids, upper rails, handles, bulkheads
    frame_boxes = [
        # 4 lower skid struts (z = -112..-22)
        ([ 160,  160, -67], 18, 18, 90),
        ([ 160, -160, -67], 18, 18, 90),
        ([-160,  160, -67], 18, 18, 90),
        ([-160, -160, -67], 18, 18, 90),
        # 2 lower landing skids
        ([0,  160, -112], 440, 20, 16),
        ([0, -160, -112], 440, 20, 16),
        # 4 upper frame posts (z = -20..+96)
        ([ 145,  148, 38], 18, 18, 116),
        ([ 145, -148, 38], 18, 18, 116),
        ([-145,  148, 38], 18, 18, 116),
        ([-145, -148, 38], 18, 18, 116),
        # 2 upper longitudinal rails
        ([0,  148, 96], 410, 18, 16),
        ([0, -148, 96], 410, 18, 16),
        # Front & rear upper crossbars
        ([ 190, 0, 96], 18, 314, 16),
        ([-190, 0, 96], 18, 314, 16),
        # Top grab-handle rails
        ([0,  75, 116], 210, 12, 12),
        ([0, -75, 116], 210, 12, 12),
        ([ 98,  75, 104], 14, 14, 24),
        ([-98,  75, 104], 14, 14, 24),
        ([ 98, -75, 104], 14, 14, 24),
        ([-98, -75, 104], 14, 14, 24),
        # Hull bulkhead cradles
        ([ 124, 0, 28], 14, 296, 100),
        ([-124, 0, 28], 14, 296, 100),
        # DVL bottom bridge spanning lower skids
        ([0, 0, -108], 100, 336, 12),
    ]
    for center, length, width, height in frame_boxes:
        steps.append({
            "command": "solid.box",
            "params": {
                "center": center,
                "length": length,
                "width": width,
                "height": height,
                "operation": "join",
                "targets": ["auv_chassis"],
            },
        })

    # Circular bulkhead pass-through bore for central hull
    steps.append(_cyl_centered(
        [0, 0, 12], "X", 78, 310,
        name="HullBulkheadBore",
        operation="cut",
        targets=["auv_chassis"],
    ))

    # Bottom Waterlinked-style DVL puck + front bottom camera pod
    steps.append(_cyl_centered(
        [0, 0, -120], "Z", 44, 24,
        name="DVLPuck",
        operation="join",
        targets=["auv_chassis"],
    ))
    steps.append(_cyl_centered(
        [152, 0, -68], "Z", 22, 34,
        name="DownCamPod",
        operation="join",
        targets=["auv_chassis"],
    ))
    # Bridge DownCamPod cleanly to MidFramePlate
    steps.append({
        "command": "solid.box",
        "params": {
            "center": [152, 0, -42],
            "length": 44,
            "width": 54,
            "height": 34,
            "operation": "join",
            "targets": ["auv_chassis"],
        },
    })

    # 4. Upper Lateral Buoyancy/Trim Cylinders (`trim_pods` - sleek cylindrical tubes instead of a block!)
    steps.append(_cyl_centered(
        [0, -135, 76], "X", 34, 320,
        name="TrimPod_R",
        body_name="trim_pods",
        operation="new",
    ))
    steps.append(_cyl_centered(
        [0,  135, 76], "X", 34, 320,
        name="TrimPod_L",
        body_name="trim_pod_l",
        operation="new",
    ))
    steps.append({
        "command": "solid.combine",
        "params": {
            "name": "CombineTrimPods",
            "target": "trim_pods",
            "tools": ["trim_pod_l"],
            "operation": "join",
            "touching": "separate",
        },
    })

    # 5. Eight T200 Thruster Shrouds (`thruster_ducts`) + Motor Hubs (`thruster_hubs`)
    s = 1.0 / math.sqrt(2.0)
    thrusters = [
        ("M1_H_FR", [ 200, -200, 0], [s,  s, 0]),
        ("M2_V_FR", [ 150, -150, 0], [0,  0, 1]),
        ("M3_V_BR", [-150, -150, 0], [0,  0, 1]),
        ("M4_H_BR", [-200, -200, 0], [s, -s, 0]),
        ("M5_H_BL", [-200,  200, 0], [s,  s, 0]),
        ("M6_V_BL", [-150,  150, 0], [0,  0, 1]),
        ("M7_V_FL", [ 150,  150, 0], [0,  0, 1]),
        ("M8_H_FL", [ 200,  200, 0], [s, -s, 0]),
    ]
    duct_names, hub_names = [], []
    for idx, (label, pos, axis) in enumerate(thrusters):
        dname = "thruster_ducts" if idx == 0 else f"duct_{idx+1}"
        hname = "thruster_hubs" if idx == 0 else f"hub_{idx+1}"
        duct_names.append(dname)
        hub_names.append(hname)
        steps.append(_cyl_centered(
            pos, axis, 43, 58,
            name=f"{label}_Shroud",
            body_name=dname,
            operation="new",
        ))
        steps.append(_cyl_centered(
            pos, axis, 34, 66,
            name=f"{label}_Bore",
            operation="cut",
            targets=[dname],
        ))
        steps.append(_cyl_centered(
            pos, axis, 14, 48,
            name=f"{label}_Hub",
            body_name=hname,
            operation="new",
        ))

    steps.append({
        "command": "solid.combine",
        "params": {
            "name": "CombineDucts",
            "target": duct_names[0],
            "tools": duct_names[1:],
            "operation": "join",
            "touching": "separate",
        },
    })
    steps.append({
        "command": "solid.combine",
        "params": {
            "name": "CombineHubs",
            "target": hub_names[0],
            "tools": hub_names[1:],
            "operation": "join",
            "touching": "separate",
        },
    })

    # 6. Realistic Engineering Appearances
    for bodies, color, opacity in [
        (["central_hull"], "#adb6c2", 1.0),    # machined aluminum
        (["auv_chassis"], "#20252d", 1.0),     # dark anodized frame
        (["trim_pods"], "#d97724", 1.0),       # muted AUV rescue-orange trim cylinders
        (["camera_dome"], "#182c40", 0.72),    # optical dome
        (["thruster_ducts"], "#14181f", 1.0),  # matte carbon shrouds
        (["thruster_hubs"], "#2b6cb0", 1.0),   # anodized blue T200 motor bells
    ]:
        steps.append({
            "command": "appearance.assign",
            "params": {"bodies": bodies, "color": color, "opacity": opacity},
        })

    # 7. Export STEP + STL meshes
    steps.append({
        "command": "file.export",
        "params": {"path": str(out_dir / "atal_auv.step"), "format": "step"},
    })
    for body in ["central_hull", "auv_chassis", "trim_pods", "camera_dome", "thruster_ducts", "thruster_hubs"]:
        steps.append({
            "command": "file.export",
            "params": {
                "path": str(out_dir / f"{body}.stl"),
                "format": "stl",
                "bodies": [body],
                "quality": "standard",
            },
        })

    return steps


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove legacy blocky STLs if present
    for old in ["buoyancy_block.stl", "nose_marker.stl", "electronics_hull.stl"]:
        p = out_dir / old
        if p.exists():
            p.unlink()

    steps = build_solidcraft_script(out_dir)
    script_path = out_dir / "solidcraft_build.json"
    with open(script_path, "w") as f:
        json.dump(steps, f, indent=2)

    sc_path = out_dir / "atal_auv.sc"
    cmd = ["solidcraft-cli", "run", str(script_path), "--save", str(sc_path), "--results"]
    print("Building ATAL AUV CAD in SolidCraft...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        raise SystemExit(res.returncode)
    print(f"SolidCraft build succeeded -> {sc_path.name}, atal_auv.step, and STLs.")


if __name__ == "__main__":
    main()
