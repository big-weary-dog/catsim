"""The cat (18 or 31 bodies) as MJCF, from `catsim-gpu-export model`'s JSON (never by hand).

Coordinates are the Rust model's: Y up, the cat facing -Z, gravity along -Y, the floor's top at y = 0. Each
body's frame is its link's origin (its hinge), unrotated at rest, so MuJoCo's hinge angle is the Rust
model's angle from rest and `xpos` is the origin `Aba::states` reports. Shapes collide with the floor only
(the ABA engine has no self-contact). The hinges carry no MuJoCo actuators or damping: the env applies the
PD law's torque, boxed by the Hill caps, through `qfrc_applied` each physics step (see `env.py`).

The ABA drive is implicit: its torque is k(θ_eq − θ) − (c + h·k)·θ̇⁺ at the substep's end rate, which is the
explicit law with the damping c + h·k and an added joint inertia h·(c + h·k) (its armature in the solver).
Each hinge gets that armature at the stance hold's gains.

A joint's passive tissue (the exporter's `passive`: spring k about rest, damper c, armature; the tissue tree's
axial joints) is the engine's implicit −k·θ − (c + h·k)·θ̇: here MuJoCo's own joint stiffness k (explicit, about
the rest angle, qpos0 = 0) and damping c + h·k, which the Euler integrator applies implicitly, plus the
tissue's armature.

A joint with several axes is, in the Rust tree, a chain of massless links at one origin; here it is one body
carrying those joints in the chain's order (MuJoCo composes a body's joints parent first), so no body has
zero mass. A link marked `slide` is a slide joint along its axis.
"""

import json
import sys
from xml.sax.saxutils import quoteattr


def fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def build(model, timestep, solref=(0.005, 1.0), solimp=(0.95, 0.99, 0.001), condim=3, armature=True, terrain=(),
          cone="pyramidal"):
    """The MJCF. `terrain`: half extents (x, y, z) of static boxes on the floor (named terrain<i>), parked far
    away until a world places them. `cone`: MuJoCo's friction cone, "pyramidal" or "elliptic" (round, the game's)."""
    links = model["links"]
    children = {i: [] for i in range(len(links))}
    for i, l in enumerate(links):
        if l["parent"] is not None:
            children[l["parent"]].append(i)
    h = timestep
    out = []

    def joint(l, p):
        arm, extra = 0.0, ""
        if armature and "k" in l:
            k = l["k"]
            c = k * model["hold_damping_s"]
            arm = h * (c + h * k)
        tissue = l.get("passive") or {"k": 0.0, "c": 0.0, "armature": 0.0}
        arm += tissue["armature"]
        if tissue["k"] != 0.0 or tissue["c"] != 0.0:
            extra += f' stiffness="{tissue["k"]:.9g}" damping="{tissue["c"] + h * tissue["k"]:.9g}"'
        if arm > 0.0:
            extra += f' armature="{arm:.9g}"'
        kind = "slide" if l.get("slide") else "hinge"
        out.append(
            f'{p}  <joint name={quoteattr(l["name"])} type="{kind}" axis="{fmt(l["axis"])}" '
            f'range="{l["lo"]:.9g} {l["hi"]:.9g}" limited="true"{extra}/>'
        )

    def body(i, indent, chain=()):
        """Link i's body; `chain` are the massless joint links above it at its origin."""
        l = links[i]
        if l["mass"] <= 0.0:
            (c,) = children[i]  # one axis of a multi-axis joint: its joint goes on the body below
            assert links[c]["origin"] == l["origin"], l["name"]
            body(c, indent, chain + (i,))
            return
        top = links[chain[0]] if chain else l
        parent_origin = links[top["parent"]]["origin"] if top["parent"] is not None else [0, 0, 0]
        pos = sub(l["origin"], parent_origin) if top["parent"] is not None else model["root"]["at"]
        p = " " * indent
        if l["parent"] is None:
            q = model["root"]["rot"]  # x y z w
            quat = f' quat="{fmt([q[3], q[0], q[1], q[2]])}"'
        else:
            quat = ""
        out.append(f'{p}<body name={quoteattr(l["name"])} pos="{fmt(pos)}"{quat}>')
        if l["parent"] is None:
            out.append(f'{p}  <freejoint name="root"/>')
        else:
            for j in chain:
                joint(links[j], p)
            joint(l, p)
        I = l["inertia"]  # column-major 3x3 about the com, root axes (= body axes at rest)
        full = [I[0], I[4], I[8], I[3], I[6], I[7]]  # ixx iyy izz ixy ixz iyz
        out.append(
            f'{p}  <inertial pos="{fmt(sub(l["com"], l["origin"]))}" mass="{l["mass"]:.9g}" '
            f'fullinertia="{fmt(full)}"/>'
        )
        for s, sh in enumerate(l["shapes"]):
            name = f'{l["name"]}.{"paw" if sh["paw"] is not None else s}'
            fr = f'friction="{sh["friction"]:.6g} 0.005 0.0001"'
            common = (
                f'contype="1" conaffinity="0" priority="1" condim="{condim}" {fr} '
                f'solref="{fmt(solref)}" solimp="{fmt(solimp)}"'
            )
            if sh["kind"] == "sphere":
                out.append(
                    f'{p}  <geom name={quoteattr(name)} type="sphere" size="{sh["radius"]:.9g}" '
                    f'pos="{fmt(sh["centre"])}" {common}/>'
                )
            else:
                a, b = sh["a"], sh["b"]
                if sum((x - y) ** 2 for x, y in zip(a, b)) < 1e-12:
                    out.append(
                        f'{p}  <geom name={quoteattr(name)} type="sphere" size="{sh["radius"]:.9g}" '
                        f'pos="{fmt(a)}" {common}/>'
                    )
                else:
                    out.append(
                        f'{p}  <geom name={quoteattr(name)} type="capsule" size="{sh["radius"]:.9g}" '
                        f'fromto="{fmt(a + b)}" {common}/>'
                    )
        for c in children[i]:
            body(c, indent + 2)
        out.append(f"{p}</body>")

    root = [i for i, l in enumerate(links) if l["parent"] is None]
    assert len(root) == 1
    head = f"""<mujoco model="physcat{len([l for l in links if l["mass"] > 0])}">
  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>
  <option timestep="{timestep:.9g}" gravity="0 {-model["gravity"]:.9g} 0" integrator="Euler" cone="{cone}"
          iterations="20" ls_iterations="10">
    <flag energy="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" zaxis="0 1 0" contype="0" conaffinity="1" condim="{condim}"
          friction="{model["floor_friction"]:.6g} 0.005 0.0001" solref="{fmt(solref)}" solimp="{fmt(solimp)}"/>
"""
    out.append(head)
    for i, hs in enumerate(terrain):
        out.append(f'    <geom name="terrain{i}" type="box" size="{fmt(hs)}" pos="{1000.0 + 10.0 * i} -1 1000" '
                   f'contype="0" conaffinity="1" condim="{condim}" friction="{model["floor_friction"]:.6g} 0.005 '
                   f'0.0001" solref="{fmt(solref)}" solimp="{fmt(solimp)}"/>')
    body(root[0], 4)
    out.append("  </worldbody>\n</mujoco>\n")
    return "\n".join(out)


if __name__ == "__main__":
    model = json.load(open(sys.argv[1]))
    hz = model["physics_hz"] * model["substeps"]
    sys.stdout.write(build(model, 1.0 / hz))
