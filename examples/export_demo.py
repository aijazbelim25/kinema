"""Export the Python robot definitions into the HTML demo.

The demo must never drift from the library, so instead of hand-copying link
lengths into JavaScript this script serialises the real ``SerialChain`` objects
and injects them into ``demo/template.html`` to produce ``demo/index.html``.

Usage::

    python examples/export_demo.py
"""

from __future__ import annotations

import json
import pathlib

from kinema.robots import (
    cartesian_xyz,
    franka_panda_7dof,
    planar_2r,
    planar_3r,
    puma560,
    scara,
    spatial_3r,
    ur5,
)

ROBOTS = {
    "ur5": ur5,
    "puma560": puma560,
    "panda_7dof": franka_panda_7dof,
    "scara": scara,
    "spatial_3r": spatial_3r,
    "planar_2r": planar_2r,
    "planar_3r": planar_3r,
    "cartesian_xyz": cartesian_xyz,
}


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    template = root / "demo" / "template.html"
    out = root / "demo" / "index.html"

    data = {}
    for key, factory in ROBOTS.items():
        chain = factory()
        d = chain.to_dict()
        d["key"] = key
        data[key] = d

    blob = json.dumps(data, indent=2)
    html = template.read_text(encoding="utf-8")
    if "__ROBOT_DATA__" not in html:
        raise SystemExit("template is missing the __ROBOT_DATA__ placeholder")

    html = html.replace("__ROBOT_DATA__", blob)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(html) / 1024:.1f} KiB)")
    print(f"robots: {', '.join(ROBOTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
