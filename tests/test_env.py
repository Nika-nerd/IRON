"""Smoke tests for the IRON MuJoCo + MCP simulator environment."""

from __future__ import annotations

from pathlib import Path

import mujoco

XML = """
<mujoco model="smoke_box">
  <option gravity="0 0 -9.81" timestep="0.01"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
""".strip()


def test_mujoco_smoke() -> None:
    """Create a simple MuJoCo model from XML, step 10 times, and print results."""
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    z0 = float(data.qpos[2])
    for _ in range(10):
        mujoco.mj_step(model, data)
    z1 = float(data.qpos[2])

    print(
        f"MuJoCo version: {mujoco.__version__} | "
        f"time={data.time:.4f}s | z0={z0:.4f} -> z1={z1:.4f} | "
        f"qpos={data.qpos.tolist()}"
    )

    assert data.time > 0.0
    assert z1 < z0


def test_project_imports_and_mcp_server() -> None:
    """Verify required packages, sim_core wrapper, default scene, and MCPServer."""
    import numpy as np
    from mcp.server import MCPServer
    from PIL import Image

    from mcp_server.server import mcp
    from sim_core import MuJoCoSim

    assert np.__version__
    assert Image.__name__ == "PIL.Image"
    assert isinstance(mcp, MCPServer)

    scene_path = Path(__file__).resolve().parents[1] / "scenes" / "default_scene.xml"
    sim = MuJoCoSim.from_xml_path(scene_path)
    z0 = sim.get_state()["qpos"][2]
    state = sim.step(n_steps=10)

    assert state["time"] > 0.0
    assert state["qpos"][2] < z0


if __name__ == "__main__":
    test_mujoco_smoke()
    test_project_imports_and_mcp_server()
