"""MCP server exposing MuJoCo simulation controls via official MCP SDK v2."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import mujoco
from mcp.server import MCPServer

from sim_core import MuJoCoSim

# Reserve stdout strictly for MCP JSON-RPC over stdio; route all logs to stderr.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_SCENE_PATH = Path(__file__).resolve().parents[2] / "scenes" / "default_scene.xml"

mcp = MCPServer("iron-robotics-sim")

_sim: MuJoCoSim | None = None


def _get_sim() -> MuJoCoSim:
    """Return the active simulator instance, lazy-loading the default scene."""
    global _sim
    if _sim is None:
        logger.info("Loading default scene from %s", DEFAULT_SCENE_PATH)
        _sim = MuJoCoSim.from_xml_path(DEFAULT_SCENE_PATH)
    return _sim


@mcp.tool()
def get_sim_info() -> dict[str, Any]:
    """Return MuJoCo version and the current simulation state."""
    sim = _get_sim()
    return {
        "mujoco_version": mujoco.__version__,
        "state": sim.get_state(),
    }


@mcp.tool()
def load_scene(scene_path: str) -> dict[str, Any]:
    """Load an MJCF/XML scene file into the simulator and return its initial state."""
    global _sim
    logger.info("Loading scene from %s", scene_path)
    _sim = MuJoCoSim.from_xml_path(scene_path)
    return _sim.get_state()


@mcp.tool()
def step_sim(n_steps: int = 1) -> dict[str, Any]:
    """Advance the simulation by n_steps physics steps and return the new state."""
    sim = _get_sim()
    return sim.step(n_steps=n_steps)


@mcp.tool()
def reset_sim() -> dict[str, Any]:
    """Reset the active simulation to its initial state."""
    sim = _get_sim()
    return sim.reset()


def main() -> None:
    """Start the MCP server using stdio transport."""
    logger.info("Starting iron-robotics-sim MCP server (MuJoCo %s)", mujoco.__version__)
    mcp.run()


if __name__ == "__main__":
    main()
