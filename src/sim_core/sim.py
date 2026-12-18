"""MuJoCo simulation wrapper."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mujoco

logger = logging.getLogger(__name__)


class MuJoCoSim:
    """Lightweight wrapper around MuJoCo's MjModel and MjData."""

    def __init__(self, model: mujoco.MjModel) -> None:
        """Initialize simulation state for the given MjModel."""
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(self.model, self.data)
        logger.debug("Initialized MuJoCoSim (nq=%d, nv=%d, nu=%d)", model.nq, model.nv, model.nu)

    @classmethod
    def from_xml_string(cls, xml: str) -> MuJoCoSim:
        """Create a simulator instance from an MJCF XML string."""
        model = mujoco.MjModel.from_xml_string(xml)
        return cls(model)

    @classmethod
    def from_xml_path(cls, path: str | Path) -> MuJoCoSim:
        """Create a simulator instance from an MJCF XML file path."""
        xml_path = Path(path).expanduser().resolve()
        if not xml_path.is_file():
            raise FileNotFoundError(f"Scene file not found: {xml_path}")
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        return cls(model)

    def step(self, n_steps: int = 1) -> dict[str, Any]:
        """Advance the physics simulation by n_steps and return the updated state."""
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
        return self.get_state()

    def reset(self) -> dict[str, Any]:
        """Reset simulation state to initial configuration and return the state."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def set_ctrl(self, ctrl: list[float]) -> None:
        """Set actuator control vector after validating its length."""
        if len(ctrl) != self.model.nu:
            raise ValueError(
                f"Expected control vector of length {self.model.nu}, got {len(ctrl)}"
            )
        self.data.ctrl[:] = ctrl

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the current simulation state."""
        return {
            "time": float(self.data.time),
            "nq": int(self.model.nq),
            "nv": int(self.model.nv),
            "nu": int(self.model.nu),
            "qpos": self.data.qpos.tolist(),
            "qvel": self.data.qvel.tolist(),
        }
