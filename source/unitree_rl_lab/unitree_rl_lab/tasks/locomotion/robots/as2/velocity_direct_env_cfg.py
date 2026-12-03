# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct-workflow configuration for the As2 flat velocity task."""

from __future__ import annotations

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion.direct import UnitreeVelocityDirectEnvCfg

from .velocity_env_cfg import (
    CommandsCfg,
    CurriculumCfg,
    EventCfgPreset,
    ObservationsCfg,
    PhysicsCfg,
    RewardsCfg,
    RobotSceneCfg,
    TerminationsCfg,
)


_AS2_NUM_ACTIONS = 12
_POLICY_DIM = 11 + 3 * _AS2_NUM_ACTIONS
_CRITIC_DIM = 38 + 3 * _AS2_NUM_ACTIONS


@configclass
class As2VelocityDirectEnvCfg(UnitreeVelocityDirectEnvCfg):
    """Direct configuration matching ``Unitree-As2-Velocity-Flat``."""

    action_space: int = _AS2_NUM_ACTIONS
    observation_space: int = _POLICY_DIM
    state_space: int = _CRITIC_DIM
    action_clip: tuple[float, float] | None = (-100.0, 100.0)

    sim: SimulationCfg = SimulationCfg(physics=PhysicsCfg())
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)

    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfgPreset = EventCfgPreset()
    commands: CommandsCfg = CommandsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material

        self.scene.contact_forces.physx.update_period = self.sim.dt
        self.scene.contact_forces.newton.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.observations.critic.height_scan = None
        self.curriculum.terrain_levels = None

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class As2VelocityDirectPlayEnvCfg(As2VelocityDirectEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
