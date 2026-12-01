# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct-workflow configuration for the R1 flat velocity task."""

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


_R1_NUM_ACTIONS = 24
_POLICY_DIM = 11 + 3 * _R1_NUM_ACTIONS
_CRITIC_DIM = 26 + 3 * _R1_NUM_ACTIONS


@configclass
class R1VelocityDirectEnvCfg(UnitreeVelocityDirectEnvCfg):
    """Direct configuration matching ``Unitree-R1-Velocity-Flat``."""

    action_space: int = _R1_NUM_ACTIONS
    observation_space: int = _POLICY_DIM
    state_space: int = _CRITIC_DIM

    action_joint_names: list[str] = ["^(?!head_).*"]
    action_scale: dict[str, float] = {
        ".*_hip_pitch.*": 0.15,
        ".*_hip_roll.*": 0.15,
        ".*_hip_yaw.*": 0.15,
        ".*_knee.*": 0.15,
        ".*_ankle_pitch.*": 0.3125,
        ".*_ankle_roll.*": 0.3125,
        "waist_.*": 0.15,
        ".*_shoulder_pitch.*": 0.375,
        ".*_shoulder_roll.*": 0.375,
        ".*_shoulder_yaw.*": 0.4125,
        ".*_elbow.*": 0.4125,
        ".*_wrist_roll.*": 0.4125,
    }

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
class R1VelocityDirectPlayEnvCfg(R1VelocityDirectEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
