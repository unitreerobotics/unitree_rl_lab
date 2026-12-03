from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.string import resolve_matching_names_values

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from .observations import _foot_site_state_w

"""
Joint penalties.
"""


class variable_posture(ManagerTermBase):
    """Reward default-pose tracking with command-dependent per-joint tolerances."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset: Articulation = env.scene[asset_cfg.name]
        self.joint_ids, joint_names = asset.find_joints(asset_cfg.joint_names)

        self.std_standing = self._resolve_std(cfg.params["std_standing"], joint_names, env.device)
        self.std_walking = self._resolve_std(cfg.params["std_walking"], joint_names, env.device)
        self.std_running = self._resolve_std(cfg.params["std_running"], joint_names, env.device)

    @staticmethod
    def _resolve_std(std: dict[str, float], joint_names: list[str], device: str) -> torch.Tensor:
        _, _, values = resolve_matching_names_values(std, joint_names)
        return torch.tensor(values, device=device, dtype=torch.float32)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std_standing: dict[str, float],
        std_walking: dict[str, float],
        std_running: dict[str, float],
        asset_cfg: SceneEntityCfg,
        command_name: str,
        walking_threshold: float = 0.1,
        running_threshold: float = 1.5,
    ) -> torch.Tensor:
        del std_standing, std_walking, std_running
        asset: Articulation = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        speed = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])

        std = torch.where(
            (speed < walking_threshold).unsqueeze(1),
            self.std_standing,
            torch.where((speed < running_threshold).unsqueeze(1), self.std_walking, self.std_running),
        )
        joint_pos = asset.data.joint_pos.torch[:, self.joint_ids]
        default_joint_pos = asset.data.default_joint_pos.torch[:, self.joint_ids]
        return torch.exp(-torch.mean(torch.square(joint_pos - default_joint_pos) / torch.square(std), dim=1))


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the energy used by the robot's joints."""
    asset: Articulation = env.scene[asset_cfg.name]

    qvel = wp.to_torch(asset.data.joint_vel)[:, asset_cfg.joint_ids]
    qfrc = wp.to_torch(asset.data.applied_torque)[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    reward = torch.sum(torch.abs(wp.to_torch(asset.data.joint_pos) - wp.to_torch(asset.data.default_joint_pos)), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


"""
Robot.
"""


def track_linear_velocity(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track commanded planar velocity while suppressing vertical root-link velocity."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    actual = asset.data.root_link_lin_vel_b.torch
    error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1) + 2.0 * torch.square(actual[:, 2])
    return torch.exp(-error / std**2)


def track_angular_velocity(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track commanded yaw rate while suppressing root-link roll and pitch rates."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    actual = asset.data.root_link_ang_vel_b.torch
    error = torch.square(command[:, 2] - actual[:, 2]) + 0.05 * torch.sum(torch.square(actual[:, :2]), dim=1)
    return torch.exp(-error / std**2)


def body_orientation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the horizontal projected-gravity components of a selected body."""
    asset: Articulation = env.scene[asset_cfg.name]
    if isinstance(asset_cfg.body_ids, slice):
        projected_gravity = asset.data.projected_gravity_b.torch
    else:
        body_quat_w = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids, :].squeeze(1)
        gravity_w = torch.tensor((0.0, 0.0, -1.0), device=env.device).expand(env.num_envs, -1)
        projected_gravity = quat_apply_inverse(body_quat_w, gravity_w)
    return torch.sum(torch.square(projected_gravity[:, :2]), dim=1)


def body_angular_velocity_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize roll and pitch angular velocity of a selected body."""
    asset: Articulation = env.scene[asset_cfg.name]
    angular_velocity = asset.data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids, :].squeeze(1)
    return torch.sum(torch.square(angular_velocity[:, :2]), dim=1)


def angular_momentum_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize whole-body angular momentum about the system center of mass."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    mass = asset.data.body_mass.torch[:, body_ids]
    position = asset.data.body_com_pos_w.torch[:, body_ids, :]
    linear_velocity = asset.data.body_com_lin_vel_w.torch[:, body_ids, :]
    angular_velocity = asset.data.body_com_ang_vel_w.torch[:, body_ids, :]
    inertia = asset.data.body_inertia.torch[:, body_ids, :].reshape(env.num_envs, -1, 3, 3)

    center_of_mass = torch.sum(mass.unsqueeze(-1) * position, dim=1) / torch.sum(mass, dim=1, keepdim=True)
    spin_momentum = torch.matmul(inertia, angular_velocity.unsqueeze(-1)).squeeze(-1)
    orbital_momentum = torch.cross(position - center_of_mass.unsqueeze(1), mass.unsqueeze(-1) * linear_velocity, dim=-1)
    angular_momentum = torch.sum(spin_momentum + orbital_momentum, dim=1)
    return torch.sum(torch.square(angular_momentum), dim=1)


def orientation_l2(
    env: ManagerBasedRLEnv, desired_gravity: list[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward the agent for aligning its gravity with the desired gravity vector using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    desired_gravity = torch.tensor(desired_gravity, device=env.device)
    cos_dist = torch.sum(wp.to_torch(asset.data.projected_gravity_b) * desired_gravity, dim=-1)  # cosine distance
    normalized = 0.5 * cos_dist + 0.5  # map from [-1, 1] to [0, 1]
    return torch.square(normalized)


def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - wp.to_torch(asset.data.projected_gravity_b)[:, 2])
    return reward


def joint_position_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, stand_still_scale: float, velocity_threshold: float
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    body_vel = torch.linalg.norm(wp.to_torch(asset.data.root_lin_vel_b)[:, :2], dim=1)
    reward = torch.linalg.norm((wp.to_torch(asset.data.joint_pos) - wp.to_torch(asset.data.default_joint_pos)), dim=1)
    return torch.where(torch.logical_or(cmd > 0.0, body_vel > velocity_threshold), reward, stand_still_scale * reward)


"""
Feet rewards.
"""


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces_w = wp.to_torch(contact_sensor.data.net_forces_w)
    forces_z = torch.abs(net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    # Penalize feet hitting vertical surfaces
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    body_pos_w = wp.to_torch(asset.data.body_pos_w)
    root_pos_w = wp.to_torch(asset.data.root_pos_w)
    body_lin_vel_w = wp.to_torch(asset.data.body_lin_vel_w)
    root_lin_vel_w = wp.to_torch(asset.data.root_lin_vel_w)
    root_quat_w = wp.to_torch(asset.data.root_quat_w)
    cur_footpos_translated = body_pos_w[:, asset_cfg.body_ids, :] - root_pos_w[:, :].unsqueeze(1)
    footpos_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    cur_footvel_translated = body_lin_vel_w[:, asset_cfg.body_ids, :] - root_lin_vel_w[:, :].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footpos_in_body_frame[:, i, :] = quat_apply_inverse(root_quat_w, cur_footpos_translated[:, i, :])
        footvel_in_body_frame[:, i, :] = quat_apply_inverse(root_quat_w, cur_footvel_translated[:, i, :])
    foot_z_target_error = torch.square(footpos_in_body_frame[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(footvel_in_body_frame[:, :, :2], dim=2))
    reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    reward *= torch.clamp(-wp.to_torch(env.scene["robot"].data.projected_gravity_b)[:, 2], 0, 0.7) / 0.7
    return reward


def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(
        tanh_mult * torch.norm(wp.to_torch(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2], dim=2)
    )
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """
    Reward for feet contact when the command is zero.
    """
    # asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = wp.to_torch(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids] > 0

    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    reward = torch.sum(is_contact, dim=-1).float()
    return reward * (command_norm < 0.1)


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    # compute the reward
    last_air_time = wp.to_torch(contact_sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    last_contact_time = wp.to_torch(contact_sensor.data.last_contact_time)[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )


"""
Feet Gait rewards.
"""


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name=None,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = wp.to_torch(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 0.1
    return reward


def feet_gait_normalized(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    threshold: float,
    command_threshold: float,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward phase-matched foot contacts, normalized by the number of feet."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
    offsets = torch.tensor(offset, device=env.device, dtype=global_phase.dtype).view(1, -1)
    is_stance = (global_phase + offsets) % 1.0 < threshold
    reward = (is_stance == is_contact).float().mean(dim=1)

    command = env.command_manager.get_command(command_name)
    command_magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return reward * (command_magnitude > command_threshold)


def feet_clearance_l1(
    env: ManagerBasedRLEnv,
    target_height: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
    site_offsets: tuple[tuple[float, float, float], ...] | None = None,
    relative_to_env_origin: bool = False,
) -> torch.Tensor:
    """Penalize moving feet that deviate from the target world-frame height."""
    foot_pos_w, foot_lin_vel_w = _foot_site_state_w(env, asset_cfg, site_offsets)
    foot_height = foot_pos_w[:, :, 2]
    if relative_to_env_origin:
        foot_height = foot_height - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_speed = torch.linalg.norm(foot_lin_vel_w[:, :, :2], dim=-1)
    cost = torch.sum(torch.abs(foot_height - target_height) * foot_speed, dim=1)

    command = env.command_manager.get_command(command_name)
    command_magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return cost * (command_magnitude > command_threshold)


def feet_slip_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    site_offsets: tuple[tuple[float, float, float], ...] | None = None,
) -> torch.Tensor:
    """Penalize squared planar foot speed while the foot is in contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = (contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0).float()
    _, foot_lin_vel_w = _foot_site_state_w(env, asset_cfg, site_offsets)
    foot_speed_squared = torch.sum(torch.square(foot_lin_vel_w[:, :, :2]), dim=-1)

    command = env.command_manager.get_command(command_name)
    command_magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return torch.sum(foot_speed_squared * in_contact, dim=1) * (command_magnitude > command_threshold)


def soft_landing(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize contact-force magnitude on the first frame of each landing."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt).torch[:, sensor_cfg.body_ids]
    cost = torch.sum(torch.linalg.norm(force, dim=-1) * first_contact.float(), dim=1)

    command = env.command_manager.get_command(command_name)
    command_magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return cost * (command_magnitude > command_threshold)


def joint_deviation_l2_when_standing(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize squared joint displacement from default under a near-zero command."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_error = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    command = env.command_manager.get_command(command_name)
    command_magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return torch.sum(torch.square(joint_error), dim=1) * (command_magnitude <= command_threshold)


"""
Other rewards.
"""


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    # Iterate over all joint pairs
    for joint_pair in env.joint_mirror_joints_cache:
        # Calculate the difference for each pair and add to the total reward
        joint_pos = wp.to_torch(asset.data.joint_pos)
        reward += torch.sum(
            torch.square(joint_pos[:, joint_pair[0][0]] - joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    return reward
