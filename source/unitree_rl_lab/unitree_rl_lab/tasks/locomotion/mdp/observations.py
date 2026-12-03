from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def gait_phase(env: ManagerBasedRLEnv, period: float, command_name: str | None = None) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    if command_name is not None:
        stand_mask = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < 0.1
        phase = torch.where(stand_mask.unsqueeze(1), torch.zeros_like(phase), phase)
    return phase


def joint_pos_rel_with_encoder_bias(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Joint position relative to default with the per-environment encoder bias."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    default_joint_pos = asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    if hasattr(env, "joint_encoder_bias"):
        bias = env.joint_encoder_bias[:, asset_cfg.joint_ids]
    else:
        bias = torch.zeros_like(joint_pos)
    return joint_pos - default_joint_pos + bias


def _foot_site_state_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    site_offsets: tuple[tuple[float, float, float], ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame position and velocity of foot sites attached to selected bodies."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_pos_w = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    body_lin_vel_w = asset.data.body_link_lin_vel_w.torch[:, asset_cfg.body_ids]
    if site_offsets is None:
        return body_pos_w, body_lin_vel_w

    body_quat_w = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    body_ang_vel_w = asset.data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids]
    offset_b = torch.as_tensor(site_offsets, device=env.device, dtype=body_pos_w.dtype)
    offset_b = offset_b.unsqueeze(0).expand(env.num_envs, -1, -1)
    offset_w = quat_apply(body_quat_w, offset_b)
    site_pos_w = body_pos_w + offset_w
    site_lin_vel_w = body_lin_vel_w + torch.cross(body_ang_vel_w, offset_w, dim=-1)
    return site_pos_w, site_lin_vel_w


def foot_height(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    site_offsets: tuple[tuple[float, float, float], ...] | None = None,
) -> torch.Tensor:
    """World-frame heights of selected foot sites."""
    site_pos_w, _ = _foot_site_state_w(env, asset_cfg, site_offsets)
    return site_pos_w[:, :, 2]


def foot_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Current air time of selected feet."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]


def foot_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Binary contact state of selected feet."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return (sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0).float()


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Signed log-scaled foot contact forces."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :].flatten(start_dim=1)
    return torch.sign(forces) * torch.log1p(torch.abs(forces))
