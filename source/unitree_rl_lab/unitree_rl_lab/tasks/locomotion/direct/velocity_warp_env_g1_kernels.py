# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1-specific fused Warp reward kernel."""

from __future__ import annotations

import warp as wp

from .warp_kernels.velocity_rewards import (
    _reward_action_rate_l2,
    _reward_angular_momentum_l2,
    _reward_body_angular_velocity,
    _reward_body_orientation_l2,
    _reward_feet_clearance_l1,
    _reward_feet_gait_normalized,
    _reward_feet_slip_l2,
    _reward_is_terminated,
    _reward_joint_acc_l2,
    _reward_joint_pos_limits,
    _reward_soft_landing,
    _reward_stand_still,
    _reward_track_angular_velocity,
    _reward_track_linear_velocity,
    _reward_variable_posture,
)


@wp.kernel
def compute_rewards_kernel(
    root_lin_vel_b: wp.array(dtype=wp.vec3f),
    root_ang_vel_b: wp.array(dtype=wp.vec3f),
    body_quat_w: wp.array2d(dtype=wp.quatf),
    body_ang_vel_w: wp.array2d(dtype=wp.vec3f),
    body_mass: wp.array2d(dtype=wp.float32),
    body_inertia: wp.array3d(dtype=wp.float32),
    body_com_pos_w: wp.array2d(dtype=wp.vec3f),
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    joint_pos: wp.array2d(dtype=wp.float32),
    joint_acc: wp.array2d(dtype=wp.float32),
    default_joint_pos: wp.array2d(dtype=wp.float32),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    raw_actions: wp.array2d(dtype=wp.float32),
    prev_actions: wp.array2d(dtype=wp.float32),
    commands: wp.array2d(dtype=wp.float32),
    reset_terminated: wp.array(dtype=wp.bool),
    pose_std_standing: wp.array(dtype=wp.float32),
    pose_std_walking: wp.array(dtype=wp.float32),
    pose_std_running: wp.array(dtype=wp.float32),
    torso_body_id: wp.int32,
    num_bodies: wp.int32,
    num_joints: wp.int32,
    step_dt: wp.float32,
    rew_track_linear_velocity: wp.float32,
    track_linear_velocity_std_sq: wp.float32,
    rew_track_angular_velocity: wp.float32,
    track_angular_velocity_std_sq: wp.float32,
    rew_body_orientation_l2: wp.float32,
    rew_pose: wp.float32,
    pose_walking_threshold: wp.float32,
    pose_running_threshold: wp.float32,
    rew_body_ang_vel: wp.float32,
    rew_angular_momentum: wp.float32,
    rew_is_terminated: wp.float32,
    rew_joint_acc_l2: wp.float32,
    rew_joint_pos_limits: wp.float32,
    rew_action_rate_l2: wp.float32,
    rewards: wp.array(dtype=wp.float32),
    track_linear_velocity_step: wp.array(dtype=wp.float32),
    track_angular_velocity_step: wp.array(dtype=wp.float32),
    reward_terms_step: wp.array2d(dtype=wp.float32),
):
    env_id = wp.tid()
    total = wp.float32(0.0)

    value = _reward_track_linear_velocity(
        env_id, root_lin_vel_b, commands, track_linear_velocity_std_sq
    ) * rew_track_linear_velocity * step_dt
    reward_terms_step[env_id, 0] = value
    track_linear_velocity_step[env_id] = value
    total += value

    value = _reward_track_angular_velocity(
        env_id, root_ang_vel_b, commands, track_angular_velocity_std_sq
    ) * rew_track_angular_velocity * step_dt
    reward_terms_step[env_id, 1] = value
    track_angular_velocity_step[env_id] = value
    total += value

    value = _reward_body_orientation_l2(env_id, body_quat_w, torso_body_id) * rew_body_orientation_l2 * step_dt
    reward_terms_step[env_id, 2] = value
    total += value

    value = _reward_variable_posture(
        env_id,
        joint_pos,
        default_joint_pos,
        commands,
        pose_std_standing,
        pose_std_walking,
        pose_std_running,
        pose_walking_threshold,
        pose_running_threshold,
        num_joints,
    ) * rew_pose * step_dt
    reward_terms_step[env_id, 3] = value
    total += value

    value = _reward_body_angular_velocity(env_id, body_ang_vel_w, torso_body_id) * rew_body_ang_vel * step_dt
    reward_terms_step[env_id, 4] = value
    total += value

    value = _reward_angular_momentum_l2(
        env_id, body_mass, body_inertia, body_com_pos_w, body_com_vel_w, num_bodies
    ) * rew_angular_momentum * step_dt
    reward_terms_step[env_id, 5] = value
    total += value

    value = _reward_is_terminated(env_id, reset_terminated) * rew_is_terminated * step_dt
    reward_terms_step[env_id, 6] = value
    total += value

    value = _reward_joint_acc_l2(env_id, joint_acc, num_joints) * rew_joint_acc_l2 * step_dt
    reward_terms_step[env_id, 7] = value
    total += value

    value = _reward_joint_pos_limits(
        env_id, joint_pos, soft_joint_pos_limits, num_joints
    ) * rew_joint_pos_limits * step_dt
    reward_terms_step[env_id, 8] = value
    total += value

    value = _reward_action_rate_l2(
        env_id, raw_actions, prev_actions, num_joints
    ) * rew_action_rate_l2 * step_dt
    reward_terms_step[env_id, 9] = value
    total += value

    rewards[env_id] = total


@wp.kernel
def add_contact_rewards_kernel(
    episode_length_buf: wp.array(dtype=wp.int32),
    commands: wp.array2d(dtype=wp.float32),
    current_contact_time: wp.array2d(dtype=wp.float32),
    net_forces_w: wp.array2d(dtype=wp.vec3f),
    body_pos_w: wp.array2d(dtype=wp.vec3f),
    body_quat_w: wp.array2d(dtype=wp.quatf),
    body_lin_vel_w: wp.array2d(dtype=wp.vec3f),
    body_ang_vel_w: wp.array2d(dtype=wp.vec3f),
    env_origins: wp.array(dtype=wp.vec3f),
    joint_pos: wp.array2d(dtype=wp.float32),
    default_joint_pos: wp.array2d(dtype=wp.float32),
    foot_body_ids: wp.array(dtype=wp.int32),
    foot_phase_offsets: wp.array(dtype=wp.float32),
    foot_site_offsets: wp.array(dtype=wp.vec3f),
    num_feet: wp.int32,
    num_joints: wp.int32,
    step_dt: wp.float32,
    gait_period: wp.float32,
    gait_threshold: wp.float32,
    gait_command_threshold: wp.float32,
    command_threshold: wp.float32,
    feet_clearance_target_height: wp.float32,
    rew_foot_gait: wp.float32,
    rew_foot_clearance: wp.float32,
    rew_foot_slip: wp.float32,
    rew_soft_landing: wp.float32,
    rew_stand_still: wp.float32,
    rewards: wp.array(dtype=wp.float32),
    reward_terms_step: wp.array2d(dtype=wp.float32),
):
    env_id = wp.tid()
    total = rewards[env_id]

    value = _reward_feet_gait_normalized(
        env_id,
        episode_length_buf,
        commands,
        current_contact_time,
        foot_body_ids,
        foot_phase_offsets,
        num_feet,
        step_dt,
        gait_period,
        gait_threshold,
        gait_command_threshold,
    ) * rew_foot_gait * step_dt
    reward_terms_step[env_id, 10] = value
    total += value

    value = _reward_feet_clearance_l1(
        env_id,
        commands,
        body_pos_w,
        body_quat_w,
        body_lin_vel_w,
        body_ang_vel_w,
        env_origins,
        foot_body_ids,
        foot_site_offsets,
        num_feet,
        feet_clearance_target_height,
        command_threshold,
    ) * rew_foot_clearance * step_dt
    reward_terms_step[env_id, 11] = value
    total += value

    value = _reward_feet_slip_l2(
        env_id,
        commands,
        current_contact_time,
        body_pos_w,
        body_quat_w,
        body_lin_vel_w,
        body_ang_vel_w,
        foot_body_ids,
        foot_site_offsets,
        num_feet,
        command_threshold,
    ) * rew_foot_slip * step_dt
    reward_terms_step[env_id, 12] = value
    total += value

    value = _reward_soft_landing(
        env_id,
        commands,
        current_contact_time,
        net_forces_w,
        foot_body_ids,
        num_feet,
        step_dt,
        command_threshold,
    ) * rew_soft_landing * step_dt
    reward_terms_step[env_id, 13] = value
    total += value

    value = _reward_stand_still(
        env_id, commands, joint_pos, default_joint_pos, num_joints, command_threshold
    ) * rew_stand_still * step_dt
    reward_terms_step[env_id, 14] = value
    total += value

    rewards[env_id] = total
