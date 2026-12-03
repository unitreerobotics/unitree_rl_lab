# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp reward functions for G1 velocity tracking."""

from __future__ import annotations

import warp as wp


@wp.func
def _command_magnitude(env_id: wp.int32, commands: wp.array2d(dtype=wp.float32)) -> wp.float32:
    x = commands[env_id, 0]
    y = commands[env_id, 1]
    return wp.sqrt(x * x + y * y) + wp.abs(commands[env_id, 2])


@wp.func
def _reward_track_linear_velocity(
    env_id: wp.int32,
    root_lin_vel_b: wp.array(dtype=wp.vec3f),
    commands: wp.array2d(dtype=wp.float32),
    std_sq: wp.float32,
) -> wp.float32:
    actual = root_lin_vel_b[env_id]
    dx = commands[env_id, 0] - actual[0]
    dy = commands[env_id, 1] - actual[1]
    error = dx * dx + dy * dy + wp.float32(2.0) * actual[2] * actual[2]
    return wp.exp(-error / std_sq)


@wp.func
def _reward_track_angular_velocity(
    env_id: wp.int32,
    root_ang_vel_b: wp.array(dtype=wp.vec3f),
    commands: wp.array2d(dtype=wp.float32),
    std_sq: wp.float32,
) -> wp.float32:
    actual = root_ang_vel_b[env_id]
    dz = commands[env_id, 2] - actual[2]
    error = dz * dz + wp.float32(0.05) * (actual[0] * actual[0] + actual[1] * actual[1])
    return wp.exp(-error / std_sq)


@wp.func
def _reward_body_orientation_l2(
    env_id: wp.int32,
    body_quat_w: wp.array2d(dtype=wp.quatf),
    body_id: wp.int32,
) -> wp.float32:
    gravity_b = wp.quat_rotate_inv(body_quat_w[env_id, body_id], wp.vec3f(0.0, 0.0, -1.0))
    return gravity_b[0] * gravity_b[0] + gravity_b[1] * gravity_b[1]


@wp.func
def _reward_variable_posture(
    env_id: wp.int32,
    joint_pos: wp.array2d(dtype=wp.float32),
    default_joint_pos: wp.array2d(dtype=wp.float32),
    commands: wp.array2d(dtype=wp.float32),
    std_standing: wp.array(dtype=wp.float32),
    std_walking: wp.array(dtype=wp.float32),
    std_running: wp.array(dtype=wp.float32),
    walking_threshold: wp.float32,
    running_threshold: wp.float32,
    num_joints: wp.int32,
) -> wp.float32:
    speed = _command_magnitude(env_id, commands)
    total = wp.float32(0.0)
    for j in range(num_joints):
        std = std_running[j]
        if speed < walking_threshold:
            std = std_standing[j]
        elif speed < running_threshold:
            std = std_walking[j]
        error = (joint_pos[env_id, j] - default_joint_pos[env_id, j]) / std
        total += error * error
    return wp.exp(-total / wp.float32(num_joints))


@wp.func
def _reward_body_angular_velocity(
    env_id: wp.int32,
    body_ang_vel_w: wp.array2d(dtype=wp.vec3f),
    body_id: wp.int32,
) -> wp.float32:
    value = body_ang_vel_w[env_id, body_id]
    return value[0] * value[0] + value[1] * value[1]


@wp.func
def _reward_angular_momentum_l2(
    env_id: wp.int32,
    body_mass: wp.array2d(dtype=wp.float32),
    body_inertia: wp.array3d(dtype=wp.float32),
    body_com_pos_w: wp.array2d(dtype=wp.vec3f),
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    num_bodies: wp.int32,
) -> wp.float32:
    total_mass = wp.float32(0.0)
    weighted_com = wp.vec3f(0.0, 0.0, 0.0)
    for body_id in range(num_bodies):
        mass = body_mass[env_id, body_id]
        total_mass += mass
        weighted_com += mass * body_com_pos_w[env_id, body_id]
    center = weighted_com / total_mass

    momentum = wp.vec3f(0.0, 0.0, 0.0)
    for body_id in range(num_bodies):
        spatial_vel = body_com_vel_w[env_id, body_id]
        linear = wp.spatial_top(spatial_vel)
        angular = wp.spatial_bottom(spatial_vel)
        spin = wp.vec3f(
            body_inertia[env_id, body_id, 0] * angular[0]
            + body_inertia[env_id, body_id, 1] * angular[1]
            + body_inertia[env_id, body_id, 2] * angular[2],
            body_inertia[env_id, body_id, 3] * angular[0]
            + body_inertia[env_id, body_id, 4] * angular[1]
            + body_inertia[env_id, body_id, 5] * angular[2],
            body_inertia[env_id, body_id, 6] * angular[0]
            + body_inertia[env_id, body_id, 7] * angular[1]
            + body_inertia[env_id, body_id, 8] * angular[2],
        )
        orbital = wp.cross(
            body_com_pos_w[env_id, body_id] - center,
            body_mass[env_id, body_id] * linear,
        )
        momentum += spin + orbital
    return wp.dot(momentum, momentum)


@wp.func
def _reward_is_terminated(env_id: wp.int32, reset_terminated: wp.array(dtype=wp.bool)) -> wp.float32:
    if reset_terminated[env_id]:
        return wp.float32(1.0)
    return wp.float32(0.0)


@wp.func
def _reward_joint_acc_l2(
    env_id: wp.int32,
    joint_acc: wp.array2d(dtype=wp.float32),
    num_joints: wp.int32,
) -> wp.float32:
    total = wp.float32(0.0)
    for j in range(num_joints):
        value = joint_acc[env_id, j]
        total += value * value
    return total


@wp.func
def _reward_joint_pos_limits(
    env_id: wp.int32,
    joint_pos: wp.array2d(dtype=wp.float32),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    num_joints: wp.int32,
) -> wp.float32:
    total = wp.float32(0.0)
    for j in range(num_joints):
        limits = soft_joint_pos_limits[env_id, j]
        value = joint_pos[env_id, j]
        if value < limits[0]:
            total += limits[0] - value
        elif value > limits[1]:
            total += value - limits[1]
    return total


@wp.func
def _reward_action_rate_l2(
    env_id: wp.int32,
    raw_actions: wp.array2d(dtype=wp.float32),
    prev_actions: wp.array2d(dtype=wp.float32),
    num_joints: wp.int32,
) -> wp.float32:
    total = wp.float32(0.0)
    for j in range(num_joints):
        value = raw_actions[env_id, j] - prev_actions[env_id, j]
        total += value * value
    return total


@wp.func
def _reward_feet_gait_normalized(
    env_id: wp.int32,
    episode_length_buf: wp.array(dtype=wp.int32),
    commands: wp.array2d(dtype=wp.float32),
    current_contact_time: wp.array2d(dtype=wp.float32),
    foot_body_ids: wp.array(dtype=wp.int32),
    foot_phase_offsets: wp.array(dtype=wp.float32),
    num_feet: wp.int32,
    step_dt: wp.float32,
    period: wp.float32,
    threshold: wp.float32,
    command_threshold: wp.float32,
) -> wp.float32:
    if _command_magnitude(env_id, commands) <= command_threshold:
        return wp.float32(0.0)
    global_phase = wp.float32(episode_length_buf[env_id]) * step_dt / period
    matched = wp.float32(0.0)
    for foot_idx in range(num_feet):
        phase = global_phase + foot_phase_offsets[foot_idx]
        phase -= wp.floor(phase)
        is_stance = phase < threshold
        is_contact = current_contact_time[env_id, foot_body_ids[foot_idx]] > 0.0
        if is_stance == is_contact:
            matched += 1.0
    return matched / wp.float32(num_feet)


@wp.func
def _site_state_w(
    env_id: wp.int32,
    foot_idx: wp.int32,
    body_pos_w: wp.array2d(dtype=wp.vec3f),
    body_quat_w: wp.array2d(dtype=wp.quatf),
    body_lin_vel_w: wp.array2d(dtype=wp.vec3f),
    body_ang_vel_w: wp.array2d(dtype=wp.vec3f),
    foot_body_ids: wp.array(dtype=wp.int32),
    site_offsets: wp.array(dtype=wp.vec3f),
) -> wp.spatial_vectorf:
    body_id = foot_body_ids[foot_idx]
    offset_w = wp.quat_rotate(body_quat_w[env_id, body_id], site_offsets[foot_idx])
    position = body_pos_w[env_id, body_id] + offset_w
    velocity = body_lin_vel_w[env_id, body_id] + wp.cross(body_ang_vel_w[env_id, body_id], offset_w)
    return wp.spatial_vectorf(
        position[0], position[1], position[2], velocity[0], velocity[1], velocity[2]
    )


@wp.func
def _reward_feet_clearance_l1(
    env_id: wp.int32,
    commands: wp.array2d(dtype=wp.float32),
    body_pos_w: wp.array2d(dtype=wp.vec3f),
    body_quat_w: wp.array2d(dtype=wp.quatf),
    body_lin_vel_w: wp.array2d(dtype=wp.vec3f),
    body_ang_vel_w: wp.array2d(dtype=wp.vec3f),
    env_origins: wp.array(dtype=wp.vec3f),
    foot_body_ids: wp.array(dtype=wp.int32),
    site_offsets: wp.array(dtype=wp.vec3f),
    num_feet: wp.int32,
    target_height: wp.float32,
    command_threshold: wp.float32,
) -> wp.float32:
    if _command_magnitude(env_id, commands) <= command_threshold:
        return wp.float32(0.0)
    total = wp.float32(0.0)
    for foot_idx in range(num_feet):
        state = _site_state_w(
            env_id, foot_idx, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, foot_body_ids, site_offsets
        )
        position = wp.spatial_top(state)
        velocity = wp.spatial_bottom(state)
        height = position[2] - env_origins[env_id][2]
        speed = wp.sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1])
        total += wp.abs(height - target_height) * speed
    return total


@wp.func
def _reward_feet_slip_l2(
    env_id: wp.int32,
    commands: wp.array2d(dtype=wp.float32),
    current_contact_time: wp.array2d(dtype=wp.float32),
    body_pos_w: wp.array2d(dtype=wp.vec3f),
    body_quat_w: wp.array2d(dtype=wp.quatf),
    body_lin_vel_w: wp.array2d(dtype=wp.vec3f),
    body_ang_vel_w: wp.array2d(dtype=wp.vec3f),
    foot_body_ids: wp.array(dtype=wp.int32),
    site_offsets: wp.array(dtype=wp.vec3f),
    num_feet: wp.int32,
    command_threshold: wp.float32,
) -> wp.float32:
    if _command_magnitude(env_id, commands) <= command_threshold:
        return wp.float32(0.0)
    total = wp.float32(0.0)
    for foot_idx in range(num_feet):
        body_id = foot_body_ids[foot_idx]
        if current_contact_time[env_id, body_id] > 0.0:
            state = _site_state_w(
                env_id, foot_idx, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, foot_body_ids, site_offsets
            )
            velocity = wp.spatial_bottom(state)
            total += velocity[0] * velocity[0] + velocity[1] * velocity[1]
    return total


@wp.func
def _reward_soft_landing(
    env_id: wp.int32,
    commands: wp.array2d(dtype=wp.float32),
    current_contact_time: wp.array2d(dtype=wp.float32),
    net_forces_w: wp.array2d(dtype=wp.vec3f),
    foot_body_ids: wp.array(dtype=wp.int32),
    num_feet: wp.int32,
    step_dt: wp.float32,
    command_threshold: wp.float32,
) -> wp.float32:
    if _command_magnitude(env_id, commands) <= command_threshold:
        return wp.float32(0.0)
    total = wp.float32(0.0)
    for foot_idx in range(num_feet):
        body_id = foot_body_ids[foot_idx]
        contact_time = current_contact_time[env_id, body_id]
        if contact_time > 0.0 and contact_time <= step_dt:
            total += wp.length(net_forces_w[env_id, body_id])
    return total


@wp.func
def _reward_stand_still(
    env_id: wp.int32,
    commands: wp.array2d(dtype=wp.float32),
    joint_pos: wp.array2d(dtype=wp.float32),
    default_joint_pos: wp.array2d(dtype=wp.float32),
    num_joints: wp.int32,
    command_threshold: wp.float32,
) -> wp.float32:
    if _command_magnitude(env_id, commands) > command_threshold:
        return wp.float32(0.0)
    total = wp.float32(0.0)
    for j in range(num_joints):
        value = joint_pos[env_id, j] - default_joint_pos[env_id, j]
        total += value * value
    return total
