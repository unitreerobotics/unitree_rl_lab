# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp termination kernel for G1 velocity tracking."""

from __future__ import annotations

import warp as wp


@wp.kernel
def get_dones_kernel(
    episode_length_buf: wp.array(dtype=wp.int32),
    projected_gravity_b: wp.array(dtype=wp.vec3f),
    max_episode_length: wp.int32,
    termination_bad_orientation: wp.float32,
    reset_terminated: wp.array(dtype=wp.bool),
    reset_time_outs: wp.array(dtype=wp.bool),
    reset_buf: wp.array(dtype=wp.bool),
):
    env_id = wp.tid()
    gravity_z = wp.clamp(-projected_gravity_b[env_id][2], -1.0, 1.0)
    fell_over = wp.acos(gravity_z) > termination_bad_orientation
    time_out = episode_length_buf[env_id] >= max_episode_length
    reset_terminated[env_id] = fell_over
    reset_time_outs[env_id] = time_out
    reset_buf[env_id] = fell_over or time_out
