import numpy as np
import os
import yaml

import warp as wp

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import class_to_dict
from isaaclab.utils.string import resolve_matching_names


def format_value(x):
    """Convert a deploy configuration to plain, portable YAML values."""
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.3g}")
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, slice):
        if x == slice(None):
            return None
        raise ValueError(f"Only slice(None) can be exported, got {x!r}.")
    if hasattr(x, "detach"):
        return format_value(x.detach().cpu().tolist())
    if hasattr(x, "tolist"):
        return format_value(x.tolist())
    if isinstance(x, (list, tuple)):
        return [format_value(i) for i in x]
    if isinstance(x, dict):
        return {str(k): format_value(v) for k, v in x.items()}
    raise TypeError(f"Unsupported deploy configuration value: {type(x).__name__}")


def _write_deploy_yaml(cfg: dict, log_dir: str):
    filename = os.path.join(log_dir, "params", "deploy.yaml")
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    if not isinstance(cfg, dict):
        cfg = class_to_dict(cfg)
    cfg = format_value(cfg)
    with open(filename, "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=None, sort_keys=False)


def _joint_ids_to_list(joint_ids, num_joints: int) -> list[int]:
    if joint_ids is None:
        return list(range(num_joints))
    if isinstance(joint_ids, slice):
        return list(range(num_joints))[joint_ids]
    if hasattr(joint_ids, "detach"):
        joint_ids = joint_ids.detach().cpu()
    if hasattr(joint_ids, "tolist"):
        joint_ids = joint_ids.tolist()
    return [int(joint_id) for joint_id in joint_ids]


def _remap_observation_joint_ids(term_cfg: dict, obs_name: str, controlled_joint_ids, num_joints: int):
    if obs_name not in {"joint_pos", "joint_pos_rel", "joint_vel_rel"}:
        return
    asset_cfg = term_cfg.get("params", {}).get("asset_cfg")
    if asset_cfg is None:
        return

    observation_joint_ids = _joint_ids_to_list(asset_cfg.get("joint_ids"), num_joints)
    controlled_joint_ids = _joint_ids_to_list(controlled_joint_ids, num_joints)
    controlled_index = {joint_id: index for index, joint_id in enumerate(controlled_joint_ids)}
    try:
        deploy_joint_ids = [controlled_index[joint_id] for joint_id in observation_joint_ids]
    except KeyError as error:
        raise ValueError(
            f"Observation '{obs_name}' uses joint id {error.args[0]} outside the deployed action joints."
        ) from error

    asset_cfg["joint_ids"] = None if deploy_joint_ids == list(range(len(controlled_joint_ids))) else deploy_joint_ids


def _clean_observation_term_cfg(term_cfg: dict):
    for key in [
        "func",
        "modifiers",
        "noise",
        "flatten_history_dim",
        "delay_min_lag",
        "delay_max_lag",
        "delay_hold_prob",
    ]:
        term_cfg.pop(key, None)
    params = term_cfg.get("params", {})
    asset_cfg = params.get("asset_cfg")
    if asset_cfg is not None:
        joint_ids = asset_cfg.get("joint_ids")
        if joint_ids is None or (isinstance(joint_ids, slice) and joint_ids == slice(None)):
            params.pop("asset_cfg")
        else:
            params["asset_cfg"] = {"joint_ids": joint_ids}
    term_cfg["params"] = {key: value for key, value in params.items() if value is not None}


def _action_clip_to_list(action_clip, action_dim: int):
    if action_clip is None:
        return None
    if hasattr(action_clip, "detach"):
        action_clip = action_clip.detach().cpu()
    if hasattr(action_clip, "tolist"):
        action_clip = action_clip.tolist()
    action_clip = list(action_clip)
    if len(action_clip) == 2 and all(np.isscalar(value) for value in action_clip):
        return [action_clip.copy() for _ in range(action_dim)]
    return action_clip


def _collect_common_cfg(env, controlled_joint_ids=None):
    asset: Articulation = env.scene["robot"]
    joint_sdk_names = env.cfg.scene.robot.joint_sdk_names
    controlled_joint_ids = _joint_ids_to_list(controlled_joint_ids, asset.num_joints)
    controlled_joint_names = [asset.data.joint_names[joint_id] for joint_id in controlled_joint_ids]
    joint_ids_map, _ = resolve_matching_names(controlled_joint_names, joint_sdk_names, preserve_order=True)
    all_joint_ids_map, _ = resolve_matching_names(asset.data.joint_names, joint_sdk_names, preserve_order=True)

    cfg = {}  # noqa: SIM904
    cfg["joint_ids_map"] = joint_ids_map
    cfg["step_dt"] = env.cfg.sim.dt * env.cfg.decimation
    joint_stiffness = np.zeros(asset.num_joints)
    joint_damping = np.zeros(asset.num_joints)
    for actuator in asset.actuators.values():
        if not all(hasattr(actuator, attr) for attr in ("joint_indices", "stiffness", "damping")):
            raise TypeError(f"Unsupported actuator type for deployment export: {type(actuator).__name__}")
        actuator_joint_ids = _joint_ids_to_list(actuator.joint_indices, asset.num_joints)
        joint_stiffness[actuator_joint_ids] = actuator.stiffness[0].detach().cpu().numpy()
        joint_damping[actuator_joint_ids] = actuator.damping[0].detach().cpu().numpy()

    stiffness = np.zeros(len(joint_sdk_names))
    stiffness[all_joint_ids_map] = joint_stiffness
    cfg["stiffness"] = stiffness.tolist()
    damping = np.zeros(len(joint_sdk_names))
    damping[all_joint_ids_map] = joint_damping
    cfg["damping"] = damping.tolist()
    default_joint_pos = wp.to_torch(asset.data.default_joint_pos)[0].detach().cpu().numpy()
    cfg["default_joint_pos"] = default_joint_pos[controlled_joint_ids].tolist()
    return cfg, asset


def _collect_command_cfg(env, cfg: dict):
    cfg["commands"] = {}
    if hasattr(env.cfg.commands, "base_velocity"):  # some environments do not have base_velocity command
        cfg["commands"]["base_velocity"] = {}
        if hasattr(env.cfg.commands.base_velocity, "limit_ranges"):
            ranges = env.cfg.commands.base_velocity.limit_ranges.to_dict()
        else:
            ranges = env.cfg.commands.base_velocity.ranges.to_dict()
        for item_name in ["lin_vel_x", "lin_vel_y", "ang_vel_z"]:
            ranges[item_name] = list(ranges[item_name])
        cfg["commands"]["base_velocity"]["ranges"] = ranges


def _scale_to_list(scale, obs_dim: int):
    if scale is None:
        return [1.0 for _ in range(obs_dim)]
    scale = scale.detach().cpu().numpy().tolist()
    if isinstance(scale, float):
        return [scale for _ in range(obs_dim)]
    return scale


def _export_deploy_cfg_direct(env, log_dir):
    controlled_joint_ids = _joint_ids_to_list(env._action_joint_ids, env.scene["robot"].num_joints)
    cfg, asset = _collect_common_cfg(env, controlled_joint_ids)
    _collect_command_cfg(env, cfg)

    # --- actions ---
    action_dim = int(env.cfg.action_space)
    if isinstance(env.cfg.action_scale, dict):
        action_scale = env._action_scale[0].detach().cpu().numpy().tolist()
    else:
        action_scale = [float(env.cfg.action_scale) for _ in range(action_dim)]
    cfg["actions"] = {
        "JointPositionAction": {
            "clip": _action_clip_to_list(env.cfg.action_clip, action_dim),
            "joint_names": list(env.cfg.action_joint_names),
            "scale": action_scale,
            "offset": env._default_joint_pos[0].detach().cpu().numpy().tolist(),
            "joint_ids": None,
        }
    }

    # --- observations ---
    cfg["observations"] = {}
    for obs_name, func, params, scale, _noise_cfg, _modifier_cfgs, obs_cfg in env._policy_obs_terms:
        obs_dims = tuple(func(env, **params).shape)
        term_cfg = obs_cfg.copy()
        term_cfg.scale = _scale_to_list(scale, obs_dims[1])
        if term_cfg.clip is not None:
            term_cfg.clip = list(term_cfg.clip)
        if not term_cfg.history_length:
            term_cfg.history_length = 1

        term_cfg = term_cfg.to_dict()
        _remap_observation_joint_ids(term_cfg, obs_name, controlled_joint_ids, asset.num_joints)
        _clean_observation_term_cfg(term_cfg)
        cfg["observations"][obs_name] = term_cfg

    _write_deploy_yaml(cfg, log_dir)


def export_deploy_cfg(env: ManagerBasedRLEnv, log_dir):
    # ``export_deploy_cfg`` introspects ActionManager / ObservationManager
    # to dump a sim2real-ready yaml.  Direct-workflow envs keep equivalent
    # metadata in their own cached observation/action tables instead of full
    # Manager internals, so they use a separate dumper below.
    if not isinstance(env, ManagerBasedRLEnv):
        if all(hasattr(env, attr) for attr in ("_policy_obs_terms", "_default_joint_pos")):
            _export_deploy_cfg_direct(env, log_dir)
            return
        print(
            "[INFO] export_deploy_cfg: skipping - not a ManagerBasedRLEnv "
            f"(got {type(env).__name__}); deploy.yaml will not be created."
        )
        return

    # --- actions ---
    action_names = env.action_manager.active_terms
    action_terms = list(zip(action_names, env.action_manager._terms.values()))
    controlled_action_term = None
    if len(action_terms) == 1 and action_terms[0][0] in ["JointPositionAction", "JointVelocityAction"]:
        controlled_action_term = action_terms[0][1]

    cfg, asset = _collect_common_cfg(
        env, controlled_action_term._joint_ids if controlled_action_term is not None else None
    )
    controlled_joint_ids = _joint_ids_to_list(
        controlled_action_term._joint_ids if controlled_action_term is not None else None, asset.num_joints
    )

    # --- commands ---
    _collect_command_cfg(env, cfg)

    cfg["actions"] = {}
    for action_name, action_term in action_terms:
        term_cfg = action_term.cfg.copy()
        if isinstance(term_cfg.scale, float):
            term_cfg.scale = [term_cfg.scale for _ in range(action_term.action_dim)]
        else:  # dict
            term_cfg.scale = action_term._scale[0].detach().cpu().numpy().tolist()

        if term_cfg.clip is not None:
            term_cfg.clip = action_term._clip[0].detach().cpu().numpy().tolist()

        if action_name in ["JointPositionAction", "JointVelocityAction"]:
            if term_cfg.use_default_offset:
                term_cfg.offset = action_term._offset[0].detach().cpu().numpy().tolist()
            else:
                term_cfg.offset = [0.0 for _ in range(action_term.action_dim)]

        # clean cfg
        term_cfg = term_cfg.to_dict()

        for _ in ["class_type", "asset_name", "debug_vis", "preserve_order", "use_default_offset"]:
            del term_cfg[_]
        cfg["actions"][action_name] = term_cfg

        if action_term is controlled_action_term or action_term._joint_ids == slice(None):
            cfg["actions"][action_name]["joint_ids"] = None
        else:
            cfg["actions"][action_name]["joint_ids"] = _joint_ids_to_list(action_term._joint_ids, asset.num_joints)

    # --- observations ---
    obs_names = env.observation_manager.active_terms["policy"]
    obs_cfgs = env.observation_manager._group_obs_term_cfgs["policy"]
    obs_terms = zip(obs_names, obs_cfgs)
    cfg["observations"] = {}
    for obs_name, obs_cfg in obs_terms:
        obs_dims = tuple(obs_cfg.func(env, **obs_cfg.params).shape)
        term_cfg = obs_cfg.copy()
        if term_cfg.scale is not None:
            scale = term_cfg.scale.detach().cpu().numpy().tolist()
            if isinstance(scale, float):
                term_cfg.scale = [scale for _ in range(obs_dims[1])]
            else:
                term_cfg.scale = scale
        else:
            term_cfg.scale = [1.0 for _ in range(obs_dims[1])]
        if term_cfg.clip is not None:
            term_cfg.clip = list(term_cfg.clip)
        if term_cfg.history_length == 0:
            term_cfg.history_length = 1

        # clean cfg
        term_cfg = term_cfg.to_dict()
        _remap_observation_joint_ids(term_cfg, obs_name, controlled_joint_ids, asset.num_joints)
        _clean_observation_term_cfg(term_cfg)
        cfg["observations"][obs_name] = term_cfg

    # --- save config file ---
    _write_deploy_yaml(cfg, log_dir)
