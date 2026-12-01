import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sensors import ContactSensorCfg as PhysXContactSensorCfg
from isaaclab_tasks.utils import PresetCfg
from unitree_rl_lab.assets.robots.unitree import UNITREE_R1_CFG as ROBOT_CFG
from unitree_rl_lab.tasks.locomotion import mdp


_FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
_FOOT_SITE_OFFSETS = ((0.04, 0.0, -0.055), (0.04, 0.0, -0.055))


@configclass
class PhysicsCfg(PresetCfg):
    physx: PhysxCfg = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    default = physx
    newton: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=300,
            nconmax=None,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
            ls_parallel=True,
            ls_iterations=50,
        ),
        num_substeps=1,
        debug_mode=False,
    )


@configclass
class ContactSensorPresetCfg(PresetCfg):
    physx: PhysXContactSensorCfg = PhysXContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )
    default = physx
    newton: NewtonContactSensorCfg = NewtonContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )


COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/pelvis_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        max_distance=5.0,
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces: ContactSensorPresetCfg = ContactSensorPresetCfg()
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class ResetEventCfg:
    """Events supported by both Newton and PhysX."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*"),
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 6.0),
        params={
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.4, 0.4),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            }
        },
    )


@configclass
class StartupEventCfg:
    """Startup events supported by both Newton and PhysX."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    encoder_bias = EventTerm(
        func=mdp.randomize_joint_encoder_bias,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*"),
            "bias_range": (-0.015, 0.015),
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis_link"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )


@configclass
class PhysxEventCfg(ResetEventCfg, StartupEventCfg):
    """Full PhysX event configuration (reset + startup)."""

    pass


@configclass
class NewtonEventCfg(ResetEventCfg, StartupEventCfg):
    """Full Newton event configuration (reset + startup)."""

    pass


@configclass
class EventCfgPreset(PresetCfg):
    default: PhysxEventCfg = PhysxEventCfg()
    physx: PhysxEventCfg = PhysxEventCfg()
    newton: NewtonEventCfg = NewtonEventCfg()


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.2, 0.2)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["^(?!head_).*"],
        scale={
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
        },
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.6, "command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel_with_encoder_bias,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*")},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*")},
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        last_action = ObsTerm(func=mdp.last_action)
        def __post_init__(self):
            self.history_length = 1
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.6, "command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*")},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*")},
        )
        last_action = ObsTerm(func=mdp.last_action)
        # height_scanner = ObsTerm(func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 5.0),
        # )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        foot_height = ObsTerm(
            func=mdp.foot_height,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODY_NAMES, preserve_order=True),
                "site_offsets": _FOOT_SITE_OFFSETS,
            },
        )
        foot_air_time = ObsTerm(
            func=mdp.foot_air_time,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")},
        )
        foot_contact = ObsTerm(
            func=mdp.foot_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")},
        )
        foot_contact_forces = ObsTerm(
            func=mdp.foot_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")},
        )

        def __post_init__(self):
            self.history_length = 1
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    track_linear_velocity = RewTerm(
        func=mdp.track_linear_velocity,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_angular_velocity = RewTerm(
        func=mdp.track_angular_velocity,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.5)},
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis_link")},
    )
    pose = RewTerm(
        func=mdp.variable_posture,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*"),
            "command_name": "base_velocity",
            "std_standing": {".*": 0.05},
            "std_walking": {
                ".*hip_pitch.*": 0.5,
                ".*hip_roll.*": 0.15,
                ".*hip_yaw.*": 0.15,
                ".*knee.*": 0.5,
                ".*ankle_pitch.*": 0.15,
                ".*ankle_roll.*": 0.1,
                ".*waist_yaw.*": 0.15,
                ".*waist_roll.*": 0.1,
                ".*shoulder_pitch.*": 0.15,
                ".*shoulder_roll.*": 0.1,
                ".*shoulder_yaw.*": 0.1,
                ".*elbow.*": 0.1,
                ".*wrist.*": 0.1,
            },
            "std_running": {
                ".*hip_pitch.*": 0.5,
                ".*hip_roll.*": 0.25,
                ".*hip_yaw.*": 0.25,
                ".*knee.*": 0.5,
                ".*ankle_pitch.*": 0.25,
                ".*ankle_roll.*": 0.1,
                ".*waist_yaw.*": 0.25,
                ".*waist_roll.*": 0.1,
                ".*shoulder_pitch.*": 0.25,
                ".*shoulder_roll.*": 0.1,
                ".*shoulder_yaw.*": 0.1,
                ".*elbow.*": 0.1,
                ".*wrist.*": 0.1,
            },
            "walking_threshold": 0.1,
            "running_threshold": 1.5,
        },
    )
    body_ang_vel = RewTerm(
        func=mdp.body_angular_velocity_penalty,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis_link")},
    )
    angular_momentum = RewTerm(func=mdp.angular_momentum_l2, weight=-0.025)
    is_terminated = RewTerm(func=mdp.is_terminated, weight=-200.0)
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*")},
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*")},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    foot_gait = RewTerm(
        func=mdp.feet_gait_normalized,
        weight=0.5,
        params={
            "period": 0.6,
            "offset": [0.0, 0.5],
            "threshold": 0.56,
            "command_threshold": 0.1,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    foot_clearance = RewTerm(
        func=mdp.feet_clearance_l1,
        weight=-1.0,
        params={
            "target_height": 0.1,
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "site_offsets": _FOOT_SITE_OFFSETS,
        },
    )
    foot_slip = RewTerm(
        func=mdp.feet_slip_l2,
        weight=-0.25,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FOOT_BODY_NAMES, preserve_order=True),
            "site_offsets": _FOOT_SITE_OFFSETS,
        },
    )
    soft_landing = RewTerm(
        func=mdp.soft_landing,
        weight=-1e-3,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    stand_still = RewTerm(
        func=mdp.joint_deviation_l2_when_standing,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", joint_names="^(?!head_).*"),
        },
    )
@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    lin_vel_cmd_levels = CurrTerm(
        func=mdp.lin_vel_cmd_levels, params={"reward_term_name": "track_linear_velocity"}
    )


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Physics backend (preset-switchable)
    sim: SimulationCfg = SimulationCfg(physics=PhysicsCfg())
    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfgPreset = EventCfgPreset()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material

        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        self.scene.contact_forces.physx.update_period = self.sim.dt
        self.scene.contact_forces.newton.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 32
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 2
            self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges

    def validate_config(self):
        from isaaclab_newton.physics import NewtonCfg

        physics = self.sim.physics
        if isinstance(physics, NewtonCfg):
            if self.scene.terrain.terrain_generator is not None:
                raise ValueError(
                    "Newton backend does not support terrain generators. Set terrain_type='plane'."
                )
        if hasattr(self.scene, "camera") and self.scene.camera is not None:
            from isaaclab_newton.renderers import NewtonWarpRendererCfg

            if isinstance(self.scene.camera.renderer_cfg, NewtonWarpRendererCfg):
                allowed = {"rgb", "depth"}
                for data_type in self.scene.camera.data_types:
                    if data_type not in allowed:
                        raise ValueError(
                            f"Newton Warp renderer does not support '{data_type}'. Only rgb and depth are supported."
                        )


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class RobotFlatEnvCfg(RobotEnvCfg):
    """Flat-terrain variant compatible with both PhysX and Newton."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.curriculum.terrain_levels = None


@configclass
class RobotFlatPlayEnvCfg(RobotFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
