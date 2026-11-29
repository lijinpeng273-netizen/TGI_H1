"""Articulation configured from the calibrated H1 USD and external PD gains."""
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import UsdFileCfg

from fpm import h1_spec as h1

def h1_articulation(usd_path):
    p = h1.load_parameters()
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        articulation_root_prim_path="/pelvis",
        spawn=UsdFileCfg(usd_path=str(usd_path), activate_contact_sensors=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., h1.STANDING_HEIGHT), joint_pos=p["default_q"],
                                                   joint_vel={".*": 0.}),
        soft_joint_pos_limit_factor=0.9,
        actuators={"body": ImplicitActuatorCfg(
            joint_names_expr=list(h1.JOINT_NAMES), stiffness=p["kp"], damping=p["kd"],
            effort_limit_sim=p["effort_limit"], velocity_limit_sim=p["velocity_limit"],
            friction={j: v["frictionloss"] for j, v in p["passive"].items()},
            viscous_friction={j: v["damping"] for j, v in p["passive"].items()},
            armature={j: v["armature"] for j, v in p["passive"].items()},
        )},
    )
