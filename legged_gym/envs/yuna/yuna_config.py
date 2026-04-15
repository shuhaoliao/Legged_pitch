from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
from math import pi


class YunaCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_actions = 18
        num_observations = 12 + num_actions * 3
        episode_length_s = 10

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.3]  # x,y,z [m]
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'FL_base': 0.0,  # [rad]
            'FL_elbow': 0.0,  # [rad]
            'FL_shoulder': -pi / 2,  # [rad]

            'FR_base': 0.0,  # [rad]
            'FR_elbow': 0.0,  # [rad]
            'FR_shoulder': pi / 2,  # [rad]

            'ML_base': 0.0,  # [rad]
            'ML_elbow': 0.0,  # [rad]
            'ML_shoulder': -pi / 2,  # [rad]

            'MR_base': 0.0,  # [rad]
            'MR_elbow': 0.0,  # [rad]
            'MR_shoulder': pi / 2,  # [rad]

            'BL_base': 0.0,  # [rad]
            'BL_elbow': 0.0,  # [rad]
            'BL_shoulder': -pi / 2,  # [rad]

            'BR_base': 0.0,  # [rad]
            'BR_elbow': 0.0,  # [rad]
            'BR_shoulder': pi / 2,  # [
        }

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'plane'  # "heightfield" # none, plane, heightfield or trimesh
        measure_heights = False

    class control(LeggedRobotCfg.control):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'FL_base': 120, 'FL_elbow': 180, 'FL_shoulder': 120,
                     'FR_base': 120, 'FR_elbow': 180, 'FR_shoulder': 120,
                     'ML_base': 120, 'ML_elbow': 180, 'ML_shoulder': 120,
                     'MR_base': 120, 'MR_elbow': 180, 'MR_shoulder': 120,
                     'BL_base': 120, 'BL_elbow': 180, 'BL_shoulder': 120,
                     'BR_base': 120, 'BR_elbow': 180, 'BR_shoulder': 120,
                     }  # [N*m/rad]
        damping = {'FL_base': 2, 'FL_elbow': 2, 'FL_shoulder': 2,
                   'FR_base': 2, 'FR_elbow': 2, 'FR_shoulder': 2,
                   'ML_base': 2, 'ML_elbow': 2, 'ML_shoulder': 2,
                   'MR_base': 2, 'MR_elbow': 2, 'MR_shoulder': 2,
                   'BL_base': 2, 'BL_elbow': 2, 'BL_shoulder': 2,
                   'BR_base': 2, 'BR_elbow': 2, 'BR_shoulder': 2,
                   }  # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/yuna/urdf/yuna_new.urdf'
        name = "yuna"
        foot_name = "foot"
        fix_base_link = False
        penalize_contacts_on = []
        terminate_after_contacts_on = ["base_link"]
        self_collisions = 0  # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = False

    class rewards(LeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.25

        class scales(LeggedRobotCfg.rewards.scales):
            torques = -0.0002
            dof_pos_limits = -10.0

    class noise(LeggedRobotCfg.noise):
        add_noise = False

    class domain_rand(LeggedRobotCfg.domain_rand):
        push_robots = False


class YunaCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        run_name = 'position_legged_gym'
        experiment_name = 'Yuna_test'
