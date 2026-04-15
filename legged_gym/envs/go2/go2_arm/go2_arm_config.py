import os

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.go2.go2_torque.go2_torque_config import GO2TorqueCfg, GO2TorqueCfgPPO


class Go2ArmCfg(GO2TorqueCfg):
    class env(GO2TorqueCfg.env):
        num_observations = 90 # 62 -commands +last action +arm pos/vel + target_x,y,z + distance + tar_vector + arm_to_target + base_tar_dist
        num_privileged_obs = 99  # if not None a priviledge_obs_buf will be returned by step() (critic obs for assymetric training). None is returned otherwise
        num_actions = 11  # vx, vy, vyaw, pith, height, joint action
        target_pos = [0.0, 0.0, 0.0]  # 目标点，默认在原点

    class init_state(GO2TorqueCfg.init_state):

        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,  # [rad]
            'RL_hip_joint': 0.1,  # [rad]
            'FR_hip_joint': -0.1,  # [rad]
            'RR_hip_joint': -0.1,  # [rad]

            'FL_thigh_joint': 1.45,  # [rad]
            'RL_thigh_joint': 1.45,  # [rad]
            'FR_thigh_joint': 1.45,  # [rad]
            'RR_thigh_joint': 1.45,  # [rad]

            'FL_calf_joint': -2.5,  # [rad]
            'RL_calf_joint': -2.5,  # [rad]
            'FR_calf_joint': -2.5,  # [rad]
            'RR_calf_joint': -2.5,  # [rad]
        }
        for i in range(1, 9):
            default_joint_angles['joint' + str(i)] = 0.0


    class asset(GO2TorqueCfg.asset):
        # file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2_arx/urdf/go2_arx.urdf'
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2_with_airbot/urdf/go2_with_arm.urdf'
        name = "go2_airbot"  # actor name
        foot_name = "foot"  # name of the feet bodies, used to index body state and contact force tensors
        arm_link_name = ["arm"]
        arm_joint_name = ["arm_joint"]
        arm_gripper_name = "link6"
        wheel_joint_name = []
        leg_joint_name = ["hip_joint", "thigh_joint", "calf_joint"]
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["hip"]

        disable_gravity = False
        collapse_fixed_joints = True  # merge bodies connected by fixed joints. Specific fixed joints can be preserved
        fix_base_link = False  # fix the base of the robot 是否固定 base link。如果为 True，机器人不能移动（常用于测试机械臂）
        default_dof_drive_mode = 3  # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 is torque)
        self_collisions = 0  # 1 to disable, 0 to enable...bitwise filter
        replace_cylinder_with_capsule = True  # 将 URDF 中的 cylinder 替换为 capsule（更稳定/快速的碰撞计算） replace collision cylinders with capsules, leads to faster simulation
        flip_visual_attachments = True  # 翻转 .obj 或 .stl 视觉模型（Y-up 转为 Z-up），部分模型需要开启 Some .obj meshes must be flipped from y-up to z-up

        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.
        thickness = 0.01

    class control(GO2TorqueCfg.control):
        control_type = 'T'
        arm_action_scale = 10

    class noise:
        add_noise = True
        noise_level = 1.5  # scales other values

        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            target_pos = 0.01
            target_vector = 0.01


    class commands(GO2TorqueCfg.commands):
        num_commands = 7
        target_command = True

        class ranges:
            target_x = [0, 3]  # min max [m]
            target_y = [-3, 3]  # min max [m]
            target_z = [0.3, 1.0]  # min max [m]

            azimuth = [-0.785, 0.785] # 水平角 azimuth ∈ [-3.1416, 3.1416] = [−π, π]，[-2.356, 2.356] ≈ [-135°, 135°]
            elevation = [-0.5, 0.5]  # # 仰角（pitch） ±60° ≈ ±1.0472，±30° ≈ ±0.5

            base_tar_distance = [0.2, 0.5] # m


    class low_level_policy:
        policy_path = os.path.join(
            LEGGED_GYM_ROOT_DIR, 'logs', 'go2_low_level_est', 'exported', 'policies', 'policy_1.pt')
        estimator_path = os.path.join(
            LEGGED_GYM_ROOT_DIR, 'logs', 'go2_low_level_est', 'exported', 'estimator', 'estimator_1.pt')
        cfg = GO2TorqueCfg

    class rewards(GO2TorqueCfg.rewards):
        base_dist_sigma = 0.15  # 控制高斯宽度（越大越宽容）
        penalty_scale = 0.2  # 在球内时乘以的惩罚因子
        arm_vel_limits_sigma = 0.01
        base_z_vel_penalty_scale = 2.0

        class scales:
            # reach_target_xoy = 8
            # reach_target_z = 5
            # leave_target = 5
            # pitch = 1
            # head_height = 1.
            # facing_target_xy = 5
            # stability = 5
            facing_target = 1
            base_distance = 6
            # base_proximity_penalty = 2 #3
            # base_linear_acc = -0.01
            base_z_vel_penalty = -3

            # ee_facing_target = 1
            action_out_of_limits = -1
            smooth = -5#6#5
            smoothness = -0.1
            action_rate = -0.1
            distance = 13
            distance_precise = 10
            align_vector = 3
            # arm_action_smooth = 7#5
            # arm_action_smooth_2 = 5
            arm_fold = 0.7
            ee_align_vec_precise = 3
            arm_vel_limits = -1e-3
            arm_acc_limits = -5e-8 #-2.5e-7
            # pitch_tracking = -1
            # arm_control_smoothness = 1
            # reach_x = 3
            # reach_y = 2
            # reach_z = 2


            # arm_control_smoothness_1 = 2
            # arm_control_smoothness_2 = 2
            # arm_action_smoothness_1 = 2
            # arm_action_smoothness_2 = 2
            # arm_action_rate = 2

            # ee_position_tracking = 10
            # arm_pose_tracking = 5
            # dof_acc = -2.5e-7
            # reach_target = 5

            # base_push_towards_target = 2.0
            # action_zero_at_target = 3
            # stop_at_target = 5
            # facing_direction = 5
            # actions_num = -1
            # distance_target = -0.2

            # pitch_align = 5
            # yaw_align = 5
            # facing_direction = 5

            # move_direction = 5
            # push_towards_goal = 5
            # action_smoothness = 3
            # upright_posture = 3
            pass

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
            pitch = 1.0
            body_height = 2.0

        clip_observations = 100.
        clip_actions = 100.


class Go2ArmCfgPPO(GO2TorqueCfgPPO):
    class runner(GO2TorqueCfgPPO.runner):
        policy_class_name = 'ActorCritic'
        run_name = 'feet_air'
        experiment_name = 'go2_with_airbot'
        max_iterations = 5000
