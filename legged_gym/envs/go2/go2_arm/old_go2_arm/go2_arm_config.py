from legged_gym.envs.go2.go2_torque.go2_torque_config import GO2TorqueCfg, GO2TorqueCfgPPO


class Go2ArmCfg(GO2TorqueCfg):
    class env(GO2TorqueCfg.env):
        num_observations = 62 - 5 + 13 + 16 + 3 + 3 + 3# -commands +last action +arm pos/vel + target_x,y,z + distance + tar_vector
        num_actions = 13  # vx, vy, vyaw, pith, height, joint action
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
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2_X5_r.urdf'

    class control(GO2TorqueCfg.control):
        control_type = 'T'

    class noise:
        add_noise = True
        noise_level = 1.5  # scales other values

        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            target_pos = 0.01
            target_vector = 0.01


    class commands(GO2TorqueCfg.commands):
        num_commands = 6
        target_command = True

        class ranges:
            target_x = [-5, 5]  # min max [m]
            target_y = [-5, 5]  # min max [m]
            target_z = [0.2, 0.4]  # min max [m]

            azimuth = [-3.1416, 3.1416] # 水平角 azimuth ∈ [−π, π]
            elevation = [-0.52, 0.52]  # # 仰角（pitch） ±60° ≈ ±1.0472，±30° ≈ ±0.5


    class low_level_policy:
        policy_path = '/home/xf/CHANG_Linnan/Legged_pitch/logs/go2_low_level/exported/policies/policy_1.pt'
        cfg = GO2TorqueCfg

    class rewards(GO2TorqueCfg.rewards):
        target_tracking_sigma = 0.5
        pitch_tracking_sigma = 0.2  # 宽容度
        height_tracking_sigma = 0.05
        roll_penalty_sigma = 0.1

        class scales:
            # reach_target_xoy = 8
            # reach_target_z = 5
            close_target = 3
            # leave_target = 5
            # pitch = 1
            # head_height = 1.
            # facing_target_xy = 5
            facing_target = 5
            action_out_of_limits = -1
            smooth = 1
            reach_target = 8
            # action_zero_at_target = 3
            stop_at_target = 5
            # facing_direction = 5
            # actions_num = -1
            # distance_target = -0.2
            face_target_vector = 5
            # pitch_align = 5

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
        run_name = 'vector'
        experiment_name = 'go2_arm'
        max_iterations = 3000
