from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO


class A1TorqueUCBKCfg(A1RoughCfg):
    class env(A1RoughCfg.env):
        num_observations = 48

    class asset(A1RoughCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a1/urdf/a1_ucbk.urdf'
        # self_collisions = 0

    class terrain(A1RoughCfg.terrain):
        measure_heights = False
        mesh_type = 'plane'

    class control(A1RoughCfg.control):
        control_type = 'T'
        action_scale = 50
        decimation = 1

    class rewards(A1RoughCfg.rewards):
        only_positive_rewards = False

        class scales:
            hip = 0.1
            thigh = 0.1
            tracking_lin_vel = 1.0
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            tracking_ang_vel = 0.5
            orientation = -1
            torques = -0.0002
            dof_acc = -2.5e-7
            feet_air_time = 2.0
            collision = -1.
            action_rate = -0.01
            hip = -1.
            thigh = -1.

    class noise(A1RoughCfg.noise):
        class scales(A1RoughCfg.noise.noise_scales):
            lin_vel = 0.2

    class normalization(A1RoughCfg.normalization):
        clip_actions = 3.3

    class commands(A1RoughCfg.commands):
        heading_command = False

class A1TorqueUCBKCfgPPO(A1RoughCfgPPO):
    class runner(A1RoughCfgPPO.runner):
        experiment_name = 'ucbk_torque_a1'
        run_name = 'a30'
