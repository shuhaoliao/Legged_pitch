from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO


class A1HowMuchCfg(A1RoughCfg):
    class env(A1RoughCfg.env):
        num_observations = 235

    class asset(A1RoughCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a1/urdf/a1_ucbk.urdf'

    class control(A1RoughCfg.control):
        decimation = 1
        pd_action_scales = 5.0

    class pd_policy:
        pd_policy = True
        action_policy_path = 'logs/a1_how_much/'

    class rewards(A1RoughCfg.rewards):
        only_positive_rewards = False

    class terrain(A1RoughCfg.terrain):
        mesh_type = 'trimesh' # 'plane'
        measure_heights = True


class A1HowMuchCfgPPO(A1RoughCfgPPO):
    class runner(A1RoughCfgPPO.runner):
        experiment_name = 'a1_how_much'
        run_name = 'pd_policy'
        max_iterations = 3000