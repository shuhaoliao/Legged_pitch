from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO


class A1DecimationCfg(A1RoughCfg):
    class env(A1RoughCfg.env):
        num_observations = 48

    class asset(A1RoughCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a1/urdf/a1_ucbk.urdf'

    class control(A1RoughCfg.control):
        decimation = 1

    class growth:
        max_freq= 60
        start_freq = 25

        k = 0.00003
        x0 = 1500 * 24

    class rewards(A1RoughCfg.rewards):
        only_positive_rewards = False

    class terrain(A1RoughCfg.terrain):
        mesh_type = 'plane'
        measure_heights = False


class A1DecimationCfgPPO(A1RoughCfgPPO):
    class runner(A1RoughCfgPPO.runner):
        experiment_name = 'decimation_a1'
        run_name = 'a1_decimation_with_growth'