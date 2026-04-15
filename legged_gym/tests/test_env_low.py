import numpy as np
import os
from datetime import datetime
import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, export_policy_as_jit, task_registry, Logger
import torch
def test_env(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 2)
    env_cfg.terrain.mesh_type = 'plane'
    env_cfg.control.control_type = 'T'
    # env_cfg.commands.resampling_time = 0.5
    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    arm_expected_vel_limits = torch.tensor([1.0, 1.0, 1.2, 1.2, 1.5, 1.5], device=env.device)
    actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)

    for i in range(int(100 * env.max_episode_length)):
        # print(env.general_scale)
        # print(env.commands)
        # env.commands[:, 0] = 0
        # env.commands[:, 1] = 0
        # env.commands[:, 2] = 0
        #
        # env.commands[:, 4] = 0
        # env.commands[:, 5] = 0.3


        obs, _, rew, done, info = env.step(actions)
        if i == 0:
            robot_pos = env.root_states[0, :3].cpu().numpy()
            camera_position = robot_pos + np.array([0, 1, 1])
            env.set_camera(camera_position, robot_pos)
        # if 1:
        #     robot_pos = env.root_states[0, :3].cpu().numpy()
        #     camera_position = robot_pos + np.array([0, 1, 0.])
        #     env.set_camera(camera_position, robot_pos)
    print("Done")
if __name__ == '__main__':
    args = get_args()
    test_env(args)

