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

    for i in range(int(100 * env.max_episode_length)):
        # print(env.general_scale)
        # print(env.commands)
        actions = 0 * torch.ones(env.num_envs, env.num_actions, device=env.device)
        # actions[:, 0] = 0.
        # actions[:, 3] = 0.
        # actions[:, 4] = 0
        #
        # actions[0, 5] = 0.1 # joint1 (DOF index 12)
        actions[0, 5] = 0.2 if (i // 100) % 2 == 0 else -0.2

        # actions[0, 6] = 0.
        # actions[0, 7] = 0. # joint3 (DOF index 14)
        # actions[0, 8] = 0.
        # actions[0, 9] = 5.0
        # actions[0, 10] = 5.0

        # arm_vel = env.dof_vel[:, -6:]  # shape: [num_envs, 6]
        #
        # print(f"Step {i}")
        # print("当前机械臂关节速度: ", arm_vel.cpu().numpy())
        # print("速度上限: ", arm_expected_vel_limits.cpu().numpy())
        # print("是否超限: ", (torch.abs(arm_vel) > arm_expected_vel_limits).cpu().numpy())


        obs, _, rew, done, info = env.step(actions)

        if i % 50 == 0:
            print(f"[step {i}] mouth_roll (deg):",env.dof_pos[0, 6].item() * 180 / np.pi)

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











