# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR
import os

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, export_policy_as_jit, export_estimator_as_jit, task_registry_est, Logger


import numpy as np
import torch

import csv

def _flatten_dict(d: dict) -> dict:
    """把 dict 里 ndarray/list 展开成 key_0, key_1...，标量保持不变"""
    out = {}
    for k, v in d.items():
        if v is None:
            continue
        if np.isscalar(v):
            out[k] = float(v)
        else:
            arr = np.asarray(v).reshape(-1)
            for i, x in enumerate(arr):
                out[f"{k}_{i}"] = float(x)
    return out


class CSVLogger:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._rows = []

    def log_states(self, d: dict, step: int = None, dt: float = None):
        row = dict(d)

        if step is not None:
            row["step"] = int(step)
        if dt is not None and step is not None:
            row["t"] = float(step * dt)

        row = _flatten_dict(row)
        self._rows.append(row)

    def dump(self):
        if not self._rows:
            print("[CSVLogger] nothing to dump")
            return

        # 所有列名取并集
        fieldnames = sorted({k for r in self._rows for k in r.keys()})

        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self._rows:
                writer.writerow(r)

        print(f"[CSVLogger] wrote {len(self._rows)} rows to {self.csv_path}")


def play(args):
    env_cfg, train_cfg = task_registry_est.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    env_cfg.env.episode_length_s = 20
    env_cfg.control.control_type = 'T'
    env_cfg.test.use_test = True
    env_cfg.test.checkpoint = 8000
    env_cfg.test.vel = torch.tensor([0.0, 0.0, 0., 0.0, 0.0,0.0], dtype=torch.float32)

    env_cfg.control.activation_process = True
    env_cfg.control.hill_model = True
    env_cfg.control.motor_fatigue = True
    env_cfg.commands.heading_command = True

    env_cfg.terrain.mesh_type = 'plane'  # 'trimesh'
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = True
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.terrain.terrain_proportions = [0, 1, 0, 0, 0]

    # prepare environment
    env, _ = task_registry_est.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()
    estimator_obs = torch.zeros(env_cfg.env.num_envs, 10 * (env_cfg.env.num_observations - 3)).to(env.device)
    # env, _ = task_registry_est.make_env(name=args.task, args=args, env_cfg=env_cfg)
    # 重置一次环境，拿到 obs 和 estimator_obs（第三个返回）
    # obs, _, estimator_obs, rews, dones, infos = env.reset()

    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry_est.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)

    # export policy as a jit module (used to run it from C++)
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)
        est_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'estimator')
        export_estimator_as_jit(ppo_runner.alg.actor_critic.encoder, est_path)
        print('Exported estimator as jit script to: ', est_path)


    logger = Logger(env.dt)
    robot_index = 0  # which robot is used for logging
    joint_index = 10  # which joint is used for logging
    stop_state_log = int(2 / env.dt)  # number of steps before plotting states
    stop_rew_log = env.max_episode_length + 1  # number of steps before print average episode rewards
    img_idx = 0
    vel_x = 0.2
    change_vel = 0.1

    csvlogger = CSVLogger("quadruped.csv")

    for i in range(10 * int(env.max_episode_length)):
        # actions = policy(obs.detach())
        actions = policy(obs.detach(), estimator_obs.detach())
        # actions[:, 4] = 0.3
        obs, _, rews, dones, infos = env.step(actions.detach())
        # obs, _, estimator_obs, rews, dones, infos = env.step(actions.detach())
        foot_z = env.rigid_body_states[0, env.feet_indices, 2].cpu().numpy()
        estimator_obs = infos["estimator_observations"]
        if CHANGE_VEL:
            if i % 100 == 0:
                # if vel_x > 2.0 or vel_x < 0.2:
                #     change_vel = -change_vel
                vel_x += change_vel
                # vel_x = 1.5
                # body_height = 0.5
                if "target_pitch" not in locals():
                    target_pitch = 0.0
                    pitch_step = 0.1
                # 让 target_pitch 在 [-0.5, 0.5] 之间变化
                target_pitch += pitch_step
                if target_pitch >= 0.5 or target_pitch <= -0.5:
                    pitch_step *= -1  # 反转方向

                if "body_height" not in locals():
                    body_height = 0.15
                    body_height_step = 0.05
                # 让 target_pitch 在 [-0.5, 0.5] 之间变化
                body_height += body_height_step
                if body_height >= 0.5 or body_height <= 0.15:
                    body_height_step *= -1  # 反转方向
                env_cfg.test.vel = torch.tensor([0.5, 0.0, 0.0, 0, 0, 0.33], dtype=torch.float32)
                # print("Current commands:", env.commands.cpu().numpy())
                # ---- Print 12 joint torques ----
                # env.torques shape: [num_envs, num_dofs]
                torques_12 = env.torques[robot_index, :12].detach().cpu().numpy()
                # print("Joint Torques (12 DOF):", torques_12)


        if RECORD_FRAMES:
            if i % 2:
                filename = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported',
                                        'frames', f"{img_idx}.png")
                env.gym.write_viewer_image_to_file(env.viewer, filename)
                img_idx += 1
        if MOVE_CAMERA:
            robot_pos = env.root_states[0, :3].cpu().numpy()
            camera_position = robot_pos + np.array([0, 1, 0])
            env.set_camera(camera_position, robot_pos)
        if 0<i < 800:
            csvlogger.log_states(
                {
                    # 'actions': actions[robot_index].detach().cpu().numpy(),
                    # 'dof_pos_target': actions[robot_index, joint_index].item() * env.cfg.control.action_scale,

                    'fl_dof_vel_hipx':env.dof_vel[robot_index, 0].item(),
                    'fl_dof_vel_hipy': env.dof_vel[robot_index, 1].item(),
                    'fl_dof_vel_knee': env.dof_vel[robot_index, 2].item(),
                    'fr_dof_vel_hipx': env.dof_vel[robot_index, 3].item(),
                    'fr_dof_vel_hipy': env.dof_vel[robot_index, 4].item(),
                    'fr_dof_vel_knee': env.dof_vel[robot_index, 5].item(),
                    'rl_dof_vel_hipx': env.dof_vel[robot_index, 6].item(),
                    'rl_dof_vel_hipy': env.dof_vel[robot_index, 7].item(),
                    'rl_dof_vel_knee': env.dof_vel[robot_index, 8].item(),
                    'rr_dof_vel_hipx': env.dof_vel[robot_index, 9].item(),
                    'rr_dof_vel_hipy': env.dof_vel[robot_index, 10].item(),
                    'rr_dof_vel_knee': env.dof_vel[robot_index, 11].item(),

                    'fl_dof_torque_hipx': env.torques[robot_index, 0].item(),
                    'fl_dof_torque_hipy': env.torques[robot_index, 1].item(),
                    'fl_dof_torque_knee': env.torques[robot_index, 2].item(),
                    'fr_dof_torque_hipx': env.torques[robot_index, 3].item(),
                    'fr_dof_torque_hipy': env.torques[robot_index, 4].item(),
                    'fr_dof_torque_knee': env.torques[robot_index, 5].item(),
                    'rl_dof_torque_hipx': env.torques[robot_index, 6].item(),
                    'rl_dof_torque_hipy': env.torques[robot_index, 7].item(),
                    'rl_dof_torque_knee': env.torques[robot_index, 8].item(),
                    'rr_dof_torque_hipx': env.torques[robot_index, 9].item(),
                    'rr_dof_torque_hipy': env.torques[robot_index, 10].item(),
                    'rr_dof_torque_knee': env.torques[robot_index, 11].item(),

                    # 'dof_pos': env.dof_pos[robot_index, joint_index].item(),
                    # 'dof_vel': env.dof_vel[robot_index, joint_index].item(),
                    # 'dof_torque': env.torques[robot_index, joint_index].item(),
                    'command_x': env.commands[robot_index, 0].item(),
                    'command_y': env.commands[robot_index, 1].item(),
                    'command_yaw': env.commands[robot_index, 2].item(),
                    'base_vel_x': env.base_lin_vel[robot_index, 0].item(),
                    'base_vel_y': env.base_lin_vel[robot_index, 1].item(),
                    'base_vel_z': env.base_lin_vel[robot_index, 2].item(),
                    'base_vel_yaw': env.base_ang_vel[robot_index, 2].item(),
                    'contact_forces_z': env.contact_forces[robot_index, env.feet_indices, 2].cpu().numpy(),
                    # 'base_height': env.root_states[robot_index, 2].item(),
                    # 'torques': env.torques[robot_index].cpu().numpy(),
                    # 'dof_vels': env.dof_vel[robot_index].cpu().numpy(),
                    # 'dof_poss': env.dof_pos[robot_index].cpu().numpy(),
                    # 'foot_z': foot_z,
                    # 'energy': env.energy[robot_index].item(),
                },
                step = i,
                dt = env.dt,
            )
        elif i == 800:
            csvlogger.dump()
            # logger.plot_states()
        # if 0 < i < stop_rew_log:
        #     if infos["episode"]:
        #         num_episodes = torch.sum(env.reset_buf).item()
        #         if num_episodes > 0:
        #             logger.log_rewards(infos["episode"], num_episodes)
        # elif i == stop_rew_log:
        #     logger.print_rewards()


if __name__ == '__main__':
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    MOVE_CAMERA = True
    CHANGE_VEL = True
    args = get_args()
    play(args)
