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

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.nn.modules import rnn


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(self, num_actor_obs,
                 num_critic_obs,
                 num_actions,
                 actor_hidden_dims=[256, 256, 256],
                 critic_hidden_dims=[256, 256, 256],
                 activation='elu',
                 init_noise_std=1.0,
                 **kwargs):
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str(
                [key for key in kwargs.keys()]))
        super(ActorCritic, self).__init__()

        activation = get_activation(activation)

        mlp_input_dim_a = num_actor_obs + 16
        mlp_input_dim_c = num_critic_obs

        # Policy
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        # encoder
        encoder_layers = []
        encoder_layers.append(nn.Linear((num_actor_obs - 3) * 10, actor_hidden_dims[0]))
        encoder_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                # encoder_layers.append(nn.Linear(actor_hidden_dims[l], 3 + 16))
                # 3 (直通) + 16(mu) + 16(logvar)
                encoder_layers.append(nn.Linear(actor_hidden_dims[l], 3 + 32))
            else:
                encoder_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                encoder_layers.append(activation)
        self.encoder = nn.Sequential(*encoder_layers)


        # decoder
        decoder_layers = []
        decoder_layers.append(nn.Linear(16, actor_hidden_dims[0]))
        decoder_layers.append(activation)
        decoder_layers.append(nn.Linear(actor_hidden_dims[0], num_actor_obs - 3))
        self.decoder = nn.Sequential(*decoder_layers)

        # Value function
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean * 0. + self.std)

    def reparameterise(self, mean, logvar):
        logvar = torch.clamp(logvar, -10.0, 10.0)  # 数值保护，避免 exp 溢出
        std = torch.exp(0.5 * logvar)  # 明确叫 std，更符合数学含义
        eps = torch.randn_like(std)  # ε ~ N(0,1)
        return mean + std * eps

    def encode(self, estimator_observations, return_all=False):
        """
        Encode the observations to a latent space.
        :param estimator_observations: observations to encode
        :return: encoded observations
        """
        # AE:
        # z = self.encoder(estimator_observations)  # → [B, 16]

        # VAE:
        h = self.encoder(estimator_observations)  # [B, 3+32]
        passthrough = h[:, :3]
        mu = h[:, 3:3 + 16]
        logvar = h[:, 3 + 16:3 + 32]
        z = self.reparameterise(mu, logvar) # if self.training else mu
        if return_all:
            return passthrough, mu, logvar, z
        return torch.cat([passthrough, z], dim=-1)  # 兼容原来 19 维输入的 actor



    # def loss_fn(self, observations, next_observations, estimator_observations):
    #     estimator_output = self.encode(estimator_observations)
    #     vel_loss = torch.nn.MSELoss()(observations[:, :3], estimator_output[:, :3])
    #     decode_loss = torch.nn.MSELoss()(self.decoder(estimator_output[:, 3:]), next_observations[:, 3:])
    #     return vel_loss + decode_loss

    def _kl_gauss(self, mu, logvar):
        # KL( N(mu, σ^2) || N(0, I) ) = -0.5 * Σ(1 + logvar - mu^2 - exp(logvar))
        return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)).mean()

    def loss_fn(self, observations, next_observations, estimator_observations, beta=0.05):
        """
        observations:          [B, num_actor_obs]         当前观测
        next_observations:     [B, num_actor_obs]         下一时刻观测（或当前）
        estimator_observations:[B, (num_actor_obs-3)*T]   拼接的历史观测（输入 VAE）
        beta: VAE 中 KL 项的权重
        """
        passthrough, mu, logvar, z = self.encode(estimator_observations, return_all=True)

        # === 1. 监督 passthrough 模拟当前观测中的前三维（例如速度 vx, vy, yaw） ===
        vel_loss = F.mse_loss(passthrough, observations[:, :3], reduction='mean')

        # === 2. 重构其余 observation（num_actor_obs - 3） ===
        recon = self.decoder(z)  # [B, num_actor_obs - 3]
        target = next_observations[:, 3:]  # 预测的是下一帧非速度部分，也可改为 observations[:, 3:]
        decode_loss = F.mse_loss(recon, target, reduction='mean')

        # === 3. KL divergence 正则项 ===
        kl_loss = self._kl_gauss(mu, logvar)

        # === 4. 加权合并总损失 ===
        return vel_loss + decode_loss + beta * kl_loss


    def act(self, observations, **kwargs):
        if 'estimator_output' in kwargs:
            estimator_output = kwargs['estimator_output']
            observations = torch.cat((observations[:, 3:], estimator_output.detach()), dim=-1)
        self.update_distribution(observations)
        return self.distribution.sample()


    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, estimator_obs):
        # estimator_output = self.encode(estimator_obs)
        h = self.encoder(estimator_obs)
        passthrough = h[:, :3]
        mu = h[:, 3:3 + 16]
        estimator_output = torch.cat((passthrough.detach(), mu.detach()), dim=-1)  # [B, 19]
        observations = torch.cat((observations[:, 3:], estimator_output.detach()), dim=-1)
        actions_mean = self.actor(observations)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value


def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
