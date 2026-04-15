from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.a1.how_much.a1_how_much_config import A1HowMuchCfg
from legged_gym import LEGGED_GYM_ROOT_DIR
from isaacgym import gymtorch
import torch
import os


class A1HowMuch(LeggedRobot):
    cfg: A1HowMuchCfg

    def __init__(self, cfg: A1HowMuchCfg, sim_params, physics_engine, sim_device, headless):
        self.pd_policy = cfg.pd_policy.pd_policy
        if self.pd_policy:
            policy_path = os.path.join(LEGGED_GYM_ROOT_DIR, cfg.pd_policy.action_policy_path, 'exported', 'policies')
            self.action_policy = torch.jit.load(os.path.join(str(policy_path), 'policy_pos.pt')).to(sim_device)
            self.action_policy.eval()
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # step physics and render each frame
        self.render()
        self.rew_buf[:] = 0.
        time_step = 0
        max_time_step = 4
        if self.pd_policy:
            pos_actions = self.action_policy(self.obs_buf[:, :48].detach())
        else:
            pos_actions = self.actions
        while time_step < max_time_step:
            self.torques = self._compute_torques(pos_actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            time_step += 1
            self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        # pd controller
        actions_scaled = actions * self.cfg.control.action_scale
        pd_actions_scaled = self.actions * self.cfg.control.pd_action_scales
        control_type = self.cfg.control.control_type
        if control_type == "P":
            if self.pd_policy:
                torques = (pd_actions_scaled + self.p_gains) * (
                        actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains * self.dof_vel
            else:
                torques = self.p_gains * (
                        actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains * self.dof_vel
        elif control_type == "V":
            torques = self.p_gains * (actions_scaled - self.dof_vel) - self.d_gains * (
                    self.dof_vel - self.last_dof_vel) / self.sim_params.dt
        elif control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
