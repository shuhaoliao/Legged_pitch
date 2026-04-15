from legged_gym.envs import LeggedRobot
import torch

class A1TorqueUCBK(LeggedRobot):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def _init_buffers(self):
        super()._init_buffers()
        self.last_dof_pos = torch.zeros_like(self.dof_pos)
        self.hip_indices = []
        self.thigh_indices = []
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            if 'hip_joint' in name:
                self.hip_indices.append(i)
            if 'thigh_joint' in name:
                self.thigh_indices.append(i)
        self.torque_limits = torch.ones(self.num_dofs, device=self.device) * 33.0
        
    def post_physics_step(self):
        super().post_physics_step()
        self.last_dof_pos[:] = self.dof_pos[:]

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self.last_dof_pos[env_ids] = 0.
        
    def _reward_hip(self):
        hip_diff = torch.abs(self.dof_pos[:, self.hip_indices] - self.last_dof_pos[:, self.hip_indices])
        return -torch.sum(hip_diff, dim=1)
    
    def _reward_thigh(self):
        thigh_diff = torch.abs(self.dof_pos[:, self.thigh_indices] - self.last_dof_pos[:, self.thigh_indices])
        return -torch.sum(thigh_diff, dim=1)