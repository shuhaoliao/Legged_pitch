from legged_gym.envs.go2.go2_arm.go2_arm_config import Go2ArmCfg
from legged_gym.envs.go2.go2_torque.go2_torque import GO2Torque
from legged_gym.utils.math import wrap_to_pi
from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float
from isaacgym import gymapi, gymutil
from isaacgym import gymtorch
import torch


class Go2Arm(GO2Torque):
    cfg = Go2ArmCfg

    def __init__(self, cfg: Go2ArmCfg, sim_params, physics_engine, sim_device, headless):
        self.cfg = cfg
        self.device = sim_device
        self.num_envs = self.cfg.env.num_envs
        self.load_low_level_controller()
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.activation_sign = torch.zeros(self.cfg.env.num_envs, 12, device=self.device)
        self.base_pos = self.root_states[:, :3].clone()
        self.robot_init_pos = torch.zeros(self.num_envs, 2, device=self.device)  # 机器人初始 xy 位置
        self.target_pos = torch.tensor(self.cfg.env.target_pos[:2], device=self.device, dtype=torch.float32)
        self.target_relative_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_distance = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_distance_norm = torch.zeros(self.num_envs, 1, device=self.device)
        self.previous_target_distance = torch.zeros(self.num_envs, 1, device=self.device)
        self.target_direction = torch.zeros(self.num_envs, 2, device=self.device)
        self.actions_out_of_limits = torch.zeros(self.num_envs, 5, device=self.device)
        self.clip_action = torch.zeros(self.num_envs, 5, device=self.device)
        self.head_pos_robot_frame = torch.tensor([0.285, 0.0, 0.01], device=self.device, dtype=torch.float
        ).unsqueeze(0).repeat(self.num_envs, 1)  # shape: (N, 3)
        self.pause_counter = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)

    def _init_buffers(self):
        super()._init_buffers()
        self.torques = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device,
                                   requires_grad=False)

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = (
                self.default_dof_pos * torch_rand_float(0.95, 1.05, (len(env_ids), self.num_dof), device=self.device))
        self.dof_vel[env_ids] = 0.
        self.activation_sign[env_ids] = 0.

        if self.add_noise:
            self.motor_fatigue[env_ids] = torch_rand_float(0, 0.2 * self.general_scale, (len(env_ids), 20),
                                                           device=self.device).squeeze(1)
        else:
            self.motor_fatigue[env_ids] = torch.zeros_like(self.motor_fatigue[env_ids])

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def check_termination(self):
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # TODO: robot close to target
        # 先判断是否到达目标
        reached_target = self.target_distance_norm.squeeze(-1) < 0.1
        low_speed = (torch.norm(self.base_lin_vel[:, :2], dim=1) < 0.1)
        low_ang_speed = (torch.norm(self.base_ang_vel, dim=1) < 0.1)
        # print("线速度:", self.base_lin_vel[:5, :2].cpu().numpy())
        # print("线速度:", self.clip_action[:5, :0].cpu().numpy())
        # print("角速度:", self.base_ang_vel[:5].cpu().numpy())
        # print("clip_action 速度（命令）:", self.clip_action[:5, 0].detach().cpu().numpy())
        # print("base_lin_vel 真实线速度:", self.base_lin_vel[:5, :3].detach().cpu().numpy())

        stop_condition = reached_target  & low_speed #& low_ang_speed
        # self.reset_buf |= stop_condition

        if stop_condition.any():
            print("✅ 任务完成：到达目标并静止，环境终止")
        # self.reset_buf |= reached_target
        # if reached_target.any():
        #     print("机器人到达目标，环境终止")

        # # 只有到达目标的环境才检查朝向角度
        # angle_condition = torch.zeros_like(reached_target, dtype=torch.bool)
        # if reached_target.any():
        #     angle_condition = self.facing_angle.squeeze(-1) < (5 * np.pi / 180)
        #     angle_condition &= reached_target  # 必须同时满足到达目标
        #
        # # 更新 reset 条件
        # self.reset_buf |= angle_condition
        # if angle_condition.any():
        #     print("机器人到达目标且朝向小于5度，环境终止")

        # 机器人翻倒检测
        flipped = self.projected_gravity[:, 2] > 0
        self.reset_buf |= flipped
        if flipped.any():
            print("机器人翻倒，环境提前终止")

        # 时间步超限
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf



        return self.reset_buf

    def load_low_level_controller(self):
        self.low_level_controller = torch.jit.load(self.cfg.low_level_policy.policy_path).to(self.device)
        self.low_level_obs_buf = torch.zeros(self.num_envs, self.cfg.low_level_policy.cfg.env.num_observations,
                                             dtype=torch.float, device=self.device, requires_grad=False)
        self.low_level_actions = torch.zeros(self.num_envs, self.cfg.low_level_policy.cfg.env.num_actions,
                                             dtype=torch.float, device=self.device, requires_grad=False)
        self.low_level_obs_scales = self.cfg.low_level_policy.cfg.normalization.obs_scales
        self.low_level_action_scales = self.cfg.low_level_policy.cfg.control.action_scale
        self.low_level_controller.eval()
        # noise
        self.low_level_noise = torch.zeros_like(self.low_level_obs_buf[0])
        self.low_level_add_noise = self.cfg.low_level_policy.cfg.noise.add_noise
        noise_scales = self.cfg.low_level_policy.cfg.noise.noise_scales
        noise_level = self.cfg.low_level_policy.cfg.noise.noise_level
        self.low_level_noise[:3] = noise_scales.lin_vel * noise_level * self.low_level_obs_scales.lin_vel
        self.low_level_noise[3:6] = noise_scales.ang_vel * noise_level * self.low_level_obs_scales.ang_vel
        self.low_level_noise[6:9] = noise_scales.gravity * noise_level
        self.low_level_noise[9:21] = noise_scales.dof_pos * noise_level * self.low_level_obs_scales.dof_pos
        self.low_level_noise[21:33] = noise_scales.dof_vel * noise_level * self.low_level_obs_scales.dof_vel
        self.low_level_noise[33:38] = 0.  # commands
        self.low_level_noise[38:49] = 0.  # actions
        self.low_level_noise[50:62] = noise_scales.fatigue * noise_level / 10

    def _get_noise_scale_vec(self, cfg):
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        # 62-62+8 last actions
        noise_vec[
        62 + 8:62 + 16] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos  # arm joint*8的last action和位置
        noise_vec[62 + 16:62 + 24] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel  # 8 joints vel
        noise_vec[86:92] = noise_scales.target_pos * noise_level  # 目标相对位置 (dx, dy，dz) 的位置3和距离3的噪声
        noise_vec[92:95] = noise_scales.target_vector * noise_level  # 目标相对位置 (dx, dy，dz) 的位置3和距离3的噪声

        return noise_vec

    def compute_target(self):

        # 计算目标点相对于机器人在世界坐标系下的偏移量：target_pos - robot_initial_pos
        dx = self.commands[:, 0] - self.base_pos[:, 0]
        dy = self.commands[:, 1] - self.base_pos[:, 1]
        dz = self.commands[:, 2] - self.base_pos[:, 2]


        # 拼接 dx, dy, dz 为向量（假设 shape 是 (N, )，和 self.base_quat 对齐）
        global_vec = torch.stack([dx, dy, dz], dim=-1)  # shape: (N, 3)

        # 转换到机器人坐标系下
        local_vec = quat_rotate_inverse(self.base_quat, global_vec)

        # 更新 target_relative_pos
        self.target_relative_pos = local_vec # [:, :2]

        self.target_distance_norm = torch.norm(self.target_relative_pos, dim=1)  # √(dx²+dy²+dz²)
        self.target_distance = torch.abs(self.target_relative_pos)  # (N, 3)

        self.target_dir = self.target_relative_pos / (self.target_distance_norm.unsqueeze(-1) + 1e-6)

        # === 计算 target 与头部的相对距离 ===

        # 头部在机器人坐标系下的位置（固定值）
        self.head_pos_robot_frame = torch.tensor(
            [0.285, 0.0, 0.01], device=self.device, dtype=torch.float
        ).unsqueeze(0).repeat(self.num_envs, 1)  # shape: (N, 3)

        # 计算 (target - head) 的向量
        self.target_relative_to_head = self.target_relative_pos - self.head_pos_robot_frame

        # 计算距离
        self.head_target_distance = torch.norm(self.target_relative_to_head, dim=1, keepdim=True)  # shape: (N, 1)

        # ===== ✅ 2. 目标方向单位向量 → 转到机器人坐标系 =====
        # 世界坐标系下的方向向量（单位向量）
        direction_world = self.commands[:, 3:6]  # [num_envs, 3]

        # 转换为机器人坐标系下
        direction_local = quat_rotate_inverse(self.base_quat, direction_world)

        # 存储（你可以在 observation 中使用）
        self.target_facing_vector = direction_local  # [num_envs, 3]

        # forward_vec = torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        # facing_vecs = quat_apply(self.base_quat, forward_vec)
        # target_vecs = self.commands[:, :3]
        # target_vecs = target_vecs / (torch.norm(target_vecs, dim=1, keepdim=True) + 1e-6)
        # facing_vecs = facing_vecs / (torch.norm(facing_vecs, dim=1, keepdim=True) + 1e-6)
        #
        # dot_products = torch.sum(facing_vecs * target_vecs, dim=1).clamp(-1.0, 1.0)
        # self.facing_angle = torch.acos(dot_products).unsqueeze(-1)  # shape: [num_envs, 1]
        # self.facing_cosine = dot_products.unsqueeze(-1)  # shape: [num_envs, 1]

    def clipped_actions(self):
        """限制动作范围到低级控制器可接受的范围"""
        action_min = torch.tensor([0.0, -0.5, -1.0, -0.5, 0.1], device=self.device)
        action_max = torch.tensor([1.0, 0.5, 1.0, 0.5, 0.5], device=self.device)
        self.actions_out_of_limits = -(self.actions[:, :5] - action_min).clip(max=0.)
        self.actions_out_of_limits += (self.actions[:, :5] - action_max).clip(min=0.)
        self.clip_action = torch.clip(self.actions[:, :5], action_min, action_max)
        # 强制 lin_vel 小于 0.2 时归零
        mask_lin_vel = (torch.abs(self.clip_action[:, 0]) < 0.1)
        self.clip_action[mask_lin_vel, 0] = 0.0

        # 强制 ang_vel 小于 0.2 时归零
        mask_ang_vel = (torch.abs(self.clip_action[:, 1]) < 0.2)
        self.clip_action[mask_ang_vel, 1] = 0.0

    def compute_low_level_observations(self):
        base_lin_vel = self.base_lin_vel
        # base_ang_vel = self.base_ang_vel
        # # === 新增部分：小于阈值直接归 0 ===
        # # 对线速度 (vx, vy, vz)

        # # 对角速度 (wx, wy, wz)
        # # self.base_ang_vel[torch.abs(self.base_ang_vel) < 0.2] = 0.0

        # TODO: try to limit your action[:, :6] within the range of your low level control accept
        command_pitch = self.clip_action[:, 3:4]
        height = self.clip_action[:, 4:5]
        low_level_obs_buf = torch.cat((base_lin_vel * self.obs_scales.lin_vel,
                                       self.base_ang_vel * self.obs_scales.ang_vel,
                                       self.projected_gravity,
                                       ((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos)[:, :12],
                                       (self.dof_vel * self.obs_scales.dof_vel)[:, :12],
                                       self.clip_action[:, :3] * self.commands_scale[:3],
                                       command_pitch * self.commands_scale[4],
                                       height * self.commands_scale[5],
                                       self.torques[:, :12],
                                       self.motor_fatigue[:, :12],
                                       ), dim=-1)

        if self.low_level_add_noise:
            low_level_obs_buf += (2 * torch.rand_like(low_level_obs_buf) - 1) * self.low_level_noise

        self.low_level_obs_buf = torch.where(
            torch.rand(self.num_envs, device=self.device).unsqueeze(1) > self.cfg.domain_rand.loss_rate,
            low_level_obs_buf, self.low_level_obs_buf)

    def compute_observations(self):
        obs_buf = torch.cat((
            self.low_level_obs_buf,  # 62
            self.actions[:, 5:],  # 8
            ((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos)[:, 12:],  # 8
            (self.dof_vel * self.obs_scales.dof_vel)[:, 12:],  # 8
            # self.target_relative_pos,  # 机器人相对目标的位置 dx, dy ,dz # 3
            self.target_dir,  # 3D 单位向量 (N, 3)
            self.target_distance,  # scalar (N, 3)
            self.target_facing_vector, # vector (N,3)
        ), dim=-1)

        if self.add_noise:
            obs_buf += (2 * torch.rand_like(obs_buf) - 1) * self.noise_scale_vec

        self.obs_buf = torch.where(
            torch.rand(self.num_envs, device=self.device).unsqueeze(1) > self.cfg.domain_rand.loss_rate,
            obs_buf, self.obs_buf
        )

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        self.actions = actions.to(self.device)
        self.clipped_actions()  # 限制动作范围
        self.compute_low_level_observations()
        self.low_level_actions = self.low_level_controller(self.low_level_obs_buf.detach()).detach()
        # self.activation_sign = torch.sign(self.low_level_actions)

        near_target = (self.target_distance_norm.squeeze(-1) < 0.1)
        if near_target.any():
            print("🛑 到点强制归零:", near_target.nonzero(as_tuple=False).squeeze(-1).cpu().numpy())
            # 把低层动作对应的环境强制清零
            self.low_level_actions[near_target] = 0.0
            # 同时把高层动作也归零（为了更保险）
            self.clip_action[near_target, :] = 0.0

        cat_actions = torch.cat((self.low_level_actions, self.actions[:, 5:]), dim=1)

        # step physics and render each frame
        self.render()
        self.rew_buf[:] = 0.
        while self.current_dt * self.current_freq < 1:
            self.torques = self._compute_torques(cat_actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.current_dt += self.dt
            self.post_physics_step()
        self.current_dt %= (1 / self.current_freq)

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        # 黄色目标，蓝色本体
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        sphere_geom_1 = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(0, 1, 1))
        # target_direction = torch.cat((self.target_direction, torch.zeros((self.num_envs, 1), device=self.device)),dim=-1)
        target_direction = self.target_relative_pos  # shape: (num_envs, 3)



        for i in range(self.num_envs):
            sphere_pose = gymapi.Transform(gymapi.Vec3(self.commands[i, 0], self.commands[i, 1], self.commands[i, 2]), r=None)
            #画目标点
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            target_point = quat_apply_yaw(self.base_quat[i], target_direction).cpu().numpy()
            x = base_pos[0] + target_point[i, 0]
            y = base_pos[1] + target_point[i, 1]
            z = base_pos[2] + target_point[i, 2]
            sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
            # gymutil.draw_lines(sphere_geom_1, self.gym, self.viewer, self.envs[i], sphere_pose)

            #画机身方向
            # （蓝线）当前机身朝向（x 轴方向 → 世界坐标）
            base_pos = self.root_states[i, :3].cpu().numpy()
            base_quat = self.base_quat[i].unsqueeze(0)
            forward_vec = torch.tensor([1.0, 0.0, 0.0], device=self.device).unsqueeze(0)
            facing_vec = quat_apply(base_quat, forward_vec).squeeze(0).cpu().numpy()
            facing_vec = facing_vec / (np.linalg.norm(facing_vec) + 1e-6) * 0.5
            gymutil.draw_line(gymapi.Vec3(*base_pos), gymapi.Vec3(*(base_pos + facing_vec)),
                              gymapi.Vec3(0.0, 1.0, 1.0),
                              self.gym, self.viewer, self.envs[i])

            # # （黄线）目标方向）
            # target_point = self.commands[i, :3].cpu().numpy()
            # # 从世界原点指向目标点的方向向量（就是 target_point 向量本身）
            # direction_vec = target_point / (np.linalg.norm(target_point) + 1e-6)  # 单位向量
            # direction_vec = direction_vec * 0.5  # 可视化长度
            # # 起点：目标点
            # start = gymapi.Vec3(*target_point)
            # end = gymapi.Vec3(*(target_point + direction_vec))
            # # 可视化线段（方向向外延伸）
            # gymutil.draw_line(gymapi.Vec3(*target_point), gymapi.Vec3(*(target_point + direction_vec)),
            #                   gymapi.Vec3(0.0, 1.0, 0.0),  # 💚 绿色方向线
            #                   self.gym, self.viewer, self.envs[i])

            # ===== 🔴 画出 commands[:, 3:6] 中的目标方向向量（单位向量，红色线） =====
            # 起点：目标点位置（commands[:, 0:3]）
            target_pos = self.commands[i, 0:3].cpu().numpy()
            target_dir = self.commands[i, 3:6].cpu().numpy()
            target_dir = target_dir / (np.linalg.norm(target_dir) + 1e-6)  # 单位化（保险起见）

            # 可视化缩放一下长度
            arrow_scale = 0.5
            arrow_end = target_pos + target_dir * arrow_scale

            gymutil.draw_line(
                gymapi.Vec3(*target_pos),
                gymapi.Vec3(*arrow_end),
                gymapi.Vec3(1.0, 0.0, 0.0),  # 🔴 红色
                self.gym, self.viewer, self.envs[i]
            )


    def post_physics_step(self):
        """ Check terminations, compute observations and rewards
            Calls self._post_physics_step_callback() for common computations
            Calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.base_pos = self.root_states[:, :3]

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        # 更新目标点的相对位置
        self.compute_target()

        # self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()

        self.previous_target_distance = self.target_distance_norm.detach().clone()

        self.reset_idx(env_ids)
        self.compute_observations()

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_base_lin_vel[:] = self.base_lin_vel[:]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

        if self.common_step_counter % 100 == 0:  # 每 100 步打印一次，避免太多输出
            env_ids = torch.arange(self.num_envs, device=self.device)

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()

    def _compute_torques(self, actions):
        self._update_growth_scale()
        actions_scaled = actions[:, :12] * self.cfg.control.action_scale
        self.torques_action = actions_scaled
        torques_limits = self.current_torque_limit_scale * self.torque_limits
        # muscle activation process
        if self.cfg.control.activation_process:
            current_activation_sign = torch.tanh(self.torques_action / torques_limits[:12])
            activation_sign = (current_activation_sign - self.activation_sign) * 0.4 + self.activation_sign
        else:
            activation_sign = self.torques_action / torques_limits
        self.activation_sign = torch.where(
            torch.rand(self.num_envs, device=self.device).unsqueeze(1) > self.cfg.domain_rand.loss_rate,
            activation_sign, self.activation_sign)
        # hill model
        if self.cfg.control.hill_model:
            torques = self.activation_sign * torques_limits[:12] * (
                    1 - torch.sign(self.activation_sign) * self.dof_vel[:, :12] / self.dof_vel_limits[:12])
            torques_for_arm = torch.zeros(self.num_envs, 8, device=self.device)
            self.torques = torch.cat((torques, torques_for_arm), dim=1)
        else:
            torques = self.activation_sign * torques_limits[:12]
            torques_for_arm = torch.zeros(self.num_envs, 8, device=self.device)
            self.torques = torch.cat((torques, torques_for_arm), dim=1)
        # fatigue
        if self.cfg.control.motor_fatigue:
            self.motor_fatigue += torch.abs(self.torques) * self.dt
            self.motor_fatigue *= 0.9
        else:
            self.motor_fatigue = torch.zeros_like(self.motor_fatigue)

        # 手动覆盖机械臂关节的力矩为 PD 控制输出
        arm_target = self.default_dof_pos[0, 12:]
        kp = 5.0
        kd = 0.1
        arm_torques = kp * (arm_target - self.dof_pos[:, 12:]) - kd * self.dof_vel[:, 12:]
        self.torques[:, 12:] = arm_torques

        return self.torques

    def _resample_commands(self, env_ids):

        # 更新 commands 中的目标点位置：机器人机身的世界坐标位置+偏移量
        # 偏移量：在 [-10, 10] 范围内随机采样 dx 和 dy：生成env_ids个[0,1]的随机数，乘20再减10->[-10,10]的随机数
        self.commands[env_ids, 0] = (self.base_pos[env_ids, 0] +
        torch_rand_float(self.command_ranges["target_x"][0],
                         self.command_ranges["target_x"][1],
                         (len(env_ids), 1), device=self.device).squeeze(1))

        self.commands[env_ids, 1] = (self.base_pos[env_ids, 1] +
        torch_rand_float(self.command_ranges["target_y"][0],
                         self.command_ranges["target_y"][1],
                         (len(env_ids), 1), device=self.device).squeeze(1))

        self.commands[env_ids, 2] = (self.base_pos[env_ids, 2] +
                                     torch_rand_float(self.command_ranges["target_z"][0],
                                                      self.command_ranges["target_z"][1],
                                                      (len(env_ids), 1), device=self.device).squeeze(1))

        # print(f"target_pos: {self.commands[env_ids, 0],self.commands[env_ids, 1]}")


        azimuth = torch_rand_float(
            self.command_ranges["azimuth"][0], self.command_ranges["azimuth"][1],
            (len(env_ids), 1), device=self.device).squeeze(1)

        elevation = torch_rand_float(
            self.command_ranges["elevation"][0], self.command_ranges["elevation"][1],
            (len(env_ids), 1), device=self.device).squeeze(1)

        self.commands[env_ids, 3] = torch.cos(elevation) * torch.cos(azimuth)
        self.commands[env_ids, 4] = torch.cos(elevation) * torch.sin(azimuth)
        self.commands[env_ids, 5] = torch.sin(elevation)

    ##############################################################################################################

    def _reward_facing_target(self):
        # make it to a unit tensor
        return torch.exp(self.target_dir[:, 0])

    # def _reward_action_zero_at_target(self):
    #     # near_target：判断是否在目标范围内（比如 0.2m）
    #     near_target = (self.target_distance_norm.squeeze(-1) < 0.5).float()
    #     # high level 的 action（影响 low level 的 5 维）
    #     # 注意这里你只管 action[0] 和 action[1]
    #     vel_action = torch.abs(self.clip_action[:, 0])  # 速度绝对值 [num_envs]
    #     ang_action = torch.abs(self.clip_action[:, 1])  # 角速度绝对值 [num_envs]
    #
    #     # 奖励 = 两个都接近 0
    #     action_norm = vel_action + ang_action
    #     reward = torch.exp(-action_norm * 5.0)  # 越接近 0 越奖励高
    #
    #     final_reward = near_target * reward  # 只有到目标点时才激活
    #     return final_reward

    def _reward_stop_at_target(self):
        near_target = (self.target_distance_norm.squeeze(-1) < 0.5).float()  # [num_envs]
        lin_vel_norm = torch.norm(self.base_lin_vel[:, :2], dim=1)  # 平面线速度
        # ang_vel_abs = torch.abs(self.base_ang_vel[:, 0])  # [num_envs]
        stop_reward = torch.exp(-lin_vel_norm * 5.0) #1 - torch.tanh(lin_vel_norm / 0.5)   # 越静止越接近 1
        final_reward = near_target * stop_reward  # 只有在 near_target 时才激活
        return final_reward

    def _reward_action_out_of_limits(self):
        return torch.sum(self.actions_out_of_limits, dim=1)

    def _reward_smooth(self):
        # 惩罚动作的绝对值，或者速度差分
        return - torch.mean(torch.abs(self.actions), dim=1)


    def _reward_reach_target(self):
        """奖励机器人接近目标点 (x, y，z)"""
        reward_x = 1 - torch.tanh(self.target_distance[:, 0] / 2)
        reward_y = 1 - torch.tanh(self.target_distance[:, 1] / 0.1)
        reward_z = 1 - torch.tanh(self.target_distance[:, 2] / 0.1)
        # print("机身 z 坐标：", self.root_states[:, 2].cpu().numpy())
        # print("目标 z 坐标：", self.commands[:, 2].cpu().numpy())
        reward = reward_x #+ reward_y + reward_z
        return reward.squeeze(-1)  # shape [num_envs]

    def _reward_close_target(self):
        reward_z = 1 - torch.tanh(self.target_distance[:, 2] / 0.2)
        return reward_z

    def _reward_face_target_vector(self):
        cosine_sim = torch.sum(self.forward_vec * self.target_facing_vector, dim=1).clamp(-1.0, 1.0)
        # distance_weight = 1 - torch.tanh(self.target_distance_norm.squeeze(-1) / 0.5)

        reward = torch.exp(5.0 * (cosine_sim - 1.0)) # * distance_weight # 越靠近对齐越接近 1
        return reward

    def _reward_pitch_align(self):
        """鼓励机器人 pitch 与目标方向中的 elevation 对齐"""
        pitch = -self.projected_gravity[:, 0]  # 当前 pitch proxy
        elevation = self.commands[:, 5]  # 目标方向向量的 z 分量（sin(elev)）

        reward = torch.exp(-torch.abs(pitch - elevation) / 0.2)
        return reward

    # def _reward_facing_direction(self):
    #     cosine_sim = self.facing_cosine.squeeze(-1)
    #     rewards = (cosine_sim + 1) / 2
    #     return rewards

    # def _reward_reach_target_xoy(self):
    #     """奖励机器人接近目标点 (x, y)"""
    #     # 当前在机器人坐标系下的 XY 平面距离
    #     xy_distance = torch.norm(self.target_distance[:, :2], dim=1, keepdim=True)  # shape [num_envs, 1]
    #     # 奖励设计：距离越小，奖励越高，可以用 1 / (1 + d) 防止除零
    #     reward = 1 - torch.tanh(xy_distance / 0.3)
    #     return reward.squeeze(-1)  # shape [num_envs]

    # def _reward_reach_target_z(self):
    #     """奖励机器人在达到 XY 目标后继续调整到目标 Z 高度"""
    #     # 计算 XY 平面距离
    #     # 用 target_distance 的前两维 (x, y)
    #     xy_distance = torch.norm(self.target_distance[:, :2], dim=1)  # shape [num_envs]
    #     xy_threshold = 0.1  # 阈值，比如 10 cm 内算接近
    #     near_xy = xy_distance < xy_threshold  # shape [num_envs], bool
    #
    #     # Z 轴误差直接用 target_distance 的 z 分量
    #     z_diff = torch.abs(self.target_distance[:, 2])  # shape [num_envs]
    #
    #     # 奖励设计
    #     z_reward = (1 - torch.tanh(z_diff / 0.2)) * near_xy.float()
    #
    #     print("机身 z 坐标：", self.root_states[:, 2].cpu().numpy())
    #     print("目标 z 坐标：", self.commands[:, 2].cpu().numpy())
    #
    #     return z_reward.squeeze(-1)  # shape [num_envs]



    # def _reward_leave_target(self):
    #     """
    #         当这一步比上一步更远时，给予惩罚。
    #     """
    #     # 当前距离
    #     current_distance = self.target_distance_norm.squeeze(-1)  # [num_envs]
    #     # 上一步的距离
    #     prev_distance = self.previous_target_distance.squeeze(-1)  # [num_envs]
    #
    #     # 差分（越小越好，如果变远则为正数）
    #     diff = current_distance - prev_distance  # >0 表示变远，<0 表示靠近
    #
    #     # 只惩罚变远的部分
    #     penalty = torch.clamp(diff, min=0.0)
    #     reward = -torch.exp(penalty * 10.0) + 1  # 10.0 可调
    #     return reward
    #
    # def _reward_distance_target(self):
    #     return self.target_distance.squeeze(-1)

    # def _reward_actions_num(self):
    #     return torch.sum(torch.abs(self.actions[:,:5]), dim=1)

    #
    # def _reward_move_direction(self):
    #     # 提取 base 的 yaw（使用前向向量旋转方式）
    #     forward = quat_apply(self.base_quat, self.forward_vec)
    #     yaw = torch.atan2(forward[:, 1], forward[:, 0])
    #
    #     # 目标方向 = 目标位置 - 当前 base 位置
    #     target_vec = self.commands[:, :2] - self.base_pos[:, :2]
    #     target_yaw = torch.atan2(target_vec[:, 1], target_vec[:, 0])
    #
    #     # 差值角度归一化到 [-pi, pi]
    #     diff = torch.abs(wrap_to_pi(yaw - target_yaw))
    #
    #     # 奖励 = 越接近方向越高
    #     reward = torch.exp(-diff)
    #     return reward
    #
    # def _reward_push_towards_goal(self):
    #     vel_xy = self.base_lin_vel[:, :2]
    #     target_vec = self.commands[:, :2] - self.base_pos[:, :2]
    #     cos_sim = torch.nn.functional.cosine_similarity(vel_xy, target_vec, dim=1)
    #     reward = (cos_sim + 1.0) / 2.0
    #     return reward
    #
    # def _reward_action_smoothness(self):
    #     diff = torch.norm(self.actions - self.last_actions, dim=1)
    #     reward = torch.exp(-diff)
    #     return reward
    #
    # def _reward_upright_posture(self):
    #     z_axis = torch.tensor([0, 0, -1], device=self.device)
    #     cos_sim = torch.nn.functional.cosine_similarity(self.projected_gravity, z_axis.unsqueeze(0), dim=1)
    #     reward = (cos_sim + 1.0) / 2.0
    #     return reward
