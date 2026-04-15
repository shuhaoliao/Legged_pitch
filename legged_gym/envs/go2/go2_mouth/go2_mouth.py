from legged_gym.envs.go2.go2_mouth.go2_mouth_config import Go2MouthCfg
from legged_gym.envs.go2.go2_torque.go2_torque import GO2Torque
from legged_gym.utils.math import wrap_to_pi
from isaacgym.torch_utils import *
from isaacgym.torch_utils import get_euler_xyz
from isaacgym import gymtorch, gymapi, gymutil
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float
from isaacgym import gymapi, gymutil
from isaacgym import gymtorch
from legged_gym import LEGGED_GYM_ROOT_DIR
import torch
import os



class Go2Mouth(GO2Torque):
    cfg = Go2MouthCfg

    def __init__(self, cfg: Go2MouthCfg, sim_params, physics_engine, sim_device, headless):
        self.cfg = cfg
        self.device = sim_device
        self.num_envs = self.cfg.env.num_envs
        self.load_low_level_controller()
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.activation_sign = torch.zeros(self.cfg.env.num_envs, 13, device=self.device)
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
        self.smoothed_command = torch.zeros(self.num_envs, 5, device=self.device)
        self.low_level_commands = torch.zeros(self.num_envs, 5, device=self.device)
        self.last_dof_pos = torch.zeros_like(self.dof_pos)
        self.last_last_dof_pos = torch.zeros_like(self.dof_pos)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.base_tar_distance = torch.zeros(self.num_envs, 1, device=self.device)
        self.success_reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.arm_expected_vel_limits = torch.tensor([1.0, 1.0, 1.2, 1.2, 1.5, 1.5], device=self.device)


    def _init_buffers(self):
        super()._init_buffers()
        self.torques = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device,
                                   requires_grad=False)
        self.last_torques = torch.zeros_like(self.torques)
        self.last_last_torques = torch.zeros_like(self.torques)
        self.low_level_obs_history = torch.zeros(self.num_envs, 10, self.low_level_obs_buf.shape[-1], device=self.device)

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = (
                self.default_dof_pos * torch_rand_float(0.95, 1.05, (len(env_ids), self.num_dof), device=self.device))
        self.dof_vel[env_ids] = 0.
        self.activation_sign[env_ids] = 0.

        # print("💡 reset 初始 dof_pos:", self.dof_pos[0, 12:])
        # print("💡 default_dof_pos:", self.default_dof_pos[0, 12:])

        if self.add_noise:
            self.motor_fatigue[env_ids] = torch_rand_float(0, 0.2 * self.general_scale, (len(env_ids), 13),
                                                           device=self.device).squeeze(1)
        else:
            self.motor_fatigue[env_ids] = torch.zeros_like(self.motor_fatigue[env_ids])

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment,
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

        # 打印刚体名称
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        print("Rigid body names:", body_names)
        dof_names = self.gym.get_asset_dof_names(robot_asset)
        print("DOF names:", dof_names)

        self.robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        robot_link_dict = self.gym.get_asset_rigid_body_dict(self.robot_asset)
        self.hand_index = robot_link_dict[self.cfg.asset.arm_gripper_name]
        self.mouth_joint_index = robot_link_dict[self.cfg.asset.arm_gripper_joint_name]

        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        print("Number of DOFs:", self.num_dofs)
        for i, name in enumerate(self.dof_names):
            print(f"{i}: {name}")

        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2, 1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i,
                                                 self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0],
                                                                         feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device,
                                                     requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0],
                                                                                      self.actor_handles[0],
                                                                                      penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long,
                                                       device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0],
                                                                                        self.actor_handles[0],
                                                                                        termination_contact_names[i])


    def check_termination(self):
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # 先判断是否到达目标
        reached_target = self.ee_target_distance_norm.squeeze(-1) < 0.05
        # 计算与目标方向的夹角余弦（已是单位向量）
        # cosine_sim = torch.sum(self.ee_forward_vec * self.target_facing_vector, dim=1).clamp(-1.0, 1.0)
        # 判定角度对齐（例如余弦 > 0.996 对应夹角 < ~5°）
        # facing_aligned = cosine_sim > 0.9

        # === YAW 对齐判定 ===
        cosine_sim_xy = torch.nn.functional.cosine_similarity(
            self.ee_forward_xy, self.target_facing_vector_xy, dim=1
        ).clamp(-1, 1)
        facing_aligned = cosine_sim_xy > 0.9

        # # === ROLL 对齐判定 ===
        roll_error = torch.abs(torch.atan2(torch.sin(self.dof_pos[:, 6] - self.commands[:, 6]),
                                           torch.cos(self.dof_pos[:, 6] - self.commands[:, 6])))
        roll_thresh = 3.0 * np.pi / 180.0
        roll_aligned = roll_error < roll_thresh

        # 只有在已到达目标点后，才检查方向是否对齐
        facing_condition = reached_target & facing_aligned & roll_aligned

        # 记录完成标志（不 reset，只标记）
        self.success_reached |= facing_condition

        # 打印提示
        # if facing_condition.any():
        #     print("🎯 任务完成：到达目标并对准方向")
        #     print("cos(朝向∠目标):", cosine_sim[facing_condition].cpu().numpy())
        #     print("当前距离:", self.ee_target_distance_norm[facing_condition].squeeze(-1).cpu().numpy())
        # # 将其加入 reset buffer
        # self.reset_buf |= facing_condition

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
        # print("low_level_actions shape:", self.low_level_actions.shape)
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
        self.low_level_noise[38:50] = 0.  # actions
        self.low_level_noise[50:62] = noise_scales.fatigue * noise_level / 10

        # estimator
        self.low_level_estimator = torch.jit.load(self.cfg.low_level_policy.estimator_path).to(self.device)
        self.low_level_estimator.eval()

    def _get_noise_scale_vec(self, cfg):
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        # 62-62+8 last actions
        noise_vec[:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:21] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[21:33] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[33:38] = 0.  # commands
        noise_vec[38:50] = 0.  # actions
        noise_vec[50:62] = noise_scales.fatigue * noise_level / 10
        noise_vec[
        62 + 1:62 + 2] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos  # mouth joint * 1的last action和位置
        noise_vec[62 + 2:62 + 3] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel  # 1 joints vel
        noise_vec[65:71] = noise_scales.target_pos * noise_level  # 目标相对位置 (dx, dy，dz) 的位置3和距离3的噪声
        noise_vec[71:74] = noise_scales.target_vector * noise_level  # 目标相对位置 (dx, dy，dz) 的位置3和距离3的噪声

        return noise_vec

    def compute_target(self):

        # 计算目标点相对于机器人在世界坐标系下的偏移量：target_pos - robot_initial_pos
        dx = self.commands[:, 0] - self.base_pos[:, 0]
        dy = self.commands[:, 1] - self.base_pos[:, 1]
        dz = self.commands[:, 2] - self.base_pos[:, 2]

        # 拼接 dx, dy, dz 为向量（假设 shape 是 (N, )，和 self.base_quat 对齐）
        global_vec = torch.stack([dx, dy, dz], dim=-1)  # shape: (N, 3)

        # 转换到机器人坐标系下
        self.target_relative_pos = quat_rotate_inverse(self.base_quat, global_vec)

        self.target_distance_norm = torch.norm(self.target_relative_pos, dim=1)  # √(dx²+dy²+dz²)
        self.target_distance = torch.abs(self.target_relative_pos)  # (N, 3)

        self.target_dir = self.target_relative_pos / (self.target_distance_norm.unsqueeze(-1) + 1e-6)

        # ===== ✅ 2. 目标方向单位向量 → 转到机器人坐标系 =====
        # 世界坐标系下的方向向量（单位向量）
        direction_world = self.commands[:, 3:6]  # [num_envs, 3]

        # 转换为机器人坐标系下
        direction_local = quat_rotate_inverse(self.base_quat, direction_world)

        # 存储（你可以在 observation 中使用）
        self.target_facing_vector = direction_local  # [num_envs, 3]

        # ===== ⭐ 追加内容 A：提取水平向量（用于 yaw 对齐） =====
        # 水平方向（忽略 z 分量）
        direction_xy = torch.stack([direction_local[:, 0],direction_local[:, 1],torch.zeros_like(direction_local[:, 0])], dim=1)

        # 归一化（避免 NaN）
        norm_xy = torch.norm(direction_xy, dim=1, keepdim=True) + 1e-6
        self.target_facing_vector_xy = direction_xy / norm_xy  # [num_envs, 3]

        self.base_tar_distance = torch.norm(self.commands[:,:2] - self.base_pos[:,:2], dim=1 ).unsqueeze(-1)

        # print("base_pos (world):", self.base_pos[0].cpu().numpy())
        # print("target_pos (world):", self.commands[0, :3].cpu().numpy())
        #
        # print("target_relative_pos (base frame):", self.target_relative_pos[0].cpu().numpy())
        # print("target_distance_norm:", self.target_distance_norm[0].item())
        # print("target_dir (unit vector in base frame):", self.target_dir[0].cpu().numpy())
        #
        # print("target_facing_vector (in base frame):", self.target_facing_vector[0].cpu().numpy())
        # print("base_tar_distance (xy plane):", self.base_tar_distance[0].item())
        # print("-" * 60)

    def update_end_effector_state(self):
        """
        更新机械臂末端位姿与目标之间的相对信息（统一在 base 坐标系下）
        """

        # === 1. 获取机械臂末端位置（world frame）===
        self.ee_pos = self.rigid_body_states[:, self.hand_index, 0:3]  # EE 位置 (world)
        # print(self.ee_pos)
        # self.ee_orn = self.rigid_body_states[:, self.hand_index, 3:7]  # EE 四元数
        # self.ee_vel = self.rigid_body_states[:, self.hand_index, 7:]  # EE 线+角速度
        self.ee_quat = self.rigid_body_states[:, self.hand_index, 3:7]  # # 获取 EE 的四元数
        # self.ee_quat = self.rigid_body_states[:, self.mouth_joint_index, 3:7]  #  # 获取 EE 的四元数 (N, 4)

        roll, pitch, yaw = get_euler_xyz(self.ee_quat)
        self.ee_roll = roll

        # === 2. 转换到 base 坐标系 ===
        ee_vec_global = self.ee_pos - self.base_pos  # 世界坐标下，EE 相对 base 的向量
        self.ee_pos_local = quat_rotate_inverse(self.base_quat, ee_vec_global)  # base 坐标系下的 ee 位置

        # === 3. EE 到目标的向量（在 base 坐标系中）===
        self.ee_target_vec = self.target_relative_pos - self.ee_pos_local  # (N, 3)
        # self.ee_target_vec = self.ee_pos_local - self.target_relative_pos
        #
        self.ee_target_distance_norm = torch.norm(self.ee_target_vec, dim=1, keepdim=True)  # (N, 1)
        self.ee_target_distance = torch.abs(self.ee_target_vec)  # (N, 3)
        self.ee_target_dir = self.ee_target_vec / (self.ee_target_distance_norm + 1e-6)  # (N, 3)

        # === 4. 获取末端执行器的朝向===
        ee_forward_dir = torch.zeros((self.num_envs, 3), device=self.device)
        ee_forward_dir[:, 0] = 1.0  # mouth末端执行器的正向是x轴

        # 将 EE 的局部 x 轴转到 world frame
        ee_forward_world = quat_apply(self.ee_quat, ee_forward_dir)  # (N, 3)

        # 再从 world → base 坐标系
        self.ee_forward_vec = quat_rotate_inverse(self.base_quat, ee_forward_world)  # (N, 3)
        self.ee_forward_xy = torch.nn.functional.normalize(torch.stack([
            self.ee_forward_vec[:, 0],
            self.ee_forward_vec[:, 1],
            torch.zeros_like(self.ee_forward_vec[:, 0])
        ], dim=1), dim=1)

        # === 4.1 获取 EE 的局部 z 轴（roll 用）===
        ee_up_dir = torch.zeros((self.num_envs, 3), device=self.device)
        ee_up_dir[:, 2] = 1.0  # mouth 的局部 up = z 轴

        # 局部 z 轴 → 世界系
        ee_up_world = quat_apply(self.ee_quat, ee_up_dir)

        # 世界系 → base 坐标系
        self.ee_up_vec = quat_rotate_inverse(self.base_quat, ee_up_world)  # (N, 3)

        #
        # print(" base pos:", self.base_pos[0])
        # print(" base quat:", self.base_quat[0])
        # print(" ee_pos (world):", self.ee_pos[0]) #这里得到的一直是【0，0，0】
        # print(" ee_pos_local:", self.ee_pos_local[0])
        # print(" target_relative_pos:", self.target_relative_pos[0])
        # print(" ee_target_distance_norm:", self.ee_target_distance_norm[0].item())

        # print(" 末端朝向 ee_forward_vec[0]:", self.ee_forward_vec[0].cpu().numpy())
        # print(" 目标方向 target_facing_vector[0]:", self.target_facing_vector[0].cpu().numpy())
        # print(" dot product:", torch.sum(self.ee_forward_vec[0] * self.target_facing_vector[0]).item())

    def clipped_actions(self):
        """限制动作范围到低级控制器可接受的范围"""
        action_min = torch.tensor([0.0, -0.5, -1.0, -0.5, 0.1], device=self.device) # [0.0, -0.5, -1.0, -0.5, 0.1]
        action_max = torch.tensor([0.6, 0.5, 1.0, 0.5, 0.45], device=self.device) # [1.0, 0.5, 1.0, 0.5, 0.5]
        self.actions_out_of_limits = -(self.actions[:, :5] - action_min).clip(max=0.)
        self.actions_out_of_limits += (self.actions[:, :5] - action_max).clip(min=0.)
        self.clip_action = torch.clip(self.actions[:, :5], action_min, action_max)
        # print(self.clip_action)
        # ===============================
        # 🔴 vx, vy dead-zone（关键）
        dead_zone = 0.05

        vx = self.clip_action[:, 0]
        vy = self.clip_action[:, 1]

        vx[torch.abs(vx) < dead_zone] = 0.0
        vy[torch.abs(vy) < dead_zone] = 0.0

        self.clip_action[:, 0] = vx
        self.clip_action[:, 1] = vy
        # ===============================


    def compute_low_level_observations(self):
        base_lin_vel = self.base_lin_vel
        # TODO: try to limit your action[:, :6] within the range of your low level control accept
        # self.clip_action[:, 0] = 0.0  # vx
        # self.clip_action[:, 1] = 0.0  # vy
        command_pitch = self.clip_action[:, 3:4]
        height = self.clip_action[:, 4:5]
        leg_dofs = torch.tensor([0, 1, 2, 3, 4, 5,  7, 8, 9, 10, 11, 12], device=self.device) # 6是mouth_joint
        low_level_obs_buf = torch.cat((base_lin_vel * self.obs_scales.lin_vel,
                                       self.base_ang_vel * self.obs_scales.ang_vel,
                                       self.projected_gravity,
                                       # ((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos)[:, :12],
                                       ((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos)[:, leg_dofs],
                                       (self.dof_vel * self.obs_scales.dof_vel)[:, leg_dofs],
                                       self.clip_action[:, :3] * self.commands_scale[:3],
                                       command_pitch * self.commands_scale[4],
                                       height * self.commands_scale[5],
                                       self.torques[:, leg_dofs],
                                       self.motor_fatigue[:, leg_dofs],
                                       ), dim=-1)

        if self.low_level_add_noise:
            low_level_obs_buf += (2 * torch.rand_like(low_level_obs_buf) - 1) * self.low_level_noise

        self.low_level_obs_buf = torch.where(
            torch.rand(self.num_envs, device=self.device).unsqueeze(1) > self.cfg.domain_rand.loss_rate,
            low_level_obs_buf, self.low_level_obs_buf)

        # print("low_level_obs_buf shape:", self.low_level_obs_buf.shape)

    def compute_observations(self):
        roll_cmd = self.commands[:, 6:7]   # shape = (N, 1)
        self.privileged_obs_buf = torch.cat((
            self.estimated_velocity * self.obs_scales.lin_vel,  # 3 估线线度度
            self.low_level_obs_buf[:, 3:],   #self.low_level_obs_buf,  #62-3
            # self.actions[:, 5:],  # 6
            # ((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos)[:, 12:],  # 6
            # (self.dof_vel * self.obs_scales.dof_vel)[:, 12:],  # 6
            self.actions[:, 5:6],  # mouth 的 1维动作（保持 2D 维度）
            ((self.dof_pos - self.default_dof_pos) * self.obs_scales.mouth_pos)[:, 6:7],  # mouth pos
            (self.dof_vel)[:, 6:7],  # mouth vel
            self.target_dir,  # 3D 单位向量 (N, 3)
            # self.target_distance,  # scalar (N, 3)
            self.target_distance[:, 0:2] * self.obs_scales.dist_xy,  # (N, 2) dx,dy
            self.target_distance[:, 2:3] * self.obs_scales.dist_z,  # (N, 1) dz
            self.target_facing_vector,  # vector (N,3)
            # self.ee_target_distance, # scalar (N, 3)
            self.ee_target_distance[:, 0:2] * self.obs_scales.dist_xy,  # (N, 2) dx,dy
            self.ee_target_distance[:, 2:3] * self.obs_scales.dist_z,  # (N, 1) dz
            # self.ee_forward_vec, # (N, 3)
            self.ee_forward_vec[:, 0:1],
            self.ee_forward_vec[:, 1:2] * self.obs_scales.ee_forward_vec_y,
            self.ee_forward_vec[:, 2:3] * self.obs_scales.ee_forward_vec_z,
            self.ee_target_dir,  # 3D 单位向量 (N, 3)
            # self.base_tar_distance * self.obs_scales.base_tar_distance,  # (N, 1)
            roll_cmd * self.obs_scales.roll
        ), dim=-1)
        # print(self.dof_pos)

        obs_buf = torch.cat((
            self.estimated_velocity * self.obs_scales.lin_vel,  # 3 估线线度度
            self.low_level_obs_buf[:, 3:],   #self.low_level_obs_buf,  #62-3
            # self.actions[:, 5:],  # 6
            # ((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos)[:, 12:],  # 6
            # (self.dof_vel * self.obs_scales.dof_vel)[:, 12:],  # 6
            self.actions[:, 5:6],  # mouth 的 1维动作（保持 2D 维度）
            ((self.dof_pos - self.default_dof_pos) * self.obs_scales.mouth_pos)[:, 6:7],  # mouth pos
            (self.dof_vel )[:, 6:7],  # mouth vel
            self.target_dir,  # 3D 单位向量 (N, 3)
            # self.target_distance,  # scalar (N, 3)
            self.target_distance[:, 0:2] * self.obs_scales.dist_xy,  # (N, 2) dx,dy
            self.target_distance[:, 2:3] * self.obs_scales.dist_z,  # (N, 1) dz
            self.target_facing_vector, # vector (N,3)
            # self.ee_target_distance, # scalar (N, 3)
            # self.ee_target_distance[:, 0:2] * self.obs_scales.dist_xy,  # (N, 2) dx,dy
            # self.ee_target_distance[:, 2:3] * self.obs_scales.dist_z,  # (N, 1) dz
            # self.ee_forward_vec, # (N, 3)
            # self.ee_forward_vec[:, 0:1],
            # self.ee_forward_vec[:, 1:2] * self.obs_scales.ee_forward_vec_y,
            # self.ee_forward_vec[:, 2:3] * self.obs_scales.ee_forward_vec_z,
            # self.ee_target_dir,  # 3D 单位向量 (N, 3)
            # self.base_tar_distance * self.obs_scales.base_tar_distance,  # (N, 1)
            roll_cmd * self.obs_scales.roll
        ), dim=-1)

        # print("\n===== Isaac Gym 高层 obs 各部分值 =====")
        # print("estimated_velocity (scaled):",
        #     (self.estimated_velocity[0] * self.obs_scales.lin_vel).cpu().numpy())
        # print("low_level_obs_buf[:, 3:]:", self.low_level_obs_buf[0, 3:10].cpu().numpy(), "... 共",
        #       self.low_level_obs_buf.shape[1] - 3, "维")
        # print("actions[:, 5:]:", self.actions[0, 5:].cpu().numpy())
        # # 3. mouth action（和 obs[62] 一致）
        # print("actions[:, 5:]:", self.actions[0, 5:6].cpu().numpy())
        # #4. mouth pos / vel（⚠️ 注意：现在是 raw，没有 scale）
        # mouth_pos = ((self.dof_pos - self.default_dof_pos) * self.obs_scales.mouth_pos)[0, 6:7]
        # mouth_vel = self.dof_vel[0, 6:7]
        # print("arm_pos:", mouth_pos.cpu().numpy())
        # print("arm_vel:", mouth_vel.cpu().numpy())
        # # 5. target_dir（和 obs[65:68] 一致）
        # print("target_dir:", self.target_dir[0].cpu().numpy())
        # # 6. target_distance（⚠️ 现在 obs 里是拆分 + scale 的）
        # target_dist_print = torch.cat((
        #     self.target_distance[0, 0:2] * self.obs_scales.dist_xy,
        #     self.target_distance[0, 2:3] * self.obs_scales.dist_z
        # ), dim=0)
        # print("target_distance:", target_dist_print.cpu().numpy())
        # # 7. target_facing_vector（和 obs[71:74] 一致）
        # print("target_facing_vector:", self.target_facing_vector[0].cpu().numpy())
        # # 8. 以下三项现在【不在 obs 里】，但 print 逻辑保持
        # print("ee_target_distance:", self.ee_target_distance[0].cpu().numpy())
        # print("ee_forward_vec:",
        #     torch.cat((
        #         self.ee_forward_vec[0, 0:1],
        #         self.ee_forward_vec[0, 1:2] * self.obs_scales.ee_forward_vec_y,
        #         self.ee_forward_vec[0, 2:3] * self.obs_scales.ee_forward_vec_z,), dim=0).cpu().numpy())
        # print("ee_target_dir:", self.ee_target_dir[0].cpu().numpy())
        # # 9. base_tar_distance（如果你现在还在用）
        # print("base_tar_distance:",(self.base_tar_distance[0] * self.obs_scales.base_tar_distance).cpu().numpy())
        # # 10. roll_cmd（和 obs 最后一维一致，已 scale）
        # print("roll_cmd:", (roll_cmd * self.obs_scales.roll)[0].item())
        #
        # print("========================================")

        if self.add_noise:
            obs_buf += (2 * torch.rand_like(obs_buf) - 1) * self.noise_scale_vec

        self.obs_buf = torch.where(
            torch.rand(self.num_envs, device=self.device).unsqueeze(1) > self.cfg.domain_rand.loss_rate,
            obs_buf, self.obs_buf
        )

        # print("obs_buf.shape:", obs_buf.shape)

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        self.actions = actions.to(self.device)
        self.clipped_actions()  # 限制动作范围

        self.smoothed_command = 0.3 * self.smoothed_command + 0.7 * self.clip_action[:, :5]
        self.clip_action[:, :5] = self.smoothed_command

        self.compute_low_level_observations()

        # estimator
        self.low_level_obs_history = torch.roll(self.low_level_obs_history, shifts=-1, dims=1)
        self.low_level_obs_history[:, -1, :] = self.low_level_obs_buf
        # 构造 estimator_obs: 去掉前 3 维再 flatten
        estimator_obs = self.low_level_obs_history[:, :, 3:]
        estimator_obs = estimator_obs.reshape(self.num_envs, -1)

        # estimator 前向计算
        h = self.low_level_estimator(estimator_obs)
        passthrough = h[:, :3]
        mu = h[:, 3:3 + 16]
        estimator_output = torch.cat((passthrough.detach(), mu.detach()), dim=-1)  # [B, 19]
        # print("estimator_output shape:", estimator_output.shape)
        controller_input = torch.cat([self.low_level_obs_buf[:, 3:], estimator_output], dim=-1)
        # self.low_level_actions = self.low_level_controller(self.low_level_obs_buf.detach()).detach()
        self.low_level_actions = self.low_level_controller(controller_input.detach()).detach()
        self.estimated_velocity = estimator_output[:, :3]

        # self.activation_sign = torch.sign(self.low_level_actions)

        # near_target = (self.target_distance_norm.squeeze(-1) < 0.1)
        # if near_target.any():
        #     print("🛑 到点强制归零:", near_target.nonzero(as_tuple=False).squeeze(-1).cpu().numpy())
        #     # 把低层动作对应的环境强制清零
        #     self.low_level_actions[near_target] = 0.0
        #     # 同时把高层动作也归零（为了更保险）
        #     self.clip_action[near_target, :] = 0.0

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

        rigid_body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_tensor).view(self.num_envs, -1, 13)

        # print("robot asset file:", self.cfg.asset.file)
        # print("hand_index:", self.hand_index)
        # print("rigid_body_states.shape:", self.rigid_body_states.shape)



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

            # 起点：目标点位置（commands[:, 0:3]）
            target_pos = self.commands[i, 0:3].cpu().numpy()  # 包含 x, y, z
            robot_z = self.root_states[i, 2].cpu().item()  # 机器人 base 的 z 坐标

            # 打印信息
            # print(f"[Env {i}] 目标点 target_pos 的 z 坐标: {target_pos[2]:.4f}")
            # print(f"[Env {i}] 当前机器人 base 的 z 坐标: {robot_z:.4f}")
            # print(f"[Env {i}] 高度差（robot_z - target_z）: {robot_z - target_pos[2]:.4f}")


            # base 坐标系中的 ee_forward_vec → 转回 world 坐标系
            ee_forward_world_from_base = quat_apply(self.base_quat[i].unsqueeze(0),
                                                    self.ee_forward_vec[i].unsqueeze(0)).squeeze(0).cpu().numpy()
            start = self.ee_pos[i].cpu().numpy()
            end = start + ee_forward_world_from_base / (np.linalg.norm(ee_forward_world_from_base) + 1e-6) * 0.2

            gymutil.draw_line(
                gymapi.Vec3(*start),
                gymapi.Vec3(*end),
                gymapi.Vec3(0.0, 1.0, 0.0),  # 🟢 绿色线 → base 坐标系中的 ee_forward_vec 映射回 world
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

        # if self.common_step_counter % 100 == 0:  # 每 100 步打印一次，避免太多输出
        #     print("📍 base position:", self.base_pos[0].cpu().numpy())

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        # 更新目标点的相对位置
        self.compute_target()

        # 更新机械臂末端位姿与目标之间的相对信息
        self.update_end_effector_state()

        # self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()

        self.previous_target_distance = self.target_distance_norm.detach().clone()

        self.reset_idx(env_ids)
        self.compute_observations()

        self.last_last_actions[:] = self.last_actions[:]
        self.last_last_dof_pos[:] = self.last_dof_pos[:]
        self.last_dof_pos[:] = self.dof_pos[:]

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_base_lin_vel[:] = self.base_lin_vel[:]
        # ===== torque history update（放在 reward 和 obs 之后）=====
        self.last_last_torques[:] = self.last_torques[:]
        self.last_torques[:] = self.torques[:]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

        if self.common_step_counter % 100 == 0:  # 每 100 步打印一次，避免太多输出
            env_ids = torch.arange(self.num_envs, device=self.device)

        # if self.common_step_counter % 100 == 0:  # 每 100 步打印一次
        #     env_id = 0  # 打印第一个 env
        #     print(f"[Step {self.common_step_counter}] Arm joint action:",
        #             self.actions[env_id, 5:].detach().cpu().numpy())
        #     print(f"[Step {self.common_step_counter}] Arm joint velocity:",
        #             self.dof_vel[env_id, 12:].detach().cpu().numpy())

            # 对成功完成当前目标的 envs 更新目标点
            success_ids = self.success_reached.nonzero(as_tuple=False).squeeze(-1)
            if len(success_ids) > 0:
                print("🎯 成功到达目标，切换新目标点：", success_ids.cpu().numpy())

                # 1. 更新目标点
                self._resample_commands(success_ids)

                # 2. 重置 episode buffer（重新开始计算 reward）
                # self.episode_length_buf[success_ids] = 0
                self.success_reached[success_ids] = False  # 清除标志

        if self.common_step_counter % 100 == 0:  # 每 100 步打印一次
            env_id = 0  # 打印第一个 env
            vx_cmd, vy_cmd, yaw_cmd = self.clip_action[env_id, 0:3].cpu().numpy()
            vx_real, vy_real = self.base_lin_vel[env_id, :2].cpu().numpy()
            yaw_real = self.base_ang_vel[env_id, 2].cpu().item()

            # print(
            #     f"[Step {self.common_step_counter}] 🎮 高层速度指令 vx: {vx_cmd:.3f}, vy: {vy_cmd:.3f}, yaw_rate: {yaw_cmd:.3f}")
            # print(
            #     f"[Step {self.common_step_counter}] 📡 实际 base 速度 vx: {vx_real:.3f}, vy: {vy_real:.3f}, yaw_rate: {yaw_real:.3f}")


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
        leg_dofs = [0, 1, 2, 3, 4, 5,   7, 8, 9, 10, 11, 12]  # 12 条腿(6是mouth)
        actions_scaled = torch.zeros(self.num_envs, self.num_dofs, device=self.device)
        actions_scaled[:, leg_dofs] = actions[:, :12] * self.cfg.control.action_scale
        # actions_scaled = actions[:, :12] * self.cfg.control.action_scale
        self.torques_action = actions_scaled
        torques_limits = self.current_torque_limit_scale * self.torque_limits

        # muscle activation process
        if self.cfg.control.activation_process:
            # current_activation_sign = torch.tanh(self.torques_action / torques_limits[:12])
            # activation_sign = (current_activation_sign - self.activation_sign) * 0.4 + self.activation_sign
            current_activation_sign = torch.tanh(self.torques_action[:, leg_dofs] / torques_limits[leg_dofs])
            activation_sign = (current_activation_sign - self.activation_sign[:, leg_dofs]) * 0.4 + self.activation_sign[:, leg_dofs]
        else:
            # activation_sign = self.torques_action / torques_limits
            activation_sign = self.torques_action[:, leg_dofs] / torques_limits[leg_dofs]
        # self.activation_sign = torch.where(
        #     torch.rand(self.num_envs, device=self.device).unsqueeze(1) > self.cfg.domain_rand.loss_rate,
        #     activation_sign, self.activation_sign)
        self.activation_sign[:, leg_dofs] = torch.where(
            torch.rand(self.num_envs, device=self.device).unsqueeze(1) > self.cfg.domain_rand.loss_rate,
            activation_sign, self.activation_sign[:, leg_dofs])

        # hill model
        if self.cfg.control.hill_model:
            # torques = self.activation_sign * torques_limits[:12] * (
            #         1 - torch.sign(self.activation_sign) * self.dof_vel[:, :12] / self.dof_vel_limits[:12])
            # torques_for_arm = torch.zeros(self.num_envs, 1, device=self.device)
            # self.torques = torch.cat((torques, torques_for_arm), dim=1)
            torques_leg = self.activation_sign[:, leg_dofs] * torques_limits[leg_dofs] * (
                    1 - torch.sign(self.activation_sign[:, leg_dofs]) * self.dof_vel[:, leg_dofs] / self.dof_vel_limits[
                leg_dofs])
            self.torques = torch.zeros(self.num_envs, self.num_dofs, device=self.device)
            self.torques[:, leg_dofs] = torques_leg
            self.torques[:, 6] = self.actions[:, 5] * self.cfg.control.arm_action_scale

        else:
            # torques = self.activation_sign * torques_limits[:12]
            # torques_for_arm = torch.zeros(self.num_envs, 1, device=self.device)
            # self.torques = torch.cat((torques, torques_for_arm), dim=1)
            torques_leg = self.activation_sign[:, leg_dofs] * torques_limits[leg_dofs]
            self.torques = torch.zeros(self.num_envs, self.num_dofs, device=self.device)
            self.torques[:, leg_dofs] = torques_leg
            self.torques[:, 6] = self.actions[:, 5] * self.cfg.control.arm_action_scale

        # fatigue
        if self.cfg.control.motor_fatigue:
            self.motor_fatigue += torch.abs(self.torques) * self.dt
            self.motor_fatigue *= 0.9
        else:
            self.motor_fatigue = torch.zeros_like(self.motor_fatigue)

        # self.torques[:, 12:] = self.actions[:, 5:] * self.cfg.control.arm_action_scale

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

        self.commands[env_ids, 2] = (torch_rand_float(self.command_ranges["target_z"][0],
                                                      self.command_ranges["target_z"][1],
                                                      (len(env_ids), 1), device=self.device).squeeze(1))


        # print(f"target_pos: {self.commands[env_ids, 0],self.commands[env_ids, 1],self.commands[env_ids, 2]}")


         #torch.full((len(env_ids),), 0, device=self.device)
        yaw  = torch_rand_float(
            self.command_ranges["yaw"][0], self.command_ranges["yaw"][1],
            (len(env_ids), 1), device=self.device).squeeze(1)

        # torch.full((len(env_ids),), 0.2, device=self.device)
        # elevation = torch_rand_float(
        #     self.command_ranges["elevation"][0], self.command_ranges["elevation"][1],
        #     (len(env_ids), 1), device=self.device).squeeze(1)

        target_z = self.commands[env_ids, 2]
        mask_down = (self.commands[env_ids, 2] < 0.25)
        mask_up = ~mask_down
        elevation = torch.zeros(len(env_ids), device=self.device)
        elevation[mask_down] = torch_rand_float(
            self.command_ranges["elevation_down"][0],self.command_ranges["elevation_down"][1],
            (mask_down.sum(), 1), device=self.device).squeeze(1)

        elevation[mask_up] = torch_rand_float(
            self.command_ranges["elevation_up"][0],self.command_ranges["elevation_up"][1],
            (mask_up.sum(), 1), device=self.device).squeeze(1)

        self.commands[env_ids, 3] = torch.cos(elevation) * torch.cos(yaw)
        self.commands[env_ids, 4] = torch.cos(elevation) * torch.sin(yaw)
        self.commands[env_ids, 5] = torch.sin(elevation)

        self.commands[env_ids, 6] = torch_rand_float(
            self.command_ranges["roll"][0], self.command_ranges["roll"][1],
            (len(env_ids), 1), device=self.device
        ).squeeze(1)

        # # === 固定目标点（世界坐标） ===
        # self.commands[env_ids, 0] = 1.0  # x
        # self.commands[env_ids, 1] = 1.0  # y
        # self.commands[env_ids, 2] = 0.3  # z
        #
        # # === 固定方向：yaw=30°（水平转角），elevation=30°（仰角） ===
        # yaw = torch.full((len(env_ids),), torch.deg2rad(torch.tensor(0.0, device=self.device)), device=self.device)
        # elevation = torch.full((len(env_ids),), torch.deg2rad(torch.tensor(0.0, device=self.device)),
        #                        device=self.device)
        #
        # # 单位方向向量 (x, y, z)
        # self.commands[env_ids, 3] = torch.cos(elevation) * torch.cos(yaw)  # dx
        # self.commands[env_ids, 4] = torch.cos(elevation) * torch.sin(yaw)  # dy
        # self.commands[env_ids, 5] = torch.sin(elevation)  # dz
        #
        # # === base 与 target 的参考距离（如果需要） ===
        # self.commands[env_ids, 6] = 0.3

    ##############################################################################################################

    def _reward_facing_target(self):
        # make it to a unit tensor
        # print(" Current base distance: ", self.target_distance_norm.squeeze(-1).cpu().numpy())
        return torch.exp(self.target_dir[:, 0])


    def _reward_action_out_of_limits(self):
        return torch.sum(self.actions_out_of_limits, dim=1)

    # def _reward_smooth(self):
    #     # 惩罚动作的绝对值，或者速度差分
    #     return torch.mean(torch.abs(self.actions), dim=1)
    #
    # def _reward_smoothness(self):
    #     diff = self.actions - 2 * self.last_actions + self.last_last_actions
    #     return torch.sum(torch.square(diff), dim=1)
    #
    # def _reward_action_rate(self):
    #     # Penalize changes in actions
    #     return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_distance(self):
        """鼓励末端接近目标"""
        # 使用 1 / (1 + d) 替代 exp(-d)，避免梯度消失
        # print(" ee distance: ", self.ee_target_distance_norm.squeeze(-1).cpu().numpy())

        # reward = 1.0 / (1.0 + self.ee_target_distance_norm.squeeze(-1))

        # reward = torch.exp(-self.ee_target_distance_norm.squeeze(-1) / 0.5)
        reward = 1.0 - torch.tanh(self.ee_target_distance_norm.squeeze(-1) / 1)

        # bonus = torch.where(self.ee_target_distance_norm.squeeze(-1) < 0.05,
        #                     torch.ones_like(self.ee_target_distance_norm.squeeze(-1)) * 1.0,
        #                     torch.zeros_like(self.ee_target_distance_norm.squeeze(-1)))
        return  reward # shape (N,)

    def _reward_distance_precise(self):
        return 1.0 - torch.tanh(self.ee_target_distance_norm.squeeze(-1) / 0.2)

    # def _reward_orientation(self):
    #     target_horizontal = torch.nn.functional.normalize(torch.stack(
    #         (torch.cos(self.commands[:, 3]), torch.zeros_like(self.commands[:, 3]), torch.sin(self.commands[:, 3])),
    #         dim=1), dim=1)
    #     cosine_sim = torch.nn.functional.cosine_similarity(
    #         torch.nn.functional.normalize(self.ee_forward_vec * torch.tensor([1., 0., 1.], device=self.device),dim=1),
    #         target_horizontal,dim=1)
    #     reward = (cosine_sim + 1.0) / 2.0
    #     print("cosine_sim 前5个:", cosine_sim[:5].detach().cpu().numpy())
    #     return reward

    # def _reward_align_vector(self):
    #     cosine_sim = torch.nn.functional.cosine_similarity(self.ee_forward_vec, self.target_facing_vector, dim=1)
    #     reward_align = (cosine_sim + 1.0) / 2.0  # 映射到 [0,1]
    #     # 仅在 base_tar_distance < 0.5m 时启用 reward
    #     near_mask = (self.base_tar_distance.squeeze(-1) < 0.5)
    #     reward = torch.where(near_mask, reward_align, torch.zeros_like(reward_align))
    #     # # 打印夹角（单位：弧度）
    #     # print("夹角（弧度）:", torch.acos(cosine_sim)[:5].cpu().numpy())  # 可选：只打印前5个
    #     print("cosine_sim 前5个:", cosine_sim[:5].cpu().numpy())
    #     return reward
    #
    # def _reward_ee_align_vec_precise(self):
    #     cos_theta = torch.sum(self.ee_forward_vec * self.target_facing_vector, dim=1).clamp(-1.0, 1.0)
    #     reward_align = torch.exp((cos_theta - 1.0) / 0.07)  # 越接近1，reward越大
    #     # 仅在 base_tar_distance < 0.5m 时启用 reward
    #     near_mask = (self.base_tar_distance.squeeze(-1) < 0.3)
    #     reward = torch.where(near_mask, reward_align, torch.zeros_like(reward_align))
    #     return reward

    def _reward_orientation(self):
        # 与目标水平朝向向量的 cosine similarity
        cosine_sim = torch.nn.functional.cosine_similarity(
            self.ee_forward_xy, self.target_facing_vector_xy, dim=1)
        reward_align = (cosine_sim + 1.0) / 2.0  # 映射到 [0,1]
        # 仅在 base_tar_distance < 0.5 m 时启用
        near_mask = (self.base_tar_distance.squeeze(-1) < 0.5)
        reward = torch.where(near_mask, reward_align, torch.zeros_like(reward_align))
        # 调试打印
        # print("orientation cosine_sim 前5个:", cosine_sim[:5].cpu().numpy())
        return reward

    # def _reward_ee_roll(self):
    #     # 角度差
    #     angle_diff = self.ee_roll - self.commands[:, 6]
    #     # angle_diff = self.dof_pos[:, 6] - self.commands[:, 6]
    #     # print("roll_diff 前5个:", angle_diff[:5].detach().cpu().numpy())
    #     print("ee_roll deg:", (self.ee_roll[:5] * 180 / np.pi).cpu().numpy())
    #     print("cmd_roll deg:", (self.commands[:5, 6] * 180 / np.pi).cpu().numpy())
    #     return (torch.cos(angle_diff) + 1.0) / 2.0

    def _reward_mouth_roll(self):
        """
        Reward mouth joint roll alignment (joint-level, robust).
        """
        # 高斯型 reward（5° 容忍区）
        sigma = 5.0 * np.pi / 180.0
        reward = torch.exp(- (wrap_to_pi(self.dof_pos[:, 6] - self.commands[:, 6]) ** 2) / (2 * sigma ** 2))
        print("mouth_roll (deg):", self.dof_pos[0, 6].item() * 180 / np.pi)
        print("cmd_roll   (deg):", self.commands[0, 6].item() * 180 / np.pi)
        return reward

    def _reward_mouth_overshoot(self):
        roll_err = wrap_to_pi(self.dof_pos[:, 6] - self.commands[:, 6])
        roll_vel = self.dof_vel[:, 6]

        # 近区门限：只在接近目标时管“别冲过头”
        near = (torch.abs(roll_err) < (10.0 * np.pi / 180.0)).float()

        # 如果 err 和 vel 同号，意味着正在把 |err| 推大（朝错误方向走）
        wrong_dir = (roll_err * roll_vel) > 0.0

        # 惩罚强度随速度增大而增大
        penalty = near * wrong_dir.float() * (roll_vel ** 2)
        return penalty

    def _reward_base_z_vel_penalty(self):
        """
        惩罚 base 在 z 轴方向上的线速度过快。
        通常用于鼓励稳定、不跳跃的 locomotion。
        """
        # print("base z vel:", self.base_lin_vel[:, 2].cpu().numpy())
        return torch.square(self.base_lin_vel[:, 2]) * self.cfg.rewards.base_z_vel_penalty_scale


    def _reward_dof_acc(self):
        # Penalize dof accelerations
        leg_dofs = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]  # 12 条腿
        return torch.sum(torch.square((self.last_dof_vel[:, leg_dofs] - self.dof_vel[:, leg_dofs]) / self.dt), dim=1)

    def _reward_torque_rate(self):
        leg_dofs = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]  # 12 条腿
        # print(self.torques[:, leg_dofs])
        return torch.sum(torch.square(
                (self.torques[:, leg_dofs] - self.last_torques[:, leg_dofs]) / self.dt),dim=1)

    def _reward_torque_jerk(self):
        """
        Penalize torque jerk (second-order difference).
        """
        leg_dofs = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]  # 12 条腿
        diff = self.torques[:, leg_dofs] - 2 * self.last_torques[:, leg_dofs] + self.last_last_torques[:, leg_dofs]
        return torch.sum(torch.square(diff), dim=1)

    # def _reward_align_vector(self):
    #     cosine_sim = torch.sum(self.forward_vec * self.target_facing_vector, dim=1).clamp(-1.0, 1.0)
    #     reward = 1.0 - torch.tanh((1.0 - cosine_sim) / 0.5 ) # * distance_weight # 越靠近对齐越接近 1
    #     return reward




    # def _reward_align_vector(self):
    #     reward = torch.sum(self.target_facing_vector * self.forward_vec, dim=1).clamp(min=0.0, max=1.0)
    #     return reward

    # def _reward_facing_direction(self):
    #     reward_pos = torch.exp(self.target_dir[:, 0])  # 面向目标位置
    #     cosine_sim = torch.sum(self.forward_vec * self.target_facing_vector, dim=1).clamp(-1.0, 1.0)
    #     reward_vec = 1.0 - torch.tanh((1.0 - cosine_sim) / 0.5)  # 面向目标方向向量
    #
    #     distance = self.target_distance_norm.squeeze(-1)  # 真实距离
    #     alpha = torch.sigmoid((distance - 0.2) * 10.0)     # 中心为 0.2 米，10 控制过渡斜率
    #
    #     reward = alpha * reward_pos + (1 - alpha) * reward_vec
    #     return reward

    # def _reward_pitch_align(self):
    #     """鼓励机器人 pitch 与目标方向中的 elevation 对齐"""
    #     pitch = -self.projected_gravity[:, 0]  # 当前 pitch proxy
    #     elevation = self.commands[:, 5]  # 目标方向向量的 z 分量（sin(elev)）
    #
    #     reward = torch.exp(-torch.abs(pitch - elevation) / 0.2)
    #     return reward
    #
    # def _reward_yaw_align(self):
    #     """鼓励机器人 yaw 与目标方向中的 yaw 对齐"""
    #     facing = quat_apply(self.base_quat, self.forward_vec)
    #     actual_yaw = torch.atan2(facing[:, 1], facing[:, 0])  # [-π, π]
    #
    #     # 目标 azimuth（从 commands 中计算反正切）
    #     target_yaw = torch.atan2(self.commands[:, 4], self.commands[:, 3])  # [-π, π]
    #
    #     # wrap 到 [-π, π] 区间
    #     yaw_diff = wrap_to_pi(actual_yaw - target_yaw)
    #
    #     reward = torch.exp(-torch.abs(yaw_diff) / 0.2)
    #     return reward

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