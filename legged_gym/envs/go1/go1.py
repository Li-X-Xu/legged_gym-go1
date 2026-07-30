from time import time
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import nn
# from torch.tensor import Tensor
from typing import Tuple, Dict

#from legged_gym.envs import LeggedRobot
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym import LEGGED_GYM_ROOT_DIR
from .go1_config import Go1RoughCfg

LEG_NUM = 4
LEG_DOF = 3
LEN_HIST = 5
MODEL_IN_SIZE = 2 * LEG_DOF * LEN_HIST

class UniNet(nn.Module):
    def __init__(self, model):
        super(UniNet, self).__init__()
        self.core_model = model

    def forward(self, x): # x: 4 * MODEL_IN_SIZE;
        # x: q_err_hip_1, dq_hip_1, q_err_thigh_1, dq_thigh_1, q_err_calf_1, dq_calf_1 (30)
        #    q_err_hip_2, dq_hip_2, q_err_thigh_2, dq_thigh_2, q_err_calf_2, dq_calf_2 (30)
        out = torch.tensor(()).to(x.device)
        for i in range(LEG_NUM):
            sub_in = x[:, MODEL_IN_SIZE*i:MODEL_IN_SIZE*(i+1)]
            sub_out = self.core_model(sub_in)
            out = torch.cat((out, sub_out), 1)
        return out

class Go1(LeggedRobot):
    cfg: Go1RoughCfg

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

        # load actuator network
        if self.cfg.control.use_actuator_network:
            actuator_network_path = self.cfg.control.actuator_net_file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
            sub_model = torch.jit.load(actuator_network_path).to(self.device)
            self.actuator_network = UniNet(sub_model)

        # get mean and std of input and output from data
        self.pos_err_mean = torch.tile(torch.tensor([0.00036437, 0.01540757, -0.00972657]), (LEG_NUM, )).to(self.device)
        self.pos_err_std = torch.tile(torch.tensor([0.11722939, 0.19275887, 0.28700321]), (LEG_NUM, )).to(self.device)
        self.vel_mean = torch.tile(torch.tensor([-0.00017714, -0.00024455,  0.0005956 ]), (LEG_NUM, )).to(self.device)
        self.vel_std = torch.tile(torch.tensor([2.31517027, 3.84613839, 5.52599008]), (LEG_NUM, )).to(self.device)


    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        # 重置 gait clock
        self.gait_indices[env_ids] = 0.0

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        # 更新步态时钟信号（在 compute_observations 之前）
        self._step_contact_targets()

    def _get_noise_scale_vec(self, cfg):
        """ 重写噪声向量，适配 52 维观察（48 + 4 clock_inputs）"""
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.  # commands
        noise_vec[12:24] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[24:36] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[36:48] = 0.  # previous actions
        noise_vec[48:52] = 0.  # clock_inputs (不添加噪声，时钟信号是精确的)
        if self.cfg.terrain.measure_heights:
            noise_vec[52:239] = noise_scales.height_measurements * noise_level * self.obs_scales.height_measurements
        return noise_vec

    def _init_buffers(self):
        super()._init_buffers()
        # Additionally initialize actuator network hidden state tensors
        self.model_ins = torch.zeros(self.num_envs, MODEL_IN_SIZE * LEG_NUM, device=self.device, requires_grad=False) # [all envs * all legs, model-in-DOF]

        # init pos err and vel buffer(12 DOF)
        self.pos_err_buffs = np.zeros((self.num_envs, self.num_actions, LEN_HIST))
        self.vel_buffs = np.zeros((self.num_envs, self.num_actions, LEN_HIST))

        # Gait clock 初始化
        self.gait_indices = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.clock_inputs = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.doubletime_clock_inputs = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.halftime_clock_inputs = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)



    def _compute_poses(self, actions):
        # hip_scale_reduction: 减小 hip 关节的 action_scale，防止腿过度外撇/内收
        if hasattr(self.cfg.control, 'hip_scale_reduction') and self.cfg.control.hip_scale_reduction != 1.0:
            actions = actions.clone()
            hip_indices = [0, 3, 6, 9]  # FL_hip, FR_hip, RL_hip, RR_hip
            for i in hip_indices:
                actions[:, i] *= self.cfg.control.hip_scale_reduction

        # Choose between pd controller and actuator network
        if self.cfg.control.use_actuator_network:
            dVel = self.actuator_advance(actions)

            return super()._compute_poses(actions)
        else:
            # pd controller
            return super()._compute_poses(actions)

    def _step_contact_targets(self):
        """ 更新 gait clock 信号（阶段1：固定 trot 步态参数）
        生成 4 个 clock sin 信号作为观察输入，policy 自由选择是否利用。
        不改变奖励函数，不强制步态。
        """
        # 从配置读取步态参数，默认为标准 trot
        gait_freq = getattr(self.cfg.env, 'gait_frequency', 3.0)   # Hz
        gait_phase = getattr(self.cfg.env, 'gait_phase', 0.5)      # 对角相位偏移
        gait_offset = getattr(self.cfg.env, 'gait_offset', 0.0)    # 前后偏移
        gait_bounds = getattr(self.cfg.env, 'gait_bounds', 0.0)    # 边界
        gait_duration = getattr(self.cfg.env, 'gait_duration', 0.5) # stance 占比

        # 递增 gait_indices
        self.gait_indices = torch.remainder(
            self.gait_indices + self.dt * gait_freq, 1.0
        )

        # 四脚相位：trot 模式 FL+RR 同步, FR+RL 同步
        # FL: phase + offset + bounds
        # FR: offset
        # RL: bounds
        # RR: phase
        foot_indices = [
            self.gait_indices + gait_phase + gait_offset + gait_bounds,  # FL
            self.gait_indices + gait_offset,                               # FR
            self.gait_indices + gait_bounds,                                # RL
            self.gait_indices + gait_phase,                                 # RR
        ]

        # 时钟信号：sin(2π * phase)
        for i in range(4):
            self.clock_inputs[:, i] = torch.sin(2 * np.pi * foot_indices[i])
            self.doubletime_clock_inputs[:, i] = torch.sin(4 * np.pi * foot_indices[i])
            self.halftime_clock_inputs[:, i] = torch.sin(np.pi * foot_indices[i])

    def compute_observations(self):
        """ 重写观察，加入 clock_inputs（4维）"""
        self.obs_buf = torch.cat((
            self.base_lin_vel * self.obs_scales.lin_vel,
            self.base_ang_vel * self.obs_scales.ang_vel,
            self.projected_gravity,
            self.commands[:, :3] * self.commands_scale,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
            self.actions,
            self.clock_inputs,  # 新增：4维步态时钟信号
        ), dim=-1)
        # add perceptive inputs if not blind
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements
            self.obs_buf = torch.cat((self.obs_buf, heights), dim=-1)
        # add noise if needed
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

    # TODO: actuator model buffer and forward
    def actuator_advance(self, actions):
        # scale pos_err and vel TODO: clip
        pos_err = actions - self.dof_pos
        pos_err_s = (pos_err - self.pos_err_mean) / self.pos_err_std
        vel_s = (self.dof_vel - self.vel_mean) / self.vel_std

        # TODO: note that the pos_err is of 12-dim, but real model_in is od=f 3-dim
        model_in = np.array([])
        for i in range(self.num_actions):
            # fill buffers with scaled data [t-h, ... , t-0]
            # hist can be different for each joint
            pos_err_temp = np.delete(self.pos_err_buffs[:, i, :], 0, axis=1)  # need to be numpy,
            self.pos_err_buffs[:, i, :] = np.append(pos_err_temp, pos_err_s[:, i].unsqueeze(-1).cpu().numpy(), axis=1)

            vel_temp = np.delete(self.vel_buffs[:, i, :], 0, axis=1)
            self.vel_buffs[:, i, :] = np.append(vel_temp, vel_s[:, i].unsqueeze(-1).cpu().numpy(), axis=1)

            # fill actuator model input vector
            self.model_ins[:, 2 * i * LEN_HIST:(2 * i + 1) * LEN_HIST] = torch.from_numpy(self.pos_err_buffs[:, i, :])
            self.model_ins[:, (2 * i + 1) * LEN_HIST:(2 * i + 2) * LEN_HIST] = torch.from_numpy(self.vel_buffs[:, i, :])

        with torch.inference_mode():
            # advance actuator mlp
            dVel = self.actuator_network(self.model_ins)

            # upscale mlp output(the dVel mean is counteracted)
            dVel *= self.vel_std

        return dVel
        
    def _reward_no_sideways(self):
        no_lat_cmd = torch.abs(self.commands[:, 1]) < 0.1
        return torch.abs(self.base_lin_vel[:, 1]) * 0.5 * no_lat_cmd.float()

    def _reward_no_turn(self):
        no_yaw_cmd = torch.abs(self.commands[:, 2]) < 0.1
        base_penalty = torch.abs(self.base_ang_vel[:, 2]) * 0.5 * no_yaw_cmd.float()
        stair_mask = (self.terrain_levels > 3).float()
        return base_penalty * (1.0 + stair_mask)

    def _reward_roll(self):
        # 专门惩罚左右倾斜（roll），不影响前后倾斜（pitch，楼梯需要）
        # projected_gravity[:, 1] 是 roll 方向分量
        return torch.square(self.projected_gravity[:, 1])
        
    def _reward_stand_still(self):
    # 当指令速度很小时，惩罚任何身体运动
        cmd_norm = torch.norm(self.commands[:, :3], dim=1)
        motion_penalty = torch.norm(self.base_lin_vel, dim=1) + torch.norm(self.base_ang_vel, dim=1)
        return torch.where(cmd_norm < 0.1, -motion_penalty * 0.1, torch.zeros_like(cmd_norm))

    def _reward_feet_distance(self):
        # 甜区惩罚：腿间距过窄（往里收）或过宽（外八）都惩罚
        # hip yaw dof 顺序: FL=0, FR=3, RL=6, RR=9
        # FL/RL 正值=外撇, FR/RR 负值=外撇, 故差值为正表示外撇量
        front_dist = self.dof_pos[:, 0] - self.dof_pos[:, 3]   # FL - FR
        rear_dist = self.dof_pos[:, 6] - self.dof_pos[:, 9]    # RL - RR
        # 甜区 0.12 ~ 0.22 rad（对应单侧外撇 0.06 ~ 0.11）
        target_min = 0.12
        target_max = 0.20
        front_penalty = (target_min - front_dist).clip(min=0.) + (front_dist - target_max).clip(min=0.)
        rear_penalty = (target_min - rear_dist).clip(min=0.) + (rear_dist - target_max).clip(min=0.)
        return front_penalty + rear_penalty

    def _reward_hip_symmetry(self):
        # 惩罚 FL+RR vs FR+RL 的 hip yaw 不对称
        # 正常情况：FL外撇(正值), FR内收(负值), RL外撇(正值), RR内收(负值)
        # FL+RR ≈ FR+RL（绝对值相等，符号相反）
        # 不对称 = |FL| + |RR| - |FR| - |RL|，应该接近 0
        fl = self.dof_pos[:, 0]
        fr = self.dof_pos[:, 3]
        rl = self.dof_pos[:, 6]
        rr = self.dof_pos[:, 9]
        symmetry_error = torch.abs(fl + rr) - torch.abs(fr + rl)
        return torch.abs(symmetry_error)

    def _reward_trot(self):
        # 鼓励对角步态（trot），抑制顺拐（pace）和跳跃（bounding）
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        fl, fr, rl, rr = contact[:, 0], contact[:, 1], contact[:, 2], contact[:, 3]

        # 检测四脚同时触地（bounding）—— 必须惩罚，否则 diag_pair 会给 +2
        all_contact = (fl & fr & rl & rr).float()

        # 奖励对角对同时触地（trot）
        diag_pair = (fl & rr).float() + (fr & rl).float()

        # 惩罚同侧对同时触地（顺拐）
        same_pair = (fl & rl).float() + (fr & rr).float()

        # bounding 时 diag_pair=2，但我们想要惩罚，所以减去 all_contact×2
        reward = diag_pair - same_pair - 2.0 * all_contact

        # 仅在移动时激活
        moving = (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()
        return reward * moving

    def _reward_foot_slip(self):
        # 惩罚触地脚的水平力过大（打滑时水平力远大于垂直力）
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0  # 脚是否着地
        horizontal_force = torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2)  # 水平力
        vertical_force = torch.abs(self.contact_forces[:, self.feet_indices, 2])  # 垂直力
        # 水平力/垂直力 比值 > 0.3 时视为打滑
        slip_ratio = horizontal_force / (vertical_force + 0.01)  # 加0.01防止除零
        slip_penalty = torch.clamp(slip_ratio - 0.3, min=0.0)  # 只惩罚比值 > 0.3 的
        return torch.sum(contact.float() * slip_penalty, dim=1)

    def _reward_base_height(self):
        # 重写基类版本：不依赖 measured_heights（measure_heights=False 时为0）
        # 直接用 root_z 与目标高度比较
        base_height = self.root_states[:, 2] - self.env_origins[:, 2]  # 减去地形原点高度
        # 高速时略微降低目标高度，提高稳定性
        target_height = self.cfg.rewards.base_height_target - 0.01 * self.commands[:, 0]
        return torch.square(base_height - target_height)

    def _reward_foot_stance_width(self):
        """基于 hip 关节角度的站姿宽度约束（防止外八）

        Go1 hip yaw 关节：
        - FL_hip (idx 0): 正角度→腿向外（左），默认 0.1
        - FR_hip (idx 3): 负角度→腿向外（右），默认 -0.1
        - RL_hip (idx 6): 正角度→腿向外（左），默认 0.1
        - RR_hip (idx 9): 负角度→腿向外（右），默认 -0.1

        外八 = hip 角度比默认值更向外侧偏移
        只惩罚向外过度偏移（外八），不惩罚向内收（内八由其他奖励处理）
        """
        hip_indices = [0, 3, 6, 9]
        # 默认 hip 角度
        default_hip = torch.tensor([0.1, -0.1, 0.1, -0.1], device=self.device)
        # 外侧方向：FL/RL 正方向为外，FR/RR 负方向为外
        outward_sign = torch.tensor([1.0, -1.0, 1.0, -1.0], device=self.device)

        hip_pos = self.dof_pos[:, hip_indices]
        # 向外偏移量：正值表示比默认更向外
        outward_dev = outward_sign * (hip_pos - default_hip)
        # 只惩罚过度外展（外八），允许适度内收
        penalty = torch.clamp(outward_dev, min=0.0) ** 2
        return torch.sum(penalty, dim=1)
