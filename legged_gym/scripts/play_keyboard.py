from legged_gym import LEGGED_GYM_ROOT_DIR
import os
import threading

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, export_policy_as_jit, task_registry, Logger

import numpy as np
import torch

try:
    from pynput import keyboard
except ImportError:
    print("请先安装 pynput: pip install pynput")
    exit(1)

try:
    import tkinter as tk
except ImportError:
    try:
        import Tkinter as tk
    except ImportError:
        print("tkinter 不可用，将使用终端输出")
        tk = None


class SpeedWindow:
    """独立线程运行的 tkinter 速度显示窗口"""

    def __init__(self, data):
        self.data = data
        self.root = None

    def run(self):
        if tk is None:
            return
        self.root = tk.Tk()
        self.root.title("速度监控")
        self.root.geometry("400x310+50+50")
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#1e1e1e")

        font_title = ("Consolas", 11, "bold")
        font_val = ("Consolas", 14, "bold")
        font_bar = ("Consolas", 10)
        font_sm = ("Consolas", 9)

        self.lbl_mode = tk.Label(self.root, text="", font=font_title, fg="#4ec9b0", bg="#1e1e1e")
        self.lbl_mode.pack(pady=2)

        frame_x = tk.Frame(self.root, bg="#1e1e1e")
        frame_x.pack(fill="x", padx=12)
        tk.Label(frame_x, text="X", font=font_title, fg="#569cd6", bg="#1e1e1e", width=3).pack(side="left")
        self.lbl_x_val = tk.Label(frame_x, text=" 0.00 (cmd  0.00)", font=font_val, fg="#dcdcdc", bg="#1e1e1e")
        self.lbl_x_val.pack(side="left")
        self.lbl_x_bar = tk.Label(frame_x, text="─" * 22, font=font_bar, fg="#569cd6", bg="#1e1e1e")
        self.lbl_x_bar.pack(side="right")

        frame_y = tk.Frame(self.root, bg="#1e1e1e")
        frame_y.pack(fill="x", padx=12)
        tk.Label(frame_y, text="Y", font=font_title, fg="#ce9178", bg="#1e1e1e", width=3).pack(side="left")
        self.lbl_y_val = tk.Label(frame_y, text=" 0.00 (cmd  0.00)", font=font_val, fg="#dcdcdc", bg="#1e1e1e")
        self.lbl_y_val.pack(side="left")
        self.lbl_y_bar = tk.Label(frame_y, text="─" * 22, font=font_bar, fg="#ce9178", bg="#1e1e1e")
        self.lbl_y_bar.pack(side="right")

        frame_z = tk.Frame(self.root, bg="#1e1e1e")
        frame_z.pack(fill="x", padx=12)
        tk.Label(frame_z, text="Yaw", font=font_title, fg="#dcdcaa", bg="#1e1e1e", width=3).pack(side="left")
        self.lbl_z_val = tk.Label(frame_z, text=" 0.00 (cmd  0.00)", font=font_val, fg="#dcdcdc", bg="#1e1e1e")
        self.lbl_z_val.pack(side="left")
        self.lbl_z_bar = tk.Label(frame_z, text="─" * 22, font=font_bar, fg="#dcdcaa", bg="#1e1e1e")
        self.lbl_z_bar.pack(side="right")

        # 关节扭矩区域
        sep = tk.Frame(self.root, bg="#444444", height=1)
        sep.pack(fill="x", padx=12, pady=4)
        self.lbl_torque_title = tk.Label(self.root, text="关节扭矩 (Nm)", font=("Consolas", 10, "bold"), fg="#c586c0", bg="#1e1e1e")
        self.lbl_torque_title.pack()

        frame_tq = tk.Frame(self.root, bg="#1e1e1e")
        frame_tq.pack(fill="x", padx=12)
        self.lbl_tq = {}
        leg_colors = {'FL': '#569cd6', 'FR': '#4ec9b0', 'RL': '#ce9178', 'RR': '#dcdcaa'}
        for i, leg in enumerate(['FL', 'FR', 'RL', 'RR']):
            lbl = tk.Label(frame_tq, text=f" {leg}:  0.0", font=font_sm, fg=leg_colors[leg], bg="#1e1e1e", width=22)
            lbl.grid(row=i // 2, column=i % 2, sticky="w")
            self.lbl_tq[leg] = lbl

        # 扭矩超限警告
        self.lbl_warn = tk.Label(self.root, text="", font=("Consolas", 10, "bold"), fg="#ff4444", bg="#1e1e1e")
        self.lbl_warn.pack(pady=2)
        self._warn_flash = False

        self.lbl_stair = tk.Label(self.root, text="", font=("Consolas", 10, "bold"), fg="#d16969", bg="#1e1e1e")
        self.lbl_stair.pack(pady=2)

        self.lbl_hint = tk.Label(self.root, text="1=平地 2=地形 3=楼梯 | W前进 X急停", font=("Consolas", 9), fg="#666666", bg="#1e1e1e")
        self.lbl_hint.pack(side="bottom", pady=4)

        self._update_loop()
        self.root.mainloop()

    def _update_loop(self):
        try:
            d = self.data
            self.lbl_mode.config(text=f"[{d.get('mode', '')}]")

            vx = d.get('vx', 0.0)
            cx = d.get('cmd_x', 0.0)
            self.lbl_x_val.config(text=f"{vx:+.2f} (cmd {cx:+.2f})")
            self.lbl_x_bar.config(text=self._bar(cx, 5.0, 20))

            vy = d.get('vy', 0.0)
            cy = d.get('cmd_y', 0.0)
            self.lbl_y_val.config(text=f"{vy:+.2f} (cmd {cy:+.2f})")
            self.lbl_y_bar.config(text=self._bar(cy, 1.0, 20))

            wy = d.get('wyaw', 0.0)
            cyaw = d.get('cmd_yaw', 0.0)
            self.lbl_z_val.config(text=f"{wy:+.2f} (cmd {cyaw:+.2f})")
            self.lbl_z_bar.config(text=self._bar(cyaw, 1.0, 20))

            # 关节扭矩
            torques = d.get('torques', {})
            torque_warn = d.get('torque_warn', '')
            for leg in ['FL', 'FR', 'RL', 'RR']:
                t = torques.get(leg, [0, 0, 0])
                txt = f" {leg}: {t[0]:+5.1f} {t[1]:+5.1f} {t[2]:+5.1f}"
                self.lbl_tq[leg].config(text=txt)

            # 扭矩超限警告（闪烁效果）
            if torque_warn:
                self._warn_flash = not self._warn_flash
                self.lbl_warn.config(text=torque_warn, fg="#ff4444" if self._warn_flash else "#ff8800")
            else:
                self._warn_flash = False
                self.lbl_warn.config(text="")

            si = d.get('stair_info', '')
            self.lbl_stair.config(text=si)
        except Exception:
            pass
        self.root.after(50, self._update_loop)

    def stop(self):
        if self.root:
            self.root.destroy()

    @staticmethod
    def _bar(val, vmax, width):
        n = min(int(abs(val) / vmax * width) if vmax > 0 else 0, width)
        ch = '>' if val >= 0 else '<'
        return ch * n + '·' * (width - n)


def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # ===== 环境配置 =====
    env_cfg.env.num_envs = 1
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_limb_mass = False

    # ===== 地形配置 =====
    # curriculum=True 生成有组织的地形：列(j)=类型，行(i)=难度
    # 创建后设 curriculum=False 防止 reset 时自动调整 terrain_levels
    env_cfg.terrain.curriculum = True
    env_cfg.terrain.num_rows = 5       # 5个难度等级
    env_cfg.terrain.num_cols = 6      # 6列：平地2 + 起伏2 + 楼梯2
    env_cfg.terrain.mesh_type = 'trimesh'
    env_cfg.terrain.measure_heights = False
    # terrain_proportions 是各类型占比(非累积值)，terrain.py 第48行会做累积求和
    # 累积后: [0.33, 0.66, 0.83, 1.0, 1.0]
    # curriculum 列 choice = j/6 + 0.001:
    #   col 0 (0.001)  < 0.33 -> pyramid_sloped, row0 slope=0 => 纯平地
    #   col 1 (0.168)  < 0.33 -> pyramid_sloped, row0 slope=0 => 纯平地
    #   col 2 (0.334)  < 0.66 -> rough slope + random ±5cm => 起伏地形
    #   col 3 (0.501)  < 0.66 -> rough slope + random ±5cm => 起伏地形
    #   col 4 (0.668)  < 0.83, >= 0.66 -> stairs, < 0.83 => step_height*=-1 => 倒金字塔
    #   col 5 (0.834)  < 1.0,  >= 0.83 -> stairs, >= 0.83 => step_height正 => 正金字塔
    env_cfg.terrain.terrain_proportions = [0.33, 0.33, 0.17, 0.17, 0.0]

    # 关闭 heading_command，否则 ang_vel_yaw 会被覆盖
    env_cfg.commands.heading_command = False
    # 指令范围全设 [0,0]，防止 reset_idx 的 _resample_commands 产生随机指令
    # 实际指令由 _change_cmds 在每步覆盖
    env_cfg.commands.resampling_time = 999999.0
    env_cfg.commands.ranges.lin_vel_x = [0.0, 0.0]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.commands.ranges.heading = [0.0, 0.0]

    # ===== 三种模式配置 =====
    # col/row 指定机器人在 curriculum 地形中的位置
    # 楼梯 row 0~4 对应 step_height = 0.05 + 0.18*(row/5)
    #   row0=5cm  row1=8.6cm  row2=12.2cm  row3=15.8cm  row4=19.4cm
    mode_config = {
        'plane': {
            'x_min': 0.5, 'x_max': 5.0,
            'name': '平地竞速',
            'desc': '谁的速度快，谁胜利',
            'idle_speed': 0.5,
            'col': 0, 'row': 0,
        },
        'terrain': {
            'x_min': 0.5, 'x_max': 0.5,
            'name': '起伏地形',
            'desc': '高低差5cm, 0.5m/s, 谁行走时间长谁胜利',
            'idle_speed': 0.5,
            'col': 2, 'row': 2,
        },
        'stair': {
            'x_min': 0.3, 'x_max': 1.3,
            'name': '楼梯攀爬',
            'desc': '谁越过的台阶更高，谁胜利',
            'idle_speed': 0.8,
            'col': 4, 'row': 2,
        },
    }

    # 楼梯难度等级说明 (row -> 台阶高度)
    stair_levels = {
        0: ('简单', 5.0),
        1: ('中等', 8.6),
        2: ('较难', 12.2),
        3: ('困难', 15.8),
        4: ('极限', 19.4),
    }

    # ===== 创建环境（地形此时生成） =====
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    # 创建后禁用 curriculum，防止 reset 时自动改 terrain_levels
    env.cfg.terrain.curriculum = False

    obs = env.get_observations()

    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)

    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)

    # ===== 可变状态（用 dict 避免线程 nonlocal 问题） =====
    # state 同时作为 SpeedWindow 的共享数据源
    state = {
        'mode': '平地竞速',
        'x_min': mode_config['plane']['x_min'],
        'x_max': mode_config['plane']['x_max'],
        'idle_speed': mode_config['plane']['idle_speed'],
        'switch_requested': None,
        'stair_level_changed': False,
        'stair_info': '',
        'torques': {},
        'torque_warn': '',
        'vx': 0.0, 'vy': 0.0, 'wyaw': 0.0,
        'cmd_x': 0.0, 'cmd_y': 0.0, 'cmd_yaw': 0.0,
    }

    # ===== 启动速度显示窗口（子线程） =====
    speed_win = SpeedWindow(state)
    speed_thread = threading.Thread(target=speed_win.run, daemon=True)
    speed_thread.start()

    # ===== 地形切换函数 =====
    def switch_terrain(mode):
        c = mode_config[mode]
        state['mode'] = c['name']
        state['x_min'] = c['x_min']
        state['x_max'] = c['x_max']
        state['idle_speed'] = c['idle_speed']

        col = c['col']
        row = c['row']
        env.terrain_types[0] = col
        env.terrain_levels[0] = row
        env.env_origins[0] = env.terrain_origins[row, col]

        # 重置机器人到新地形
        env.reset_idx(torch.tensor([0], device=env.device))
        # reset_idx 会 _resample_commands，这里覆盖回 idle 速度
        env._change_cmds(state['idle_speed'], 0.0, 0.0)

        # 相机跟随
        robot_pos = env.env_origins[0].cpu().numpy()
        cam_pos = [robot_pos[0] - 4, robot_pos[1] + 4, 2.5]
        cam_lookat = [robot_pos[0], robot_pos[1], 0.5]
        env.set_camera(cam_pos, cam_lookat)

        print(f"\n{'='*60}")
        print(f"  切换到: {c['name']}")
        print(f"  {c['desc']}")
        print(f"  速度范围: {c['x_min']} - {c['x_max']} m/s")
        if mode == 'stair':
            lv_name, lv_h = stair_levels[row]
            state['stair_info'] = f"楼梯 Lv.{row+1}/5  {lv_name}  {lv_h:.1f}cm"
            print(f"  楼梯难度: {row+1}/5 ({lv_name}, 台阶高度 {lv_h:.1f}cm)")
            print(f"  I / P 切换难度等级")
        else:
            state['stair_info'] = ''
        print(f"{'='*60}")

    # ===== 键盘控制 =====
    keys = {'w': False, 's': False, 'a': False, 'd': False,
            'q': False, 'e': False, 'x': False}

    def on_press(key):
        try:
            k = key.char.lower()
            if k in keys:
                keys[k] = True
            elif k == '1':
                state['switch_requested'] = 'plane'
            elif k == '2':
                state['switch_requested'] = 'terrain'
            elif k == '3':
                state['switch_requested'] = 'stair'
            elif k == 'p':
                state['stair_level_changed'] = ']'
            elif k == 'i':
                state['stair_level_changed'] = '['
        except AttributeError:
            pass

    def on_release(key):
        try:
            k = key.char.lower()
            if k in keys:
                keys[k] = False
        except AttributeError:
            pass

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    print("\n键盘控制:")
    print("  W前进  S后退  A左移  D右移  Q左转  E右转")
    print("  X急停  ESC退出")
    print("  1=平地竞速  2=起伏地形  3=楼梯攀爬")
    print("  [ / ] = 楼梯难度降低/提高 (仅楼梯模式，实际按键: i=降 p=升)\n")

    # 切换到初始模式
    switch_terrain('plane')

    # ===== 速度指令（平滑加减速） =====
    cmd_x = state['idle_speed']
    cmd_y = 0.0
    cmd_yaw = 0.0

    ACCEL = 0.08    # 每步加速量
    DECEL = 0.05    # 每步减速量
    MAX_Y = 1.0
    MAX_YAW = 1.0
    DAMP = 0.85     # 松开按键时的阻尼系数

    logger = Logger(env.dt)
    robot_index = 0
    joint_index = 1
    stop_state_log = 100
    stop_rew_log = env.max_episode_length + 1
    img_idx = 0

    try:
        for i in range(10 * int(env.max_episode_length)):
            # ===== 处理地形切换请求 =====
            if state['switch_requested'] is not None:
                switch_terrain(state['switch_requested'])
                cmd_x = state['idle_speed']
                cmd_y = 0.0
                cmd_yaw = 0.0
                state['switch_requested'] = None

            # ===== 楼梯难度切换（仅楼梯模式有效）=====
            if state['stair_level_changed']:
                if state['mode'] == '楼梯攀爬':
                    c = mode_config['stair']
                    old_row = c['row']
                    if state['stair_level_changed'] == '[':
                        c['row'] = max(0, old_row - 1)
                    else:
                        c['row'] = min(4, old_row + 1)
                    if c['row'] != old_row:
                        col = c['col']
                        row = c['row']
                        env.terrain_types[0] = col
                        env.terrain_levels[0] = row
                        env.env_origins[0] = env.terrain_origins[row, col]
                        env.reset_idx(torch.tensor([0], device=env.device))
                        env._change_cmds(state['idle_speed'], 0.0, 0.0)
                        lv_name, lv_h = stair_levels[row]
                        state['stair_info'] = f"楼梯 Lv.{row+1}/5  {lv_name}  {lv_h:.1f}cm"
                        print(f"\n  楼梯难度: {row+1}/5 ({lv_name}, 台阶高度 {lv_h:.1f}cm)")
                state['stair_level_changed'] = False

            x_max = state['x_max']
            x_min = state['x_min']
            idle_spd = state['idle_speed']
            fixed_speed = (abs(x_max - x_min) < 0.01)  # 定速模式：x_min==x_max

            # ===== 急停 =====
            if keys['x']:
                cmd_x = idle_spd
                cmd_y = 0.0
                cmd_yaw = 0.0
                keys['x'] = False
                print(f"\n  急停! 恢复默认速度: {idle_spd:.2f} m/s")

            # ===== 平滑加减速 =====
            idle = not any([keys[k] for k in ['w', 's', 'a', 'd', 'q', 'e']])

            if fixed_speed:
                # 定速模式（起伏地形）：cmd_x 锁定，但允许转弯
                cmd_x = idle_spd
                if keys['q']:
                    cmd_yaw = min(cmd_yaw + ACCEL, MAX_YAW)
                elif keys['e']:
                    cmd_yaw = max(cmd_yaw - ACCEL, -MAX_YAW)
                else:
                    cmd_yaw *= DAMP
                    if abs(cmd_yaw) < 0.01:
                        cmd_yaw = 0.0
                if keys['a']:
                    cmd_y = min(cmd_y + ACCEL, MAX_Y)
                elif keys['d']:
                    cmd_y = max(cmd_y - ACCEL, -MAX_Y)
                else:
                    cmd_y *= DAMP
                    if abs(cmd_y) < 0.01:
                        cmd_y = 0.0
            elif idle:
                # 无按键：平滑回到 idle_speed
                if abs(cmd_x - idle_spd) > 0.01:
                    if cmd_x < idle_spd:
                        cmd_x = min(idle_spd, cmd_x + ACCEL)
                    else:
                        cmd_x = max(idle_spd, cmd_x - DECEL)
                cmd_y *= DAMP
                cmd_yaw *= DAMP
                if abs(cmd_y) < 0.01:
                    cmd_y = 0.0
                if abs(cmd_yaw) < 0.01:
                    cmd_yaw = 0.0
            else:
                # 前后
                if keys['w']:
                    cmd_x = min(cmd_x + ACCEL, x_max)
                elif keys['s']:
                    cmd_x = max(cmd_x - ACCEL, -x_max)
                else:
                    if cmd_x > idle_spd:
                        cmd_x = max(idle_spd, cmd_x - DECEL)
                    elif cmd_x < idle_spd:
                        cmd_x = min(idle_spd, cmd_x + DECEL)

                # 左右
                if keys['a']:
                    cmd_y = min(cmd_y + ACCEL, MAX_Y)
                elif keys['d']:
                    cmd_y = max(cmd_y - ACCEL, -MAX_Y)
                else:
                    cmd_y *= DAMP
                    if abs(cmd_y) < 0.01:
                        cmd_y = 0.0

                # 转向
                if keys['q']:
                    cmd_yaw = min(cmd_yaw + ACCEL, MAX_YAW)
                elif keys['e']:
                    cmd_yaw = max(cmd_yaw - ACCEL, -MAX_YAW)
                else:
                    cmd_yaw *= DAMP
                    if abs(cmd_yaw) < 0.01:
                        cmd_yaw = 0.0

            # ===== 更新速度显示窗口数据（不刷屏） =====
            state['vx'] = env.base_lin_vel[0, 0].item()
            state['vy'] = env.base_lin_vel[0, 1].item()
            state['wyaw'] = env.base_ang_vel[0, 2].item()
            state['cmd_x'] = cmd_x
            state['cmd_y'] = cmd_y
            state['cmd_yaw'] = cmd_yaw
            # 关节扭矩: Go1 12关节, 每腿3个(hip/thigh/calf), 顺序 FL_hip,FL_thigh,FL_calf, FR_...
            tq = env.torques[0].cpu().numpy()
            state['torques'] = {
                'FL': [tq[0], tq[1], tq[2]],
                'FR': [tq[3], tq[4], tq[5]],
                'RL': [tq[6], tq[7], tq[8]],
                'RR': [tq[9], tq[10], tq[11]],
            }
            # 扭矩安全检查 (Go1 极限 23.7Nm, 安全值 80% = 18.96Nm)
            TORQUE_SAFE = 19.0
            joint_names = ['FL_hip','FL_thigh','FL_calf','FR_hip','FR_thigh','FR_calf',
                           'RL_hip','RL_thigh','RL_calf','RR_hip','RR_thigh','RR_calf']
            warn_joints = [joint_names[i] for i in range(12) if abs(tq[i]) > TORQUE_SAFE]
            if warn_joints:
                state['torque_warn'] = "!! " + " ".join(warn_joints) + " 超限!"
            else:
                state['torque_warn'] = ''

            actions = policy(obs.detach())
            obs, _, rews, dones, infos = env.step(actions.detach())
            # _change_cmds 必须在 step() 之后调用
            # 因为 step() 内部的 reset_idx 会 _resample_commands 覆盖指令
            env._change_cmds(cmd_x, cmd_y, cmd_yaw)

            if RECORD_FRAMES:
                if i % 2:
                    filename = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported',
                                            'frames', f"{img_idx}.png")
                    env.gym.write_viewer_image_to_file(env.viewer, filename)
                    img_idx += 1

            if i < stop_state_log:
                logger.log_states(
                    {
                        'dof_pos_target': actions[robot_index, joint_index].item() * env.cfg.control.action_scale,
                        'dof_pos': env.dof_pos[robot_index, joint_index].item(),
                        'dof_vel': env.dof_vel[robot_index, joint_index].item(),
                        'dof_torque': env.torques[robot_index, joint_index].item(),
                        'command_x': env.commands[robot_index, 0].item(),
                        'command_y': env.commands[robot_index, 1].item(),
                        'command_yaw': env.commands[robot_index, 2].item(),
                        'base_vel_x': env.base_lin_vel[robot_index, 0].item(),
                        'base_vel_y': env.base_lin_vel[robot_index, 1].item(),
                        'base_vel_z': env.base_lin_vel[robot_index, 2].item(),
                        'base_vel_yaw': env.base_ang_vel[robot_index, 2].item(),
                        'contact_forces_z': env.contact_forces[robot_index, env.feet_indices, 2].cpu().numpy()
                    }
                )
            elif i == stop_state_log:
                logger.plot_states()
            if 0 < i < stop_rew_log:
                if infos["episode"]:
                    num_episodes = torch.sum(env.reset_buf).item()
                    if num_episodes > 0:
                        logger.log_rewards(infos["episode"], num_episodes)
            elif i == stop_rew_log:
                logger.print_rewards()

    except SystemExit:
        pass  # ESC 或窗口关闭触发
    finally:
        speed_win.stop()
        print()
        listener.stop()


if __name__ == '__main__':
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    MOVE_CAMERA = False
    args = get_args()
    play(args)
