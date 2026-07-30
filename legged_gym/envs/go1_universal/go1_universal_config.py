from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class Go1UniversalCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_observations = 52          # 48(原始) + 4(clock_inputs 步态时钟)
        # Gait clock 参数（阶段1：固定 trot）
        gait_frequency = 3.0           # 步频 Hz（trot 典型 2.5~3.5）
        gait_phase = 0.5               # 对角相位偏移（0.5 = 标准trot）
        gait_offset = 0.0              # 前后偏移
        gait_bounds = 0.0              # 边界偏移
        gait_duration = 0.5            # stance 占比

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'trimesh'           # ✅ 改为高度场地形
        measure_heights = False             # ✅ 保持 False（48维）
        curriculum = True                   # ✅ 开启课程学习
        max_init_terrain_level = 2       # ✅ 从简单开始
        num_rows = 10
        num_cols = 20
        terrain_length = 8.
        terrain_width = 8.
        terrain_proportions = [0.2, 0.2, 0.2, 0.2, 0.2]  # ✅ 五种地形混合
        slope_treshold = 0.75
        #static_friction = 1.5       # 静摩擦系数
        #dynamic_friction = 1.5       # 动摩擦系数
        #restitution = 0.0            

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.32]
        rot = [0.0, 0.0, 0.0, 1.0]
        lin_vel = [2.0, 0.0, 0.0]
        ang_vel = [0.0, 0.0, 0.0]
        default_joint_angles = {
            'FL_hip_joint': 0.1, 'RL_hip_joint': 0.1,
            'FR_hip_joint': -0.1, 'RR_hip_joint': -0.1,
            'FL_thigh_joint': 0.8, 'RL_thigh_joint': 1.,
            'FR_thigh_joint': 0.8, 'RR_thigh_joint': 1.,
            'FL_calf_joint': -1.5, 'RL_calf_joint': -1.5,
            'FR_calf_joint': -1.5, 'RR_calf_joint': -1.5,
        }

    class control(LeggedRobotCfg.control):
        control_type = 'P'
        stiffness = {'hip_joint': 25., 'thigh_joint': 30., 'calf_joint': 30.}  # 降低：实物安全范围
        damping = {'hip_joint': 0.5, 'thigh_joint': 0.8, 'calf_joint': 1.0}  # calf/thigh增加damping：吸收楼梯触地冲击→减少力矩尖峰
        action_scale = 0.20
        decimation = 4
        hip_scale_reduction = 0.5       # hip 关节 action_scale 缩减系数，防止腿过度外撇
        use_actuator_network = True
        actuator_net_file = "{LEGGED_GYM_ROOT_DIR}/resources/actuator_nets/go1_net.pt"

    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go1/urdf/go1.urdf'
        name = "go1"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_base_mass = True
        added_mass_range = [-1.0, 1.0]
        randomize_limb_mass = True
        added_limb_percentage = [-0.2, 0.2]

    class commands:
        curriculum = False
        max_curriculum = 1
        num_commands = 4
        resampling_time = 10.0
        heading_command = False
        class ranges:
            lin_vel_x = [0.3, 2.8]      # ✅ 覆盖低速到高速
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [-1.5, 1.5]
            heading = [0.0, 0.0]

    class rewards(LeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.95
        base_height_target = 0.30    # Go1 正常站立高度，之前0.28太低导致蹲着走
        tracking_sigma = 0.25        # 精确跟踪，防止速度漂移

        class scales(LeggedRobotCfg.rewards.scales):
            # === 速度 ===
            tracking_lin_vel = 3.5    # 降到3.5：与平地竞速一致，不追求极限
            tracking_ang_vel = 1.2

            # === 姿态 ===
            orientation = -1.5          # 平衡：允许楼梯上适度前倾，又不让身体过度倾斜
            ang_vel_xy = -0.5         # 平衡：允许爬楼梯时身体有一定晃动，又不持续晃动
            lin_vel_z = -0.10    # 保持：允许楼梯抬腿的垂直速度

            # === 步态 ===
            feet_air_time = 1.5        # 保持：鼓励更长的腾空时间=更高抬腿
            #trot = 0.5                  # 保持：对角步态
            hip_motion = -0.5          # 平衡：防止hip yaw漂移，又不限制转向灵活性
            # hip_symmetry = -0.5       # 保持关闭
            foot_stance_width = -3.0   # 基于脚位置的站姿宽度约束：甜区0.12~0.25m，防止外八和内收

            # === 行为约束 ===
            no_turn = -1.5            # 平衡：惩罚楼梯上转向，又不影响正常转向
            no_sideways = -0.5          # 平衡：惩罚横向移动，又允许必要的调整
            #base_height = -8.0          # 平衡：允许楼梯上适度降低重心，又不让高度完全失控

            # === 基础 ===
            torques = -0.00025
            dof_pos_limits = -10.0
            action_rate = -0.015
            torque_limits = -2.0            # 平衡：允许必要的力矩抬腿，又不让持续超载


            # === 地形 ===
            collision = -0.01
            stumble = -4.0
            #foot_slip = -0.3            # 惩罚触地脚的水平滑动（楼梯打滑）

    class normalization(LeggedRobotCfg.normalization):
        clip_actions = 6.0              # 限制action范围→降低峰值力矩
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            # 没有 height_measurements（48维）

    #class noise(LeggedRobotCfg.noise):
        #add_noise = True
        #noise_level = 1.0
        #class noise_scales:
            #dof_pos = 0.01
            #dof_vel = 1.5
           # lin_vel = 0.1
            #ang_vel = 0.2
            #gravity = 0.05
            # 没有 height_measurements（48维）


class Go1UniversalCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        schedule = 'adaptive'
        desired_kl = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'universal_go1'
    
