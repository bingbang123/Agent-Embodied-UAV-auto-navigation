import os
import settings_folder.machine_dependent_settings as mds

# ---------------------------
# imports 
# ---------------------------
# Augmenting the sys.path with relavant folders
settings_file_path = os.path.realpath(__file__)
settings_dir_path = os.path.dirname(settings_file_path)
proj_root_path = os.path.abspath(settings_dir_path + "/..")
os.sys.path.insert(0, proj_root_path)

# used for game configuration handling
# change it to adapt to your computer
json_file_addr = mds.json_file_addr

# used for start, restart and killing the game
game_file = mds.game_file
unreal_host_shared_dir = mds.unreal_host_shared_dir
unreal_exec = mds.unreal_exe_path

# ---------------------------
# range
# ---------------------------

easy_range_dic = { "End": ["Mutable"],
                                      "MinimumDistance": [5,10],
                                      "EnvType": ["Indoor"],
                                      "ArenaSize": [[27, 27, 10],[30,30,10]],
                                      "PlayerStart": [[0, 0, 0]],
                                      "NumberOfDynamicObjects": list(range(0, 1)),
                                      "Walls1": [[200, 13, 99],[255, 255, 10],[0, 10, 10],[10, 100, 100],[126, 11, 90]],
                                      "Seed": list(range(0, 10000)),
                                      "VelocityRange": [[0, 2]],
                                      "Name": ["Name"],
                                      "NumberOfObjects": list(range(8, 12))}
medium_range_dic = { "End": ["Mutable"],
                                      "MinimumDistance": [5,10],
                                      "EnvType": ["Indoor"],
                                      "ArenaSize": [[40, 40, 10],[45, 45, 10],[55, 55, 10],[50, 50, 10]],
                                      "PlayerStart": [[0, 0, 0]],
                                      "NumberOfDynamicObjects": list(range(0, 1)),
                                      "Walls1": [[200, 13, 99],[255, 255, 10],[0, 10, 10],[10, 100, 100],[126, 11, 90]],
                                      "Seed": list(range(0, 10000)),
                                      "VelocityRange": [[0, 4]],
                                      "Name": ["Name"],
                                      "NumberOfObjects": list(range(15, 22))}
hard_range_dic = { "End": ["Mutable"],
                                      "MinimumDistance": [5,10],
                                      "EnvType": ["Indoor"],
                                      "ArenaSize": [[65, 65, 10],[55, 55, 10],[60, 60, 10]],
                                      "PlayerStart": [[0, 0, 0]],
                                      "NumberOfDynamicObjects": list(range(0, 1)),
                                      "Walls1": [[200, 13, 99],[255, 255, 10],[0, 10, 10],[10, 100, 100],[126, 11, 90]],
                                      "Seed": list(range(0, 10000)),
                                      "VelocityRange": [[0, 5]],
                                      "Name": ["Name"],
                                      "NumberOfObjects": list(range(25, 35))}
default_range_dic = easy_range_dic
# ------------------------------------------------------------
#-game related-
# ------------------------------------------------------------
game_proc_pid = ''  # process associa

# ---------------------------
# sampling frequency
# ---------------------------
end_randomization_mode = "inclusive"  # whether each level of difficulty should be inclusive (including the previous level) or exclusive

# how frequently to update the environment this is based on epides
#哪些变量可以在重启unreal后可以改变，以及改变的周期
environment_change_frequency = {"ArenaSize":5, "Seed": 5, "NumberOfObjects": 5, "End": 3, "Walls1": 3,"MinimumDistance":3}

# ------------------------------------------------------------
#                               -Drone related-
## ------------------------------------------------------------
#ip = '10.243.49.243'
ip = '127.0.0.1'

# ---------------------------
# parameters
# ---------------------------
vel_duration=0.4
double_dqn = False
mv_fw_dur = 0.4
mv_fw_spd_1 = 1* 0.5
mv_fw_spd_2 = 2* 0.5
mv_fw_spd_3 = 3* 0.5
mv_fw_spd_4 = 4* 0.5
mv_fw_spd_5 = 5* 0.5
rot_dur = 0.1#0.15
# yaw_rate = (180/180)*math.pi #in degree
yaw_rate_1_1 = 108.  # FOV of front camera
yaw_rate_1_2 = yaw_rate_1_1 * 0.5  # yaw right by this angle
yaw_rate_1_4 = yaw_rate_1_2 * 0.5
yaw_rate_1_8 = yaw_rate_1_4 * 0.5
yaw_rate_1_16 = yaw_rate_1_8 * 0.5
yaw_rate_2_1 = -108.  # -2 time the FOV of front camera
yaw_rate_2_2 = yaw_rate_2_1 * 0.5  # yaw left by this angle
yaw_rate_2_4 = yaw_rate_2_2 * 0.5
yaw_rate_2_8 = yaw_rate_2_4 * 0.5
yaw_rate_2_16 = yaw_rate_2_8 * 0.5


# ---------------------------
# general params
# ---------------------------
nb_max_episodes_steps = 512*3  # pay attention
success_distance_to_goal = 2
slow_down_activation_distance =  2*success_distance_to_goal  # detrmines at which distance we will punish the higher velocities

# ---------------------------
# reseting params
# ---------------------------
connection_count_threshold = 20  # the upper bound to try to connect to multirouter
restart_game_from_scratch_count_threshold = 3  # the upper bound to try to reload unreal from scratch
window_restart_ctr_threshold = 2  # how many times we are allowed to restart the window
# before easying up the randomization

#-------------------------------
#control mode
control_mode="Discrete" # "moveByVelocity" "Discrete"

#-------------------------------
#algorithm
algo = 'PPO'

# ============================================================
# 场景来源：AeroVLA / TravelUAV (推荐) 或旧的 airlearning-ue4 室内竞技场
# ============================================================
scene_source = "aerovla"          # "aerovla" | "airlearning_ue4"

aerovla_registry = mds.aerovla_registry
aerovla_scene = mds.aerovla_scene
aerovla_split = "train"           # train: 精选训练航线 / all: 全部航线
aerovla_route_mode = "cycle"      # cycle: 逐条轮换 / random: 随机采样
aerovla_start_yaw = "goal"          # goal: 起始机头朝向终点(默认, 便于学)
                                  # route: 用示范轨迹的 start_yaw(更贴近 AeroVLA 原始设定)

# ------------------------------------------------------------
# AirSim 连接（车辆/相机名与场景 settings json 一致）
# ------------------------------------------------------------
port = 41452
vehicle_name = "Drone_1"
depth_camera = "FrontCamera"
rgb_camera = "FrontCamera"
random_start_yaw = False
settle_vel = 0.5
recovery_altitude = 60.0          # 复位失败时先抬到的相对高度(米)

# ------------------------------------------------------------
# 观测
# ------------------------------------------------------------
obs_depth_size = 112
obs_stack_frames = 4
depth_max = 20.0                  # 深度裁剪上限(米)，映射到 0..255
inform_dim = 9                    # 与 algorithm/model.py、utils/storage.py 保持一致
inform_pos_scale = 100.0
inform_vel_scale = 5.0
inform_dist_scale = 200.0

# ------------------------------------------------------------
# 10 维离散动作（论文 3.1.2）
#   0 左偏航 / 1 右偏航
#   2 前进1.0 / 3 前进1.5
#   4 前进1.0+左偏航 / 5 前进1.5+左偏航
#   6 前进1.0+右偏航 / 7 前进1.5+右偏航
#   8 上升 / 9 下降
# ------------------------------------------------------------
action_duration = 0.5             # 单个动作持续(秒)
act_fw_slow = 1.0                 # 慢速前进(m/s)
act_fw_fast = 1.5                 # 快速前进(m/s)
act_yaw_rate = 15.0               # 偏航角速率(度/秒)
act_up_spd = 0.5                  # 上升速度(m/s)
act_down_spd = 0.5                # 下降速度(m/s)
act_brake_duration = 0.2          # 动作结束后的制动(秒)

# ------------------------------------------------------------
# 课程学习（CLSA-SAC 的 "CL"）
# 航线按起终点距离由短到长排序，先只开放短航线；
# 成功率达到阈值后逐级放开更长的航线，难度递进。
# ------------------------------------------------------------
curriculum_enabled = True
curriculum_success_rate = 0.62    # 触发升级所需的成功率阈值(滚动100集; 0.5 会跳级过快)
curriculum_stages = [0.1, 0.25, 0.5, 0.75, 1.0]   # 各阶段开放的航线比例(3/7/15/22/30 条)
curriculum_min_episodes = 150     # 当前阶段至少跑满多少集才允许升级

# ------------------------------------------------------------
# 奖励（论文式 3.1）
# ------------------------------------------------------------
reward_goal = 20.0
reward_collision = -20.0
reward_timeout = -20.0
reward_dist_k = 0.03
