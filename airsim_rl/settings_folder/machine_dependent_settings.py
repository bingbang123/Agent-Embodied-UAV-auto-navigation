"""与机器相关的路径配置（换机器只需要改这里）。

旧的 airlearning-ue4 室内场景路径仍然保留，但默认走 AeroVLA/TravelUAV 场景。
"""

# ---------------- 旧：airlearning-ue4 程序化室内竞技场 ----------------
json_file_addr = "/home/winter/airlearning-ue4/Content/JsonFiles/EnvGenConfig.json"
game_file = "/home/winter/airlearning-ue4/AirLearning.uproject"
unreal_host_shared_dir = ""
unreal_exe_path = "/home/winter/UnrealEngine/Engine/Binaries/Linux/UE4Editor"

# ---------------- 新：AeroVLA / TravelUAV 场景 ----------------
# 由 AirSim_Data/tools/migrate_scenes.py 生成
aerovla_registry = "/data3/sunwencheng/AirSim_Data/scenes/registry.json"
aerovla_scene = "Japanese_Street"
