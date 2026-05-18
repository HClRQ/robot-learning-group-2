import cv2
import numpy as np
import time
import json
import os
import sys

WORKSPACE_PATH = "/home/robot-learning-group-2/workspace/code-as-policies-yucheng"
if WORKSPACE_PATH not in sys.path:
    sys.path.append(WORKSPACE_PATH)

# 导入 LeRobot 原生控制库
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

# 🌟 导入你们的 Pinocchio 库
from utils.trajectory import SO101Kinematics, move_to_xyz, pointing_down_pose

# ================= 1. 【核心配置区】 =================

# 👇 🌟 新增：在这里指定你想要读取和调节 PID 的电机名称
TUNE_PID_MOTORS = [ 
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex"
]

INIT_JOINT_ANGLES = {
    "shoulder_pan.pos":   -5.1,   
    "shoulder_lift.pos": -65.3,  
    "elbow_flex.pos":    77.8,  
    "wrist_flex.pos":     55.0,  
    "wrist_roll.pos":    -88.9,  
    "gripper.pos":        0.0    
}

TOOL_OFFSET_X = 0.0

JSON_FILE_PATH = "/home/robot-learning-group-2/workspace/code-as-policies-yucheng/calibration/hand_eye_result.json" 
URDF_PATH = "/home/robot-learning-group-2/workspace/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"

Z_HOVER_OFFSET = 0.02 # 悬停高度

# ================= 2. 核心数学函数 =================

def pixel_to_3d_on_plane(u, v, K, T_cam_to_base, target_z):
    R_mat = T_cam_to_base[:3, :3]
    O_base = T_cam_to_base[:3, 3]
    K_inv = np.linalg.inv(K)
    pixel_homogeneous = np.array([u, v, 1.0])
    d_cam = K_inv @ pixel_homogeneous
    d_base = R_mat @ d_cam
    
    if abs(d_base[2]) < 1e-6: return None 
        
    s = (target_z - O_base[2]) / d_base[2]
    target_x = O_base[0] + s * d_base[0]
    target_y = O_base[1] + s * d_base[1]
    
    return np.array([target_x, target_y, 0.0])

def get_latest_frame(cap):
    for _ in range(5):
        cap.grab()
    ret, frame = cap.retrieve()
    return frame if ret else None

# ================= 3. 主程序 =================

def main():
    # 1. 硬件连接
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("🦾 正在连接机械臂...")
    robot = SO100Follower(SO100FollowerConfig(port="/dev/ttyACM0", id="final_group2_follower_arm"))
    robot.connect()
    motor_names = list(robot.bus.motors.keys())

    # =================================================================
    # 🌟 新增：PID 读取与动态调节模块
    # =================================================================
    if TUNE_PID_MOTORS:
        print("\n" + "="*40)
        print("🛠️ 动态 PID 调节模式")
        print("="*40)
        # 尝试不同版本的 LeRobot/Feetech 寄存器名称
        pid_registers = ["P_Coefficient", "I_Coefficient", "D_Coefficient"]
        
        for m_name in TUNE_PID_MOTORS:
            if m_name not in motor_names:
                print(f"⚠️ 找不到电机: {m_name}，跳过。")
                continue
                
            print(f"\n👉 正在查询 [{m_name}] 的 PID 值...")
            try:
                # 读取当前 PID
                # 注意：bus.read 返回的可能是列表（如果传入的是列表）或单个值，我们取 [0] 或直接用
                p_val = motor_bus.read(pid_registers[0], m_name)
                i_val = robot.bus.read(pid_registers[1], m_name)
                d_val = robot.bus.read(pid_registers[2], m_name)
                
                # 如果返回的是列表，则取第一个元素
                if isinstance(p_val, list): p_val = p_val[0]
                if isinstance(i_val, list): i_val = i_val[0]
                if isinstance(d_val, list): d_val = d_val[0]
                
                print(f"   当前值 -> P: {p_val}, I: {i_val}, D: {d_val}")
                
                # 用户输入新值
                new_p = input(f"   请输入新的 P 值 (直接回车保持不变): ").strip()
                if new_p: robot.bus.write(pid_registers[0], m_name, int(new_p))
                
                new_i = input(f"   请输入新的 I 值 (直接回车保持不变): ").strip()
                if new_i: robot.bus.write(pid_registers[1], m_name, int(new_i))
                
                new_d = input(f"   请输入新的 D 值 (直接回车保持不变): ").strip()
                if new_d: robot.bus.write(pid_registers[2], m_name, int(new_d))
                
                if new_p or new_i or new_d:
                    print(f"   ✅ [{m_name}] PID 已更新！")
                    
            except Exception as e:
                print(f"   ❌ 无法读取/写入该电机的 PID (可能底层不支持该寄存器名)。报错: {e}")
        
        print("\n✅ PID 调节环节结束，准备进入视觉测试流程...")
        time.sleep(1.0)
    # =================================================================

    # 2. 启动 Pinocchio 运动学引擎 
    ACTIVE_IK_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
    kinematics = SO101Kinematics(urdf_path=URDF_PATH, arm_joint_names=ACTIVE_IK_JOINTS, check_collisions=False)

    # 3. 加载手眼标定数据
    if not os.path.exists(JSON_FILE_PATH):
        print(f"❌ 错误: 找不到 {JSON_FILE_PATH}")
        return
    with open(JSON_FILE_PATH, 'r') as f:
        calib_data = json.load(f)
    K = np.array(calib_data["camera_matrix"])
    dist = np.array(calib_data["dist_coeffs"])
    T_ee_to_cam = np.array(calib_data["T_cam2gripper"])

    try:
        init_q = np.array([INIT_JOINT_ANGLES[f"{n}.pos"] for n in motor_names])
    except KeyError as e:
        print(f"❌ 错误: INIT_JOINT_ANGLES 缺少关节 {e}")
        return

    round_idx = 1
    try:
        while True:
            print(f"\n--- 🔄 第 {round_idx} 轮测试开始 ---")
            
            print(f"🚀 正在安全移动回初始观测位姿...")
            obs = robot.get_observation()
            start_q = np.array([obs[f"{n}.pos"] for n in motor_names])
            steps = 100
            for i in range(steps):
                t = (i + 1) / steps
                interp_q = start_q + t * (init_q - start_q)
                robot.send_action({f"{n}.pos": float(interp_q[j]) for j, n in enumerate(motor_names)})
                time.sleep(0.02)
            time.sleep(1.0) 

            frame = get_latest_frame(cap)
            undistorted = cv2.undistort(frame, K, dist)
            cv2.imwrite("last_snap.jpg", undistorted)
            print(f"📸 拍照成功！请查看 last_snap.jpg")

            try:
                pixel_str = input(f"⌨️ 请输入目标像素坐标 U,V (例如 320,240): ")
                u, v = map(float, pixel_str.replace('，', ',').split(','))
                target_z = float(input("请输入平面高度 (米, 桌面通常填 0.0): ") or 0.0)
            except Exception as e:
                print(f"❌ 输入错误，跳过本轮: {e}")
                continue

            marked_frame = undistorted.copy()
            cv2.drawMarker(marked_frame, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.imwrite("marked_verification.jpg", marked_frame)

            current_obs = robot.get_observation()
            current_q = np.array([current_obs[f"{n}.pos"] for n in motor_names])
            T_base_to_ee = kinematics.forward_kinematics(current_q)
            T_base_to_cam = T_base_to_ee @ T_ee_to_cam
            
            target_xyz = pixel_to_3d_on_plane(u, v, K, T_base_to_cam, target_z)
            if target_xyz is None: continue

            target_xyz[0] += TOOL_OFFSET_X
            print(f"🎯 目标物理坐标 (Robot Base): X={target_xyz[0]*1000:.1f}mm, Y={target_xyz[1]*1000:.1f}mm")
            
            hover_xyz = target_xyz.copy()
            hover_xyz[2] += Z_HOVER_OFFSET
            
            print("🦾 采用 Pinocchio 笛卡尔直线插补前往目标...")
            try:
                move_to_xyz(robot=robot, kinematics=kinematics, motor_names=motor_names, target_xyz=tuple(hover_xyz), speed=0.08)
            except RuntimeError as e:
                print(f"💥 轨迹中断: {e}")
                continue
            
            print("\n🏁 已到达目标上方。")
            input("请核对位置，按 [Enter] 回车键将返回初始观测位姿...")
            round_idx += 1

    except KeyboardInterrupt:
        print("\n🛑 用户中止程序。")
    finally:
        robot.disconnect()
        cap.release()

if __name__ == "__main__":
    main()