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

#INIT_JOINT_ANGLES = {
#    "shoulder_pan.pos":   -37.5,   # refine偏左
#    "shoulder_lift.pos": -38.2,  
#    "elbow_flex.pos":    53.5,  
#    "wrist_flex.pos":     52.6,  
#    "wrist_roll.pos":    -98.5,  
#    "gripper.pos":        0.1    
#}

#INIT_JOINT_ANGLES = {
#    "shoulder_pan.pos":   -2.7,   # 居中
#    "shoulder_lift.pos": -31.6,  # 稍微抬起
#    "elbow_flex.pos":    4.6,  # 稍微弯曲
#    "wrist_flex.pos":     90.5,  # 确保手腕垂直向下看
#    "wrist_roll.pos":    -88.6,  # 根据你的相机安装位置调整
#    "gripper.pos":        1.1    
#}

INIT_JOINT_ANGLES = {
    "shoulder_pan.pos":   -5.1,   # refine中心
    "shoulder_lift.pos": -65.3,  
    "elbow_flex.pos":    77.8,  
    "wrist_flex.pos":     55.0,  
    "wrist_roll.pos":    -88.9,  
    "gripper.pos":        0.0    
}

TOOL_OFFSET_X = 0.0

# 路径配置
JSON_FILE_PATH = "/home/robot-learning-group-2/workspace/code-as-policies-yucheng/calibration/hand_eye_result.json" 
URDF_PATH = "/home/robot-learning-group-2/workspace/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"

Z_HOVER_OFFSET = 0.02 # 悬停高度 (2cm)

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
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("🦾 正在连接机械臂...")
    robot = SO100Follower(SO100FollowerConfig(port="/dev/ttyACM0", id="final_group2_follower_arm"))
    robot.connect()
    motor_names = list(robot.bus.motors.keys())

    # =================================================================
    # 🌟 模块 1：读取并打印当前所有 Motor 的 PID 及 Startup 值
    # =================================================================
    print("\n" + "="*55)
    print("📋 当前机械臂各关节 PID & Startup 参数状态")
    print("="*55)
    pid_registers = ["P_Coefficient", "I_Coefficient", "D_Coefficient", "Minimum_Startup_Force"]
    for m_name in motor_names:
        try:
            p_val = robot.bus.read(pid_registers[0], m_name)
            i_val = robot.bus.read(pid_registers[1], m_name)
            d_val = robot.bus.read(pid_registers[2], m_name)
            s_val = robot.bus.read(pid_registers[3], m_name)
            
            if isinstance(p_val, list): p_val = p_val[0]
            if isinstance(i_val, list): i_val = i_val[0]
            if isinstance(d_val, list): d_val = d_val[0]
            if isinstance(s_val, list): s_val = s_val[0]
            
            print(f"[{m_name:<15}] P: {p_val:>3},  I: {i_val:>3},  D: {d_val:>3},  Startup: {s_val:>3}")
        except Exception as e:
            print(f"[{m_name:<15}] ⚠️ 读取失败: {e}")
    print("="*55 + "\n")
    time.sleep(1.0)
    # =================================================================

    ACTIVE_IK_JOINTS = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",

    ]
    kinematics = SO101Kinematics(
        urdf_path=URDF_PATH, 
        arm_joint_names=ACTIVE_IK_JOINTS, 
        check_collisions=False
    )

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
            if frame is None:
                print("❌ 警告：无法从相机获取画面！")
                continue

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
            
            hover_xyz = target_xyz.copy()
            hover_xyz[2] += Z_HOVER_OFFSET
            
            print(f"🎯 视觉指令坐标 (悬停点): X={hover_xyz[0]*1000:.1f}mm, Y={hover_xyz[1]*1000:.1f}mm, Z={hover_xyz[2]*1000:.1f}mm")
            print("🦾 采用 Pinocchio 笛卡尔直线插补前往目标...")
            
            # 👇 🌟 修改点：直接用 target_q 接住返回值
            try:
                target_q = move_to_xyz(
                    robot=robot,
                    kinematics=kinematics,
                    motor_names=motor_names,
                    target_xyz=tuple(hover_xyz),
                    speed=0.08 
                )
            except RuntimeError as e:
                print(f"💥 轨迹中断: {e}")
                continue
            
            # =================================================================
            # 🌟 模块 2：IK / FK 精度验证与误差对比
            # =================================================================
            time.sleep(0.8) 
            
            # 获取硬件真实的关节角度反馈
            final_obs = robot.get_observation()
            final_q = np.array([final_obs[f"{n}.pos"] for n in motor_names])
            
            # 打印关节角度深度对比表
            print("\n⚙️ 关节角度精度核对 (底层最终指令 vs 物理硬件反馈):")
            for i, name in enumerate(motor_names):
                t_val = target_q[i]
                a_val = final_q[i]
                err_val = a_val - t_val
                warning = " ⚠️" if abs(err_val) > 1.0 else ""
                print(f"  [{name:<15}] 指令: {t_val:>7.2f}°, 实际: {a_val:>7.2f}°, 误差: {err_val:>6.2f}°{warning}")
            
            # 打印末端 3D 坐标误差 (综合了物理+算法)
            T_actual_ee = kinematics.forward_kinematics(final_q)
            actual_xyz = T_actual_ee[:3, 3]
            
            print(f"\n🤖 实际到达坐标 (FK反馈): X={actual_xyz[0]*1000:.1f}mm, Y={actual_xyz[1]*1000:.1f}mm, Z={actual_xyz[2]*1000:.1f}mm")
            
            error_xyz = (actual_xyz - hover_xyz) * 1000
            error_dist = np.linalg.norm(error_xyz)
            
            print(f"📐 各轴整体执行误差: dX={error_xyz[0]:.2f}mm, dY={error_xyz[1]:.2f}mm, dZ={error_xyz[2]:.2f}mm")
            print(f"📏 总空间距离误差:   {error_dist:.2f}mm")
            # =================================================================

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