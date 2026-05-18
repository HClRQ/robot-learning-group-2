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
from lerobot.motors.motors_bus import get_address

# 🌟 导入你们的 Pinocchio 库
from utils.trajectory import SO101Kinematics, move_to_xyz, pointing_down_pose

# ================= 1. 【核心配置区】 =================

# 👇 🌟 指定你想要读取和调节 PID 的电机名称
TUNE_PID_MOTORS = [
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex"
]

# 调好的 I 值：运动时启用，落位稳定后清零防抖
TUNED_I_VALUES = {
    "shoulder_lift": 8,
    "elbow_flex":    8,
    "wrist_flex":    5,
}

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

def _wr_pid(robot, data_name, m_name, val, num_retry=3):
    model = robot.bus.motors[m_name].model
    motor_id = robot.bus.motors[m_name].id
    addr, length = get_address(robot.bus.model_ctrl_table, model, data_name)
    comm, error = robot.bus._write(addr, length, motor_id, int(val), num_retry=num_retry, raise_on_error=False)
    comm_ok = robot.bus._is_comm_success(comm)
    err_ok = not robot.bus._is_error(error)
    rb = robot.bus.read(data_name, m_name)
    if isinstance(rb, list): rb = rb[0]
    rb_ok = (rb == val)
    if comm_ok and err_ok and rb_ok:
        print(f"   [{m_name}] {data_name}={val} ✅")
    else:
        print(f"   [{m_name}] {data_name}={val} ❌  comm={'OK' if comm_ok else 'FAIL'} error={error:#04x} readback={rb}")
    return rb_ok

def set_i_coefficients(robot, values: dict):
    for m_name, val in values.items():
        _wr_pid(robot, "I_Coefficient", m_name, val)

def clear_i_coefficients(robot, values: dict):
    for m_name in values:
        _wr_pid(robot, "I_Coefficient", m_name, 0)

def main():
    # 1. 硬件连接
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("🦾 正在连接机械臂...")
    robot = SO100Follower(SO100FollowerConfig(port="/dev/ttyACM0", id="final_group2_follower_arm"))
    robot.connect()
    motor_names = list(robot.bus.motors.keys())

    # =================================================================
    # 🌟 PID 读取与动态调节模块
    # =================================================================
    if TUNE_PID_MOTORS:
        print("\n" + "="*40)
        print("🛠️ 动态 PID 调节模式")
        print("="*40)

        # 先写入调好的 I 值，再查询验证是否生效
        print("📝 预先写入 TUNED_I_VALUES（含读回验证）...")
        set_i_coefficients(robot, TUNED_I_VALUES)
        print("✅ 写入完成，接下来查询各关节当前值（I 应已变为设定值）\n")

        # 根据 tables.py 确认的寄存器真名
        pid_registers = ["P_Coefficient", "I_Coefficient", "D_Coefficient", "Minimum_Startup_Force"]

        for m_name in TUNE_PID_MOTORS:
            if m_name not in motor_names:
                print(f"⚠️ 找不到电机: {m_name}，跳过。")
                continue
                
            print(f"\n👉 正在查询 [{m_name}] 的 PID 值...")
            try:
                p_val = robot.bus.read(pid_registers[0], m_name)
                i_val = robot.bus.read(pid_registers[1], m_name)
                d_val = robot.bus.read(pid_registers[2], m_name)
                min_force_val = robot.bus.read(pid_registers[3], m_name)
                if isinstance(p_val, list): p_val = p_val[0]
                if isinstance(i_val, list): i_val = i_val[0]
                if isinstance(d_val, list): d_val = d_val[0]
                if isinstance(min_force_val, list): min_force_val = min_force_val[0]

                print(f"   当前值 -> P: {p_val}, I: {i_val}, D: {d_val}, 最小启动力: {min_force_val}")
                
                new_p = input(f"   请输入新的 P 值 (直接回车保持不变): ").strip()
                if new_p: robot.bus.write(pid_registers[0], m_name, int(new_p))
                
                new_i = input(f"   请输入新的 I 值 (直接回车保持不变): ").strip()
                if new_i: robot.bus.write(pid_registers[1], m_name, int(new_i))
                
                new_d = input(f"   请输入新的 D 值 (直接回车保持不变): ").strip()
                if new_d: robot.bus.write(pid_registers[2], m_name, int(new_d))
                
                new_min_force = input(f"   请输入新的最小启动力 (直接回车保持不变): ").strip()
                if new_min_force: robot.bus.write(pid_registers[3], m_name, int(new_min_force))

                if new_p or new_i or new_d or new_min_force:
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
            set_i_coefficients(robot, TUNED_I_VALUES)
            obs = robot.get_observation()
            start_q = np.array([obs[f"{n}.pos"] for n in motor_names])
            steps = 100
            for i in range(steps):
                t = (i + 1) / steps
                interp_q = start_q + t * (init_q - start_q)
                robot.send_action({f"{n}.pos": float(interp_q[j]) for j, n in enumerate(motor_names)})
                time.sleep(0.02)
            time.sleep(0.4)
            clear_i_coefficients(robot, TUNED_I_VALUES)
            time.sleep(0.6)  # 等抖动平息后再拍照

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
            print(f"🎯 视觉算出目标物理坐标 (Robot Base): X={target_xyz[0]*1000:.1f}mm, Y={target_xyz[1]*1000:.1f}mm")
            
            hover_xyz = target_xyz.copy()
            hover_xyz[2] += Z_HOVER_OFFSET
            
            # 👉 🌟 在执行前打印完整的理论目标坐标 (含悬停高度)
            print(f"🎯 理论指令坐标 (悬停点): X={hover_xyz[0]*1000:.1f}mm, Y={hover_xyz[1]*1000:.1f}mm, Z={hover_xyz[2]*1000:.1f}mm")
            
            set_i_coefficients(robot, TUNED_I_VALUES)
            print("🦾 采用 Pinocchio 笛卡尔直线插补前往目标...")
            try:
                move_to_xyz(robot=robot, kinematics=kinematics, motor_names=motor_names, target_xyz=tuple(hover_xyz), speed=0.08)
            except RuntimeError as e:
                print(f"💥 轨迹中断: {e}")
                clear_i_coefficients(robot, TUNED_I_VALUES)
                continue

            # =================================================================
            # 🌟 新增：IK / FK 精度验证模块
            # =================================================================
            time.sleep(0.4)  # 等 I 消除剩余落位误差
            clear_i_coefficients(robot, TUNED_I_VALUES)
            time.sleep(0.4)  # 等抖动平息后再读 FK
            
            # 获取执行完指令后的真实关节角度
            final_obs = robot.get_observation()
            final_q = np.array([final_obs[f"{n}.pos"] for n in motor_names])
            
            # 调用 FK 计算真实的末端 3D 坐标
            T_actual_ee = kinematics.forward_kinematics(final_q)
            actual_xyz = T_actual_ee[:3, 3]
            
            # 打印真实坐标
            print(f"🤖 实际到达坐标 (FK反馈):  X={actual_xyz[0]*1000:.1f}mm, Y={actual_xyz[1]*1000:.1f}mm, Z={actual_xyz[2]*1000:.1f}mm")
            
            # 计算误差 (单位：毫米)
            error_xyz = (actual_xyz - hover_xyz) * 1000
            error_dist = np.linalg.norm(error_xyz)
            
            print(f"📐 各轴物理执行误差: dX={error_xyz[0]:.2f}mm, dY={error_xyz[1]:.2f}mm, dZ={error_xyz[2]:.2f}mm")
            print(f"📏 总空间距离误差:   {error_dist:.2f}mm")

            # 读回当前 PID 值，确认没有被覆盖
            print("\n🔍 当前各关节 PID 值验证：")
            for m_name in TUNED_I_VALUES:
                try:
                    p = robot.bus.read("P_Coefficient", m_name)
                    i = robot.bus.read("I_Coefficient", m_name)
                    d = robot.bus.read("D_Coefficient", m_name)
                    if isinstance(p, list): p = p[0]
                    if isinstance(i, list): i = i[0]
                    if isinstance(d, list): d = d[0]
                    print(f"   [{m_name}]  P={p}, I={i}, D={d}")
                except Exception as e:
                    print(f"   [{m_name}] 读取失败: {e}")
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