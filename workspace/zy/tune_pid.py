import time
import sys
import os

WORKSPACE_PATH = "/home/robot-learning-group-2/workspace/code-as-policies-yucheng"
if WORKSPACE_PATH not in sys.path:
    sys.path.append(WORKSPACE_PATH)

from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

def main():
    print("🦾 正在连接机械臂...")
    # 连接时会自动调用你修改过的 configure()，注入你固化的 PID 白名单
    config = SO100FollowerConfig(port="/dev/ttyACM0", id="final_group2_follower_arm")
    robot = SO100Follower(config)
    
    try:
        robot.connect()
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        return

    motor_names = list(robot.bus.motors.keys())

    print("\n" + "="*40)
    print("🎯 单关节阶跃响应测试靶场 (极简版)")
    print("="*40)

    # 1. 选择要锁死测试的关节
    for i, name in enumerate(motor_names):
        print(f"[{i+1}] {name}")
    
    try:
        motor_idx = int(input("\n👉 请输入要测试的关节编号 (1-6): ")) - 1
        target_motor = motor_names[motor_idx]
    except (ValueError, IndexError):
        print("❌ 输入无效，退出。")
        robot.disconnect()
        return

    print(f"\n✅ 已锁定关节: 【{target_motor}】")
    
    round_idx = 1
    try:
        while True:
            print(f"\n" + "-"*50)
            print(f"🔄 第 {round_idx} 轮测试")
            
            # 读取当前真实位置
            obs = robot.get_observation()
            current_angle = obs[f"{target_motor}.pos"]
            print(f"📍 当前物理角度: {current_angle:.2f}°")
            
            # 输入目标角度
            target_str = input("🎯 请输入目标角度 (直接回车退出程序): ").strip()
            if not target_str:
                break
            target_angle = float(target_str)

            print(f"🚀 发送指令: 移动至 {target_angle:.2f}° ...")
            
            # 构造指令：保持其他关节在原地不动，只改变目标关节
            action_dict = {f"{n}.pos": float(obs[f"{n}.pos"]) for n in motor_names}
            action_dict[f"{target_motor}.pos"] = target_angle
            
            # 执行移动
            robot.send_action(action_dict)
            
            # 等待机械臂移动到位并度过可能的震荡期
            time.sleep(1.5) 
            
            # 结算真实误差
            final_obs = robot.get_observation()
            actual_angle = final_obs[f"{target_motor}.pos"]
            
            error = actual_angle - target_angle
            
            print("\n📊 结果分析:")
            print(f"  期望目标: {target_angle:.2f}°")
            print(f"  实际到达: {actual_angle:.2f}°")
            print(f"  📐 稳态误差: {error:+.2f}°")
            
            if abs(error) < 0.5:
                print("  ✅ 精度极高！底层 PID 控制极其完美。")
            elif abs(error) > 2.0:
                print("  ❌ 稳态误差偏大，说明底层的 I 值或重力补偿可能还不够。")
                
            round_idx += 1

    except KeyboardInterrupt:
        print("\n🛑 用户中止程序。")
    except Exception as e:
        print(f"\n💥 发生错误: {e}")
    finally:
        robot.disconnect()
        print("已安全断开连接。")

if __name__ == "__main__":
    main()