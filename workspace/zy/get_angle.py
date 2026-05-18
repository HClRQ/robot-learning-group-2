import time
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

def main():
    print("🦾 正在连接机械臂...")
    
    # 使用你刚才测试无误的 SO101 配置
    config = SO101FollowerConfig(port="/dev/ttyACM0", id="final_group2_follower_arm")
    robot = SO101Follower(config)

    try:
        # connect() 时，电机会瞬间通电并锁死在当前你手扶着的位置
        robot.connect()
        print("🔒 关节已锁定！正在读取数据...\n")
        
        # 获取最新的传感器观测值
        obs = robot.get_observation()
        motor_names = list(robot.bus.motors.keys())

        # 格式化输出，方便你直接复制
        print("✅ 读取成功！请将以下内容复制到 test_calibration.py 中：\n")
        print("INIT_JOINT_ANGLES = {")
        for name in motor_names:
            angle = obs[f"{name}.pos"]
            # 格式化对齐，保留一位小数，美观强迫症福音
            print(f'    "{name}.pos": {angle:>6.1f},')
        print("}")

    except Exception as e:
        print(f"\n❌ 读取失败: {e}")
    finally:
        # 断开连接并释放电机扭矩
        robot.disconnect()
        print("\n👋 已断开连接，机械臂扭矩已释放。")

if __name__ == "__main__":
    main()