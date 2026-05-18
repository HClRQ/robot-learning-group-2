from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

def main():
    print("🦾 正在连接机械臂...")
    robot = SO100Follower(SO100FollowerConfig(port="/dev/ttyACM0", id="final_group2_follower_arm"))
    
    try:
        robot.connect()
        motor_names = list(robot.bus.motors.keys())
        
        print("\n✅ 成功获取！这台机械臂注册的 6 个电机标准名称为：")
        print("="*40)
        for name in motor_names:
            print(f" - '{name}'")
        print("="*40)
        print("💡 请将你想调节的名称原封不动地复制到 TUNE_PID_MOTORS 列表中。")
        
    except Exception as e:
        print(f"❌ 连接失败: {e}")
    finally:
        robot.disconnect()

if __name__ == "__main__":
    main()