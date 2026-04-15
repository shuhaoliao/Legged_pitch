import matplotlib.pyplot as plt

def plot_velocity_tracking(go2arm: Go2Arm, env_id=0):
    steps = list(range(len(go2arm.vx_cmd_record[env_id])))

    plt.figure(figsize=(12, 8))

    # vx
    plt.subplot(3, 1, 1)
    plt.plot(steps, go2arm.vx_cmd_record[env_id], label="vx_cmd")
    plt.plot(steps, go2arm.vx_real_record[env_id], label="vx_real")
    plt.ylabel("vx (m/s)")
    plt.legend()
    plt.grid()

    # vy
    plt.subplot(3, 1, 2)
    plt.plot(steps, go2arm.vy_cmd_record[env_id], label="vy_cmd")
    plt.plot(steps, go2arm.vy_real_record[env_id], label="vy_real")
    plt.ylabel("vy (m/s)")
    plt.legend()
    plt.grid()

    # yaw rate
    plt.subplot(3, 1, 3)
    plt.plot(steps, go2arm.yaw_cmd_record[env_id], label="yaw_cmd")
    plt.plot(steps, go2arm.yaw_real_record[env_id], label="yaw_real")
    plt.ylabel("yaw rate (rad/s)")
    plt.xlabel("steps")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig("velocity_tracking.png")  # ✅ 保存图片文件
    plt.show()  # 可留可不留
