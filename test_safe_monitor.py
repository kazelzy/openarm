#!/usr/bin/env python3
"""OpenArm safe monitor — read-only, no motor movement.

Uses low-level openarm_can to read positions without calling start/move.
"""

import signal
import sys
import time

import openarm_can as oa


def monitor_safe(interface: str, duration: float = 5.0):
    arm = oa.OpenArm(interface, True)
    motor_types = [
        oa.MotorType.DM8009, oa.MotorType.DM8009,
        oa.MotorType.DM4340, oa.MotorType.DM4340,
        oa.MotorType.DM4310, oa.MotorType.DM4310,
        oa.MotorType.DM4310, oa.MotorType.DM3507,
    ]
    send_ids = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]
    recv_ids = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18]
    arm.init_arm_motors(motor_types, send_ids, recv_ids)
    # Gripper is motor 8 in the arm list — no separate init

    arm.set_callback_mode_all(oa.CallbackMode.STATE)

    print(f"[READ-ONLY] Monitoring {interface} for {duration}s — no movement commands")
    t0 = time.time()
    try:
        while time.time() - t0 < duration:
            arm.refresh_all()
            arm.recv_all(500)
            positions = []
            for m in arm.get_arm().get_motors():
                positions.append(f"{m.get_position():+.3f}")
            print(f"  [{positions[0]}, {positions[1]}, {positions[2]}, {positions[3]}, "
                  f"{positions[4]}, {positions[5]}, {positions[6]}, {positions[7]}]")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    print("[READ-ONLY] Done. No disable sent — use CLI to disable if needed.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--interface", default="can0")
    parser.add_argument("-d", "--duration", type=float, default=5.0)
    args = parser.parse_args()
    monitor_safe(args.interface, args.duration)
