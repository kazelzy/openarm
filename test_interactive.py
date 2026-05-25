#!/usr/bin/env python3
"""OpenArm interactive test — keypress = one small step.

Controls:
    1-8       Select joint (1=shoulder1, ..., 8=gripper)
    +/=       Move selected joint +0.05 rad (~3°)
    -/_       Move selected joint -0.05 rad (~3°)
    r         Read current position (no movement)
    q         Quit and disable motors

Safety: every movement is exactly 0.05 rad. No automatic sequences.
"""

import select
import sys
import termios
import tty

import numpy as np
import openarm_can as oa

STEP = 0.05  # rad per keypress (~3 degrees)

JOINT_NAMES = [
    "Shoulder1", "Shoulder2", "Elbow1", "Elbow2",
    "Wrist1", "Wrist2", "Wrist3", "Gripper",
]

MOTOR_TYPES = [
    oa.MotorType.DM8009, oa.MotorType.DM8009,
    oa.MotorType.DM4340, oa.MotorType.DM4340,
    oa.MotorType.DM4310, oa.MotorType.DM4310,
    oa.MotorType.DM4310, oa.MotorType.DM3507,
]
SEND_IDS = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]
RECV_IDS = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18]

# Gripper is motor 8 in the arm motor list (DM3507, ID=8/0x18)
# No separate gripper init — all 8 motors are arm motors.
NUM_MOTORS = 8

# Default KPs/KDs for MIT control
KP = [70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0, 10.0]
KD = [2.75, 2.5, 2.0, 2.0, 0.7, 0.6, 0.5, 0.2]


def read_positions(arm):
    arm.refresh_all()
    arm.recv_all(500)
    positions = []
    for m in arm.get_arm().get_motors():
        positions.append(m.get_position())
    return np.array(positions, dtype=np.float32)


def print_positions(positions, selected):
    print("  Joint  | Position (rad) | Position (deg)")
    print("  -------+----------------+---------------")
    for i, (name, pos) in enumerate(zip(JOINT_NAMES, positions)):
        marker = ">>" if i == selected else "  "
        print(f"  {marker} {i+1} {name:10s} | {pos:+8.4f}      | {np.degrees(pos):+7.2f}°")


def send_mit(arm, target_positions):
    params = []
    for i in range(NUM_MOTORS):
        params.append(oa.MITParam(KP[i], KD[i], target_positions[i], 0, 0))
    arm.get_arm().mit_control_all(params)
    arm.recv_all(500)


def main():
    interface = sys.argv[1] if len(sys.argv) > 1 else "can0"
    side = "right" if interface == "can0" else "left"
    print(f"=== OpenArm Interactive Test ({side}, {interface}) ===")
    print("Initializing...")

    arm = oa.OpenArm(interface, True)
    arm.init_arm_motors(MOTOR_TYPES, SEND_IDS, RECV_IDS)
    # Gripper is motor 8 in the arm list — no separate init needed

    # Enable motors
    arm.set_callback_mode_all(oa.CallbackMode.IGNORE)
    arm.enable_all()
    arm.recv_all(2000)
    print("Motors enabled.")

    # Switch to STATE mode for control
    arm.set_callback_mode_all(oa.CallbackMode.STATE)

    # Read initial position
    current_pos = read_positions(arm)
    selected = 0

    print()
    print_positions(current_pos, selected)
    print()
    print("Keys: 1-8=select joint  +/-=move  r=read  q=quit")

    old_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        while True:
            if select.select([sys.stdin], [], [], 0.1)[0]:
                ch = sys.stdin.read(1)

                if ch in "12345678":
                    selected = int(ch) - 1
                    print(f"\n  Selected: {selected+1} {JOINT_NAMES[selected]}")
                    print_positions(current_pos, selected)

                elif ch in ("+", "="):
                    current_pos = read_positions(arm)
                    target = current_pos.copy()
                    target[selected] += STEP
                    print(f"\n  Moving joint {selected+1} {JOINT_NAMES[selected]} +{STEP} rad")
                    send_mit(arm, target)
                    current_pos = read_positions(arm)
                    print_positions(current_pos, selected)

                elif ch in ("-", "_"):
                    current_pos = read_positions(arm)
                    target = current_pos.copy()
                    target[selected] -= STEP
                    print(f"\n  Moving joint {selected+1} {JOINT_NAMES[selected]} -{STEP} rad")
                    send_mit(arm, target)
                    current_pos = read_positions(arm)
                    print_positions(current_pos, selected)

                elif ch == "r":
                    current_pos = read_positions(arm)
                    print("\n  [Read position]")
                    print_positions(current_pos, selected)

                elif ch == "q":
                    print("\n  Quitting...")
                    break

    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        arm.set_callback_mode_all(oa.CallbackMode.IGNORE)
        arm.disable_all()
        arm.recv_all(1000)
        print("Motors disabled. Bye.")


if __name__ == "__main__":
    main()
