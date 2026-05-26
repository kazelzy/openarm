#!/usr/bin/env python3
"""Replay predicted actions on real OpenArms robot — step by step with keyboard control.

Reads .npz file from eval_inference.py output. Each keypress executes one action step.

Controls:
    Space     Execute next step (move robot to next predicted position)
    b         Go back one step
    g         Go to GT position of current step (for comparison)
    0         Go to GT position of step 0 (home/start)
    r         Read current robot positions
    p         Print current step info without moving
    q         Quit and disable motors

Usage:
    conda activate openarm
    python replay_trajectory.py /path/to/ep30_steps_49500.npz
    python replay_trajectory.py /path/to/ep30_steps_49500.npz --dry_run   # no robot, just print
    python replay_trajectory.py /path/to/ep30_steps_49500.npz --use_gt     # replay GT actions
"""

import argparse
import os
import select
import sys
import termios
import tty

import numpy as np

# ---------------------------------------------------------------------------
# Robot configuration (from test_interactive.py)
# ---------------------------------------------------------------------------

MOTOR_TYPES = None  # Set after import

SEND_IDS = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]
RECV_IDS = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18]

KP = [70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0, 10.0]
KD = [2.75, 2.5, 2.0, 2.0, 0.7, 0.6, 0.5, 0.2]

DEG2RAD = np.pi / 180.0

JOINT_NAMES = [
    "R_j1", "R_j2", "R_j3", "R_j4", "R_j5", "R_j6", "R_j7", "R_grip",
    "L_j1", "L_j2", "L_j3", "L_j4", "L_j5", "L_j6", "L_j7", "L_grip",
]


# ---------------------------------------------------------------------------
# Robot control
# ---------------------------------------------------------------------------

class RobotArm:
    """Wrapper for a single OpenArm arm (8 motors) via openarm_can."""

    def __init__(self, interface: str, label: str):
        self.interface = interface
        self.label = label
        self.arm = None

    def connect(self):
        import openarm_can as oa
        motor_types = [
            oa.MotorType.DM8009, oa.MotorType.DM8009,
            oa.MotorType.DM4340, oa.MotorType.DM4340,
            oa.MotorType.DM4310, oa.MotorType.DM4310,
            oa.MotorType.DM4310, oa.MotorType.DM3507,
        ]
        self.arm = oa.OpenArm(self.interface, True)
        self.arm.init_arm_motors(motor_types, SEND_IDS, RECV_IDS)
        self.arm.set_callback_mode_all(oa.CallbackMode.IGNORE)
        self.arm.enable_all()
        self.arm.recv_all(2000)
        self.arm.set_callback_mode_all(oa.CallbackMode.STATE)
        print(f"[{self.label}] Connected on {self.interface}, motors enabled.")

    def read_positions(self):
        self.arm.refresh_all()
        self.arm.recv_all(500)
        return np.array([m.get_position() for m in self.arm.get_arm().get_motors()],
                        dtype=np.float32)

    def send_positions(self, positions_rad):
        """Send 8 joint positions (radians) via MIT control."""
        import openarm_can as oa
        params = [oa.MITParam(KP[i], KD[i], positions_rad[i], 0, 0) for i in range(8)]
        self.arm.get_arm().mit_control_all(params)
        self.arm.recv_all(500)

    def disconnect(self):
        self.arm.set_callback_mode_all(oa.CallbackMode.IGNORE)
        self.arm.disable_all()
        self.arm.recv_all(1000)
        print(f"[{self.label}] Motors disabled.")


def print_positions(label, positions_rad):
    """Print joint positions in both rad and deg."""
    degs = np.degrees(positions_rad)
    parts = [f"{d:+7.2f}°" for d in degs]
    print(f"  [{label}] " + "  ".join(parts))


def print_step_info(step_idx, total_steps, action_deg, state_deg):
    """Print current step details."""
    print(f"\n--- Step {step_idx}/{total_steps-1} ---")
    print(f"  Target (deg): {np.array2string(action_deg, precision=2, suppress_small=True)}")
    print(f"  GT state(deg): {np.array2string(state_deg, precision=2, suppress_small=True)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Replay predicted actions on real OpenArms")
    parser.add_argument("npz_path", type=str, help="Path to .npz file from eval_inference.py")
    parser.add_argument("--right_if", type=str, default="can0", help="CAN interface for right arm")
    parser.add_argument("--left_if", type=str, default="can1", help="CAN interface for left arm")
    parser.add_argument("--start_step", type=int, default=0, help="Start from this step")
    parser.add_argument("--step_size", type=int, default=1, help="Steps per keypress (default 1)")
    parser.add_argument("--delay_ms", type=int, default=100, help="Delay after each send (ms)")
    parser.add_argument("--dry_run", action="store_true", help="Print only, no robot movement")
    parser.add_argument("--use_gt", action="store_true", help="Replay GT actions instead of predictions")
    args = parser.parse_args()

    # Load data
    data = np.load(args.npz_path, allow_pickle=True)
    pred_actions = data["pred_actions"]   # (N, 16) degrees
    gt_actions = data["gt_actions"]        # (N, 16) degrees
    gt_states = data["gt_states"]           # (N, 16) degrees
    timestamps = data["timestamps"]         # (N,)
    total_steps = len(pred_actions)
    print(f"[INFO] Loaded {args.npz_path}")
    print(f"[INFO] Total steps: {total_steps} ({total_steps/30:.1f}s)")
    print(f"[INFO] Action source: {'GT' if args.use_gt else 'Prediction'}")

    actions = gt_actions if args.use_gt else pred_actions

    # Connect to robot
    right_arm = None
    left_arm = None
    if not args.dry_run:
        right_arm = RobotArm(args.right_if, "RIGHT")
        left_arm = RobotArm(args.left_if, "LEFT")
        right_arm.connect()
        left_arm.connect()

    current_step = args.start_step

    print()
    print("=== OpenArms Replay Controller ===")
    print("  Space=next step  b=back  g=GT pos  0=home  r=read  p=print  q=quit")
    print(f"  Step size: {args.step_size}  |  Source: {'GT' if args.use_gt else 'Pred'}")
    print()

    def send_step(step_idx):
        """Send action at step_idx to both arms."""
        if step_idx < 0 or step_idx >= total_steps:
            print(f"  [!] Step {step_idx} out of range [0, {total_steps-1}]")
            return

        action_deg = actions[step_idx]
        state_deg = gt_states[step_idx]
        right_deg = action_deg[:8]
        left_deg = action_deg[8:16]
        right_rad = right_deg * DEG2RAD
        left_rad = left_deg * DEG2RAD

        print(f"\n  >>> Step {step_idx}/{total_steps-1}  t={timestamps[step_idx]:.2f}s")
        print(f"      R target: {np.array2string(right_deg, precision=2, suppress_small=True)} deg")
        print(f"      L target: {np.array2string(left_deg, precision=2, suppress_small=True)} deg")
        print(f"      GT state: R={np.array2string(state_deg[:8], precision=2, suppress_small=True)}")
        print(f"                L={np.array2string(state_deg[8:], precision=2, suppress_small=True)}")

        if args.dry_run:
            print("      [DRY RUN] Not sending to robot.")
            return

        right_arm.send_positions(right_rad)
        left_arm.send_positions(left_rad)

    def read_arms():
        if args.dry_run:
            print("  [DRY RUN] No robot to read.")
            return
        r_pos = right_arm.read_positions()
        l_pos = left_arm.read_positions()
        print_positions("RIGHT", r_pos)
        print_positions("LEFT", l_pos)

    old_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        while True:
            if select.select([sys.stdin], [], [], 0.1)[0]:
                ch = sys.stdin.read(1)

                if ch == " ":
                    send_step(current_step)
                    current_step = min(current_step + args.step_size, total_steps - 1)

                elif ch == "b":
                    current_step = max(current_step - args.step_size, 0)
                    send_step(current_step)

                elif ch == "g":
                    if args.use_gt:
                        print("  Already using GT. Use Space to execute.")
                    else:
                        print(f"  Going to GT position at step {current_step}")
                        gt_deg = gt_actions[current_step]
                        right_rad = gt_deg[:8] * DEG2RAD
                        left_rad = gt_deg[8:] * DEG2RAD
                        if not args.dry_run:
                            right_arm.send_positions(right_rad)
                            left_arm.send_positions(left_rad)

                elif ch == "0":
                    print("  Going to home position (step 0 GT state)")
                    home_deg = gt_states[0]
                    right_rad = home_deg[:8] * DEG2RAD
                    left_rad = home_deg[8:] * DEG2RAD
                    if not args.dry_run:
                        right_arm.send_positions(right_rad)
                        left_arm.send_positions(left_rad)
                    current_step = 0

                elif ch == "r":
                    read_arms()

                elif ch == "p":
                    if current_step < total_steps:
                        action_deg = actions[current_step]
                        state_deg = gt_states[current_step]
                        print_step_info(current_step, total_steps, action_deg, state_deg)
                        if not args.use_gt:
                            diff = pred_actions[current_step] - gt_actions[current_step]
                            print(f"  Pred-GT:  {np.array2string(diff, precision=2, suppress_small=True)} deg")

                elif ch == "q":
                    print("\n  Quitting...")
                    break

    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        if not args.dry_run:
            right_arm.disconnect()
            left_arm.disconnect()
        print("Done.")


if __name__ == "__main__":
    main()
