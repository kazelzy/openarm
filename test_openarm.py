#!/usr/bin/env python3
"""OpenArm test script — exercises the arm via openarm_driver.

Usage:
    conda activate openarm
    python test_openarm.py [--side right|left] [--mode monitor|move|zero]

Modes:
    monitor  — read and print joint positions/velocities continuously (default)
    move     — move the arm to the start position
    zero     — return all joints to zero position
"""

import argparse
import signal
import sys
import time

import numpy as np
import openarm_driver


def create_driver(side: str) -> openarm_driver.SingleArmDriver:
    name = f"{side}_arm"
    config = openarm_driver.Config()
    print(f"[INFO] Creating driver for {name} on {config.get_can_interface(name)}")
    print(f"[INFO] Motor types: {config.get_motor_types()}")
    print(f"[INFO] Send IDs:    {config.get_send_ids()}")
    print(f"[INFO] Recv IDs:    {config.get_recv_ids()}")
    return openarm_driver.SingleArmDriver(name, config)


def monitor(arm: openarm_driver.SingleArmDriver, duration: float = 10.0):
    """Continuously read and print joint state."""
    print(f"[MONITOR] Reading joint state for {duration}s — Ctrl+C to stop")
    t0 = time.time()
    try:
        while time.time() - t0 < duration:
            pos = np.array(arm.fetch_position(refresh=True), dtype=np.float32)
            state = arm.fetch_state(refresh=True)
            qpos = np.array(state["qpos"], dtype=np.float32)
            qvel = np.array(state["qvel"], dtype=np.float32)
            qtorque = np.array(state["qtorque"], dtype=np.float32)
            print(
                f"  pos: {np.array2string(pos, precision=3, suppress_small=True)}  "
                f"vel: {np.array2string(qvel, precision=3, suppress_small=True)}  "
                f"tau: {np.array2string(qtorque, precision=3, suppress_small=True)}"
            )
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    print("[MONITOR] Done.")


def move_to_start(arm: openarm_driver.SingleArmDriver):
    """Smoothly move the arm to the configured start position."""
    print("[MOVE] Moving to start position...")
    arm.move_to_start_position()
    print("[MOVE] Reached start position.")


def move_to_zero(arm: openarm_driver.SingleArmDriver):
    """Send zero position to all joints."""
    print("[ZERO] Sending zero position to all joints...")
    zeros = np.zeros(8, dtype=np.float32)
    arm.send_position(zeros)
    time.sleep(2.0)
    pos = np.array(arm.fetch_position(refresh=True), dtype=np.float32)
    print(f"[ZERO] Current position: {np.array2string(pos, precision=3, suppress_small=True)}")


def main():
    parser = argparse.ArgumentParser(description="OpenArm test script")
    parser.add_argument(
        "--side",
        choices=["right", "left"],
        default="right",
        help="Which arm to control (default: right)",
    )
    parser.add_argument(
        "--mode",
        choices=["monitor", "move", "zero"],
        default="monitor",
        help="Test mode (default: monitor)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Monitor duration in seconds (default: 10)",
    )
    args = parser.parse_args()

    arm = create_driver(args.side)

    # Graceful shutdown on Ctrl+C
    def shutdown(signum, frame):
        print("\n[SHUTDOWN] Stopping arm...")
        arm.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)

    print(f"[START] Starting {args.side} arm...")
    arm.start()
    print("[START] Arm started successfully.")

    if args.mode == "monitor":
        monitor(arm, args.duration)
    elif args.mode == "move":
        move_to_start(arm)
    elif args.mode == "zero":
        move_to_zero(arm)

    print("[STOP] Stopping arm...")
    arm.stop()
    print("[STOP] Done.")


if __name__ == "__main__":
    main()
