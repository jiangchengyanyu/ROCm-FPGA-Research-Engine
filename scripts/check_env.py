"""Environment verification script — checks all hardware and software dependencies."""

import subprocess
import sys
import shutil
import os


def run_cmd(cmd: str) -> tuple[int, str]:
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        return result.returncode, result.stdout[:500]
    except Exception as e:
        return -1, str(e)


def check_python() -> bool:
    print(f"  Python {sys.version.split()[0]} — OK")
    return True


def check_rocm() -> bool:
    code, out = run_cmd("rocminfo 2>/dev/null | head -5")
    if code == 0 and out.strip():
        print(f"  ROCm — OK")
        return True
    print("  ROCm — NOT FOUND (GPU may be unavailable)")
    return False


def check_vulkan() -> bool:
    code, out = run_cmd("vulkaninfo 2>/dev/null | grep deviceName")
    if code == 0 and out.strip():
        print(f"  Vulkan — OK: {out.strip()}")
        return True
    print("  Vulkan — NOT FOUND")
    return False


def check_memory() -> None:
    code, out = run_cmd("free -h | grep Mem")
    print(f"  Memory: {out.strip() if out else 'unknown'}")


def check_disk() -> None:
    code, out = run_cmd("df -h . | tail -1")
    print(f"  Disk: {out.strip().split()[-2] if out else 'unknown'} available")


def main() -> None:
    print("=" * 50)
    print("FPGA Knowledge Agent — Environment Check")
    print("=" * 50)
    print("\n[Software]")
    check_python()
    print("\n[GPU/Compute]")
    check_rocm()
    check_vulkan()
    print("\n[Resources]")
    check_memory()
    check_disk()
    print("\n[Done]")


if __name__ == "__main__":
    main()
