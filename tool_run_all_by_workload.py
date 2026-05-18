import argparse
import os
import subprocess
import sys

from _00_gem5_adapter import BENCHMARK_MAP


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run tool_run_all.sh sequentially for each workload in "
            "_00_gem5_adapter.BENCHMARK_MAP."
        ),
        epilog=(
            "Example:\n"
            "  python tool_run_all_by_workload.py "
            "--workers 20 --init-samples 30 --iterations 20 --batch-size 20\n"
            "  python tool_run_all_by_workload.py --workloads atax bicg --shell wsl"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--init-samples", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument(
        "--shell",
        default="bash",
        help="Shell executable to run the script, e.g. bash or wsl.",
    )
    parser.add_argument(
        "--script",
        default="tool_run_all.sh",
        help="Path to tool_run_all.sh (relative to this script).",
    )
    parser.add_argument(
        "--workloads",
        nargs="*",
        default=None,
        help="Optional workload list to run instead of all.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(script_dir, args.script)

    if not os.path.exists(script_path):
        print(f"Error: script not found: {script_path}")
        return 1

    if args.workloads:
        workloads = args.workloads
    else:
        workloads = list(BENCHMARK_MAP.keys())

    total = len(workloads)
    for idx, workload in enumerate(workloads, 1):
        print(f"[{idx}/{total}] workload={workload}")
        cmd = [
            args.shell,
            script_path,
            workload,
            str(args.workers),
            str(args.init_samples),
            str(args.iterations),
            str(args.batch_size),
        ]
        try:
            subprocess.run(cmd, cwd=script_dir, check=True)
        except subprocess.CalledProcessError as exc:
            print(
                "Error: tool_run_all.sh failed for "
                f"{workload} (exit code {exc.returncode})"
            )
            return exc.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
