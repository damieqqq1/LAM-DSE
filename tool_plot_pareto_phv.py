import argparse
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import pandas as pd

from tool_pareto_utils import paretoFront


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot final Pareto front (CPI vs Power) and PHV-over-time curves."
    )
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--experiment_tag", type=str, default="Mixed_II", help="Experiment directory tag")
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Optional explicit experiment directory. If set, overrides workload/tag path.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="pareto_phv_plot.png",
        help="Output image filename (saved in base_dir if not absolute path).",
    )
    parser.add_argument("--dpi", type=int, default=180, help="Output image DPI")
    return parser.parse_args()


def resolve_base_dir(args):
    if args.base_dir:
        return args.base_dir
    return f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{args.workload}/{args.experiment_tag}"


def load_metrics(metrics_path):
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

    df = pd.read_csv(metrics_path)
    required = {"run", "CPI", "Power(W)"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metrics_summary.csv missing columns: {sorted(missing)}")

    cleaned = df.copy()
    cleaned["run"] = cleaned["run"].astype(str).str.strip()
    cleaned["CPI"] = pd.to_numeric(cleaned["CPI"], errors="coerce")
    cleaned["Power(W)"] = pd.to_numeric(cleaned["Power(W)"], errors="coerce")
    cleaned = cleaned.dropna(subset=["CPI", "Power(W)"])
    cleaned = cleaned[cleaned["run"].str.match(r"^run_\d+$", na=False)]

    if cleaned.empty:
        raise ValueError("No valid rows in metrics_summary.csv after cleaning.")
    return cleaned


def load_history(history_path):
    if not os.path.exists(history_path):
        raise FileNotFoundError(f"Missing history file: {history_path}")

    hist = pd.read_csv(history_path)
    required = {"stage", "timestamp", "phv"}
    missing = required - set(hist.columns)
    if missing:
        raise ValueError(f"pareto_history.csv missing columns: {sorted(missing)}")

    hist = hist.copy()
    hist["phv"] = pd.to_numeric(hist["phv"], errors="coerce")
    hist["timestamp_dt"] = pd.to_datetime(hist["timestamp"], errors="coerce")
    hist = hist.dropna(subset=["phv"])
    if hist.empty:
        raise ValueError("No valid PHV values in pareto_history.csv.")
    return hist


def compute_pareto(metrics_df):
    points = metrics_df[["CPI", "Power(W)"]].values.tolist()
    row_ids = metrics_df.index.tolist()
    _, pareto_row_ids = paretoFront(points, row_ids)

    pareto_df = metrics_df.loc[pareto_row_ids].copy()
    pareto_df = pareto_df.sort_values(by="Power(W)", ascending=True)
    return pareto_df


def build_plot(workload, experiment_tag, metrics_df, pareto_df, hist_df, output_path, dpi):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: final Pareto front scatter (Power on x, CPI on y)
    ax1.scatter(
        metrics_df["Power(W)"],
        metrics_df["CPI"],
        s=30,
        alpha=0.35,
        color="#7f8c8d",
        label="All samples",
    )
    ax1.scatter(
        pareto_df["Power(W)"],
        pareto_df["CPI"],
        s=55,
        color="#e74c3c",
        label="Final Pareto points",
    )
    if len(pareto_df) > 1:
        ax1.plot(
            pareto_df["Power(W)"],
            pareto_df["CPI"],
            color="#c0392b",
            linewidth=1.5,
            alpha=0.9,
        )

    ax1.set_xlabel("Power (W)")
    ax1.set_ylabel("CPI")
    ax1.set_title(f"Final Pareto Front - {workload}")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    # Right panel: PHV over iteration
    has_valid_time = hist_df["timestamp_dt"].notna().any()
    if has_valid_time:
        plot_df = hist_df.sort_values(by="timestamp_dt")
    else:
        plot_df = hist_df.reset_index(drop=True)
    x_vals = range(len(plot_df))
    ax2.set_xlabel("Iteration")

    ax2.plot(
        x_vals,
        plot_df["phv"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        color="#2980b9",
        label="PHV",
    )
    ax2.set_ylabel("PHV")
    ax2.set_title(f"PHV Over Time - {workload}")
    ax2.grid(True, linestyle="--", alpha=0.35)
    max_iter = len(plot_df) - 1
    if max_iter <= 0:
        ax2.set_xlim(-0.5, 0.5)
        ax2.set_xticks([0])
    else:
        ax2.set_xlim(0, max_iter)
    ax2.xaxis.set_major_locator(MultipleLocator(2))
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    ax2.legend()

    fig.suptitle(f"Workload: {workload} | Experiment: {experiment_tag}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    base_dir = resolve_base_dir(args)

    metrics_path = os.path.join(base_dir, "metrics_summary.csv")
    history_path = os.path.join(base_dir, "pareto_history.csv")

    if os.path.isabs(args.output_file):
        output_path = args.output_file
    else:
        output_path = os.path.join(base_dir, args.output_file)

    try:
        metrics_df = load_metrics(metrics_path)
        hist_df = load_history(history_path)
        pareto_df = compute_pareto(metrics_df)
        build_plot(args.workload, args.experiment_tag, metrics_df, pareto_df, hist_df, output_path, args.dpi)
    except Exception as exc:
        print(f"[Plot Error] {exc}")
        return 1

    print(f"[Plot] Saved figure to: {output_path}")
    print(f"[Plot] Total samples: {len(metrics_df)} | Pareto points: {len(pareto_df)}")
    print(f"[Plot] PHV records: {len(hist_df)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
