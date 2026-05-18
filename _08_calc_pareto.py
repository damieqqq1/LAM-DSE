import argparse
import json
import os
import tempfile
import time

import pandas as pd

import _01_initialize as config_source
from tool_pareto_utils import calPHV, paretoFront


def _to_builtin(value, default=None):
    if pd.isna(value):
        return default
    if hasattr(value, "item"):
        value = value.item()
    return value


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"run", "CPI", "Power(W)"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    total_before_clean = len(df)
    cleaned = df.copy()
    cleaned["run"] = cleaned["run"].astype(str).str.strip()
    cleaned["CPI"] = pd.to_numeric(cleaned["CPI"], errors="coerce")
    cleaned["Power(W)"] = pd.to_numeric(cleaned["Power(W)"], errors="coerce")

    valid_run_mask = cleaned["run"].str.match(r"^run_\d+$", na=False)
    dropped_invalid_run = int((~valid_run_mask).sum())
    if dropped_invalid_run > 0:
        print(f"⚠️ [Pareto Calc] Dropped {dropped_invalid_run} rows with invalid run format.")
    cleaned = cleaned[valid_run_mask]

    before_dropna = len(cleaned)
    cleaned = cleaned.dropna(subset=["CPI", "Power(W)"]).copy()
    dropped_invalid_metrics = before_dropna - len(cleaned)
    if dropped_invalid_metrics > 0:
        print(f"⚠️ [Pareto Calc] Dropped {dropped_invalid_metrics} rows with NaN/invalid CPI or Power.")

    if cleaned.empty:
        raise ValueError("No valid rows left after cleaning.")

    print(f"✅ [Pareto Calc] Valid rows for Pareto analysis: {len(cleaned)} / {total_before_clean}")
    return cleaned


def _extract_details(df: pd.DataFrame, run_ids, sort_by_cpi=False):
    details = []
    ordered_keys = config_source.get_ordered_keys()

    for rid in run_ids:
        row = df[df["run"] == rid]
        if row.empty:
            continue

        row = row.iloc[0]
        item = {"run_id": rid}

        for key in ordered_keys:
            if key == "pipelineWidth":
                if "fetchWidth" in row.index and pd.notna(row["fetchWidth"]):
                    value = row["fetchWidth"]
                else:
                    value = row.get("pipelineWidth", 0)
            else:
                value = row.get(key, None)
            item[key] = _to_builtin(value)

        cpi_val = _to_builtin(row.get("CPI", None))
        power_val = _to_builtin(row.get("Power(W)", None))
        if cpi_val is None or power_val is None:
            continue

        item["Result"] = {
            "CPI": round(float(cpi_val), 4),
            "Power": round(float(power_val), 4),
        }
        details.append(item)

    if sort_by_cpi and details:
        details.sort(key=lambda x: x["Result"]["CPI"])

    return details


def _save_json_atomically(path: str, data: dict, base_dir: str):
    tmp_path = None
    try:
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix="evolution_context_",
            suffix=".json.tmp",
            dir=base_dir,
        )
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Calculate Pareto Metrics")
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--stage", type=str, required=True, help="Current stage (e.g., 'Init', 'Iter_1')")
    parser.add_argument("--elapsed_time", type=float, default=0.0, help="Time spent in this stage (seconds)")
    parser.add_argument("--experiment_tag", type=str, default="Mixed_II", help="Experiment directory tag")
    parser.add_argument("--new_run_start_id", type=int, default=-1, help="The start ID of the new batch")

    args = parser.parse_args()

    workload = args.workload
    tag = args.experiment_tag
    base_dir = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{workload}/{tag}"
    metrics_csv = os.path.join(base_dir, "metrics_summary.csv")
    config_csv = os.path.join(base_dir, "config_summary.csv")
    log_file = os.path.join(base_dir, "pareto_history.csv")
    evolution_json_path = os.path.join(base_dir, "evolution_context.json")

    if not os.path.exists(metrics_csv):
        print(f"❌ [Pareto Calc] Cannot find metrics file: {metrics_csv}")
        return

    try:
        df_metrics = pd.read_csv(metrics_csv)
        if os.path.exists(config_csv):
            df_config = pd.read_csv(config_csv)
            df = pd.merge(df_metrics, df_config, on="run", how="inner")
        else:
            print(f"⚠️ [Pareto Calc] Cannot find config file: {config_csv}; details may be incomplete.")
            df = df_metrics

        df = _clean_dataframe(df)
    except Exception as e:
        print(f"❌ [Pareto Calc] Failed to load/clean data: {e}")
        return

    points = df[["CPI", "Power(W)"]].values.tolist()
    params = df["run"].tolist()

    p_points, p_params = paretoFront(points, params)
    pareto_set = set(p_params)

    new_start_id = args.new_run_start_id
    old_kept_ids = []
    old_removed_ids = []
    new_kept_ids = []
    new_removed_ids = []

    if new_start_id >= 0:
        for _, row in df.iterrows():
            run_str = row["run"]
            try:
                run_id = int(str(run_str).split("_")[-1])
            except Exception:
                continue

            is_new_sample = run_id >= new_start_id
            is_pareto = run_str in pareto_set

            if is_new_sample:
                if is_pareto:
                    new_kept_ids.append(run_str)
                else:
                    new_removed_ids.append(run_str)
            else:
                if is_pareto:
                    old_kept_ids.append(run_str)
                else:
                    old_removed_ids.append(run_str)

    data_old_kept = _extract_details(df, old_kept_ids, sort_by_cpi=True)
    data_old_removed = _extract_details(df, old_removed_ids)
    data_new_kept = _extract_details(df, new_kept_ids, sort_by_cpi=True)
    data_new_removed = _extract_details(df, new_removed_ids)

    evolution_data = {
        "stage": args.stage,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "summary": {
            "old_kept_count": len(old_kept_ids),
            "old_removed_count": len(old_removed_ids),
            "new_kept_count": len(new_kept_ids),
            "new_removed_count": len(new_removed_ids),
        },
        "details": {
            "old_kept": data_old_kept,
            "old_removed": data_old_removed,
            "new_kept": data_new_kept,
            "new_removed": data_new_removed,
        },
    }

    if new_start_id >= 0:
        try:
            _save_json_atomically(evolution_json_path, evolution_data, base_dir)
            print(f"✅ [Context] Evolution context saved to: {evolution_json_path}")
        except Exception as e:
            print(f"❌ [Context] Failed to save evolution JSON: {e}")

    ref_point = (8.0, 4.0)
    phv = calPHV(p_points, ref_point)

    print("=" * 60)
    print(f"📊 [{args.stage}] Statistics")
    print(f"⏱️  Elapsed time: {args.elapsed_time:.2f} s")
    print(f"📦 Hypervolume: {phv:.6f}")
    print("-" * 30)
    print(f"📈 Pareto frontier size: {len(p_params)}")

    if new_start_id >= 0:
        print("\n🔍 [Domination Analysis]")
        print(f"   ✅ [Old Kept] {len(old_kept_ids)}")
        print(f"   ❌ [Old Rmv ] {len(old_removed_ids)}")
        print(f"   🌟 [New Kept] {len(new_kept_ids)}")
        print(f"   🗑️ [New Rmv ] {len(new_removed_ids)}")
        if len(new_kept_ids) > 0:
            print(f"       -> IDs: {', '.join(new_kept_ids[:5])} ...")

    print("=" * 60)

    write_header = not os.path.exists(log_file)
    with open(log_file, "a", encoding="utf-8") as f:
        if write_header:
            f.write("stage,timestamp,elapsed_time,total_samples,pareto_count,phv,old_kept,old_rmv,new_kept,new_rmv\n")

        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        n_ok = len(old_kept_ids) if new_start_id >= 0 else 0
        n_or = len(old_removed_ids) if new_start_id >= 0 else 0
        n_nk = len(new_kept_ids) if new_start_id >= 0 else 0
        n_nr = len(new_removed_ids) if new_start_id >= 0 else 0

        f.write(
            f"{args.stage},{current_time},{args.elapsed_time},{len(df)},{len(p_params)},{phv},{n_ok},{n_or},{n_nk},{n_nr}\n"
        )

    print(f"✅ Pareto history appended to {log_file}")


if __name__ == "__main__":
    main()
