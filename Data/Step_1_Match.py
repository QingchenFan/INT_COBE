import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import milp, Bounds, LinearConstraint
from pathlib import Path

MDDpath = "/Volumes/QC/INT/INT_BN246_HC135BP_MDD135BP_DZ_COBE/MDD_INT20_agesex_FD_sourceData.csv"
HCpath = "/Volumes/QC/INT/INT_BN246_HC135BP_MDD135BP_DZ_COBE/HC_INT20_agesex_FD.csv"
output_dir = Path("/Volumes/QC/INT/INT_BN246_HC135BP_MDD135BP_DZ_COBE/Maximum_balance")
balanced_filename = "MDD_INT20_agesex_FD_balanced.csv"
dropped_filename = "MDD_dropped_subjects.csv"
smd_filename = "SMD_results.csv"
stats_filename = "Group_comparison.csv"
smd_threshold = 0.1

def balance_groups(mdd_path, hc_path, output_dir, balanced_filename, dropped_filename, smd_filename, stats_filename, smd_threshold=0.1):
    mdd = pd.read_csv(mdd_path)
    hc = pd.read_csv(hc_path)
    features = ["age", "sex", "mean_fd"]
    print(f"【初始状态】MDD: {len(mdd)}, HC: {len(hc)}")

    if not 1e-5 < smd_threshold < 1:
        raise ValueError("SMD 阈值设置不合理")
    for df in [mdd, hc]:
        if len(df) < 2:
            raise ValueError("每组至少需要两名被试")
        if df[features + ["subID"]].isna().any().any():
            raise ValueError("存在缺失值")
        if df["subID"].duplicated().any():
            raise ValueError("存在重复被试 ID")
        if not df["sex"].isin([1, 2]).all():
            raise ValueError("性别编码必须为 1 或 2")

    X_mdd = mdd[features].to_numpy(dtype=float, copy=True)
    X_hc = hc[features].to_numpy(dtype=float, copy=True)
    if not np.isfinite(X_mdd).all() or not np.isfinite(X_hc).all():
        raise ValueError("协变量存在无穷值")
    X_mdd[:, 1] = (X_mdd[:, 1] == 1)
    X_hc[:, 1] = (X_hc[:, 1] == 1)

    pooled_sd = np.sqrt((X_mdd.var(axis=0, ddof=1) + X_hc.var(axis=0, ddof=1)) / 2)
    p_mdd = X_mdd[:, 1].mean()
    p_hc = X_hc[:, 1].mean()
    pooled_sd[1] = np.sqrt((p_mdd * (1 - p_mdd) + p_hc * (1 - p_hc)) / 2)
    if np.any(pooled_sd <= 0) or not np.isfinite(pooled_sd).all():
        raise ValueError("协变量标准差异常")

    D = (X_mdd - X_hc.mean(axis=0)) / pooled_sd
    smd_before = D.mean(axis=0)

    n = len(mdd)
    tol = smd_threshold - 1e-5
    A = np.vstack([(D - tol).T, (-D - tol).T])
    constraints = [LinearConstraint(A, -np.inf, 0), LinearConstraint(np.ones((1, n)), 2, np.inf)]

    result = milp(c=-np.ones(n), integrality=np.ones(n), bounds=Bounds(np.zeros(n), np.ones(n)), constraints=constraints, options={"mip_rel_gap": 0.0})
    if not result.success:
        raise RuntimeError(f"优化失败：{result.message}")

    keep_mask = result.x > 0.5
    mdd_balanced = mdd.loc[keep_mask].copy()
    mdd_dropped = mdd.loc[~keep_mask].copy()
    smd_after = D[keep_mask].mean(axis=0)
    if not np.all(np.abs(smd_after) < smd_threshold):
        raise RuntimeError("筛选结果未满足 SMD 约束")

    print("\n========== 样本筛选结果 ==========")
    print(f"HC 保留人数: {len(hc)}")
    print(f"MDD 原始人数: {len(mdd)}")
    print(f"MDD 保留人数: {len(mdd_balanced)}")
    print(f"MDD 剔除人数: {len(mdd_dropped)}")
    print(f"MDD 保留率: {len(mdd_balanced) / len(mdd) * 100:.2f}%")

    smd_results = pd.DataFrame({"Variable": features, "SMD_before": smd_before, "SMD_after": smd_after, "Absolute_SMD_before": np.abs(smd_before), "Absolute_SMD_after": np.abs(smd_after), "Balanced": np.abs(smd_after) < smd_threshold})
    print("\n========== SMD 结果 ==========")
    print(smd_results.round(4).to_string(index=False))

    def compare_groups(mdd_data, hc_data, stage):
        records = []
        for col in ["age", "mean_fd"]:
            t_stat, p_value = stats.ttest_ind(mdd_data[col], hc_data[col], equal_var=False)
            records.append({"Stage": stage, "Variable": col, "HC_n": len(hc_data), "MDD_n": len(mdd_data), "HC": f"{hc_data[col].mean():.5f} ± {hc_data[col].std():.5f}", "MDD": f"{mdd_data[col].mean():.5f} ± {mdd_data[col].std():.5f}", "Statistic": t_stat, "Test": "Welch t-test", "P_value": p_value})
        sex_table = np.array([[(hc_data["sex"] == 1).sum(), (hc_data["sex"] == 2).sum()], [(mdd_data["sex"] == 1).sum(), (mdd_data["sex"] == 2).sum()]])
        if (sex_table.sum(axis=0) == 0).any():
            chi2, p_sex = np.nan, np.nan
        else:
            chi2, p_sex, _, _ = stats.chi2_contingency(sex_table, correction=False)
        records.append({"Stage": stage, "Variable": "sex", "HC_n": len(hc_data), "MDD_n": len(mdd_data), "HC": f"{sex_table[0, 0]}/{sex_table[0, 1]}", "MDD": f"{sex_table[1, 0]}/{sex_table[1, 1]}", "Statistic": chi2, "Test": "Chi-square", "P_value": p_sex})
        return pd.DataFrame(records)

    stats_before = compare_groups(mdd, hc, "Before")
    stats_after = compare_groups(mdd_balanced, hc, "After")
    stats_results = pd.concat([stats_before, stats_after], ignore_index=True)
    print("\n========== 筛选前组间差异 ==========")
    print(stats_before.round(6).to_string(index=False))
    print("\n========== 筛选后组间差异 ==========")
    print(stats_after.round(6).to_string(index=False))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    balanced_path = output_dir / balanced_filename
    dropped_path = output_dir / dropped_filename
    smd_path = output_dir / smd_filename
    stats_path = output_dir / stats_filename
    output_paths = [p.resolve() for p in [balanced_path, dropped_path, smd_path, stats_path]]
    if len(set(output_paths)) != 4:
        raise ValueError("输出文件名称重复")
    if set(output_paths) & {Path(mdd_path).resolve(), Path(hc_path).resolve()}:
        raise ValueError("输出路径不能覆盖原始输入文件")

    mdd_balanced.to_csv(balanced_path, index=False)
    mdd_dropped.to_csv(dropped_path, index=False)
    smd_results.to_csv(smd_path, index=False)
    stats_results.to_csv(stats_path, index=False)

    print("\n========== 剔除的被试 ID ==========")
    print(mdd_dropped["subID"].tolist())
    print("\n========== 输出文件路径 ==========")
    print(f"MDD 保留数据：{balanced_path}")
    print(f"MDD 剔除数据：{dropped_path}")
    print(f"SMD 结果：{smd_path}")
    print(f"组间差异结果：{stats_path}")
    print("\nHC 全部保留，原始 HC 文件未修改。")
    return mdd_balanced, hc

mdd_balanced, hc = balance_groups(mdd_path=MDDpath, hc_path=HCpath, output_dir=output_dir, balanced_filename=balanced_filename, dropped_filename=dropped_filename, smd_filename=smd_filename, stats_filename=stats_filename, smd_threshold=smd_threshold)
