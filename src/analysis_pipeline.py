"""End-to-end psychometric and statistical analysis pipeline (supports real/uploaded schema)."""

from __future__ import annotations
import hashlib
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    ALPHA_LEVEL, AUDIT_CSV, CONDITIONS, DATA_PROCESSED_DIR,
    MAX_BLANK_RATIO, MAX_FLATLINE_RATIO, NFD_THRESHOLD,
    REPORTS_DIR, RESPONSES_CSV, TWOTIER_CSV,
)


def fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    n_items, _ = ratings_matrix.shape
    n_raters = ratings_matrix.sum(axis=1)[0]
    if n_raters <= 1 or n_items == 0:
        return float("nan")
    p_j = ratings_matrix.sum(axis=0) / (n_items * n_raters)
    p_i = (np.sum(ratings_matrix**2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar, p_e = np.mean(p_i), np.sum(p_j**2)
    return float((p_bar - p_e) / (1.0 - p_e)) if (1.0 - p_e) > 0 else float("nan")


def krippendorff_alpha_ordinal(matrix: np.ndarray) -> float:
    values = matrix[~np.isnan(matrix)]
    if values.size == 0:
        return float("nan")
    total_var = np.var(values, ddof=1)
    if total_var == 0:
        return 1.0
    within_vars = [np.var(row[~np.isnan(row)], ddof=1) for row in matrix if np.sum(~np.isnan(row)) >= 2]
    return float(1.0 - (np.mean(within_vars) / total_var)) if within_vars else float("nan")


def kr20(binary_matrix: pd.DataFrame) -> float:
    df = binary_matrix.dropna(axis=0, how="all")
    k = df.shape[1]
    if k < 2 or df.shape[0] < 2:
        return float("nan")
    p = df.mean(axis=0)
    q = 1.0 - p
    var_total = df.sum(axis=1).var(ddof=1)
    if var_total == 0:
        return float("nan")
    return float((k / (k - 1)) * (1.0 - (p * q).sum() / var_total))


def ensure_bloom_group(df: pd.DataFrame) -> pd.DataFrame:
    if "bloom_group" not in df.columns:
        df = df.copy()
        df["bloom_group"] = np.where(
            df["bloom_level"].isin(["Remember", "Understand"]),
            "Remember/Understand",
            "Apply/Analyze",
        )
    return df


def apply_exclusions(responses: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    responses = ensure_bloom_group(responses.copy())
    responses["chosen_option"] = responses["chosen_option"].fillna("").astype(str).str.strip()
    invited = responses["student_id"].nunique()
    excluded_blank, excluded_flatline = [], []
    for sid, grp in responses.groupby("student_id"):
        if (grp["chosen_option"] == "").mean() > MAX_BLANK_RATIO:
            excluded_blank.append(sid)
            continue
        non_blank = grp.loc[grp["chosen_option"] != "", "chosen_option"]
        if len(non_blank) > 0 and non_blank.value_counts(normalize=True).iloc[0] > MAX_FLATLINE_RATIO:
            excluded_flatline.append(sid)
    excluded_set = set(excluded_blank) | set(excluded_flatline)
    clean = responses.loc[~responses["student_id"].isin(excluded_set)].copy()
    clean["is_correct"] = pd.to_numeric(clean["is_correct"], errors="coerce")
    flow = {
        "n_invited": int(invited),
        "n_excluded_blank": len(excluded_blank),
        "n_excluded_flatline": len(excluded_flatline),
        "n_excluded_total": len(excluded_set),
        "n_valid_analyzed": int(clean["student_id"].nunique()),
        "attrition_rate_pct": round(100.0 * len(excluded_set) / max(invited, 1), 2),
        "form_counts": {k: int(v) for k, v in clean.groupby("form")["student_id"].nunique().items()},
    }
    return clean, flow


def compute_audit_reliability(audit: pd.DataFrame) -> dict:
    audit = audit.copy()
    # Composite unique distractor key (safe even if distractor_id is D1/D2/D3 per item/source)
    audit["uid"] = audit["item_id"].astype(str) + "__" + audit["source"].astype(str) + "__" + audit["distractor_id"].astype(str)
    results = {}
    for col in ("haladyna_flaw", "misconception_aligned", "ambiguity_risk"):
        piv = audit.pivot(index="uid", columns="rater_id", values=col).dropna()
        mat = np.column_stack([(piv == 0).sum(axis=1), (piv == 1).sum(axis=1)])
        results[f"fleiss_kappa_{col}"] = round(fleiss_kappa(mat), 4)
    piv_q = audit.pivot(index="uid", columns="rater_id", values="quality_score").to_numpy(dtype=float)
    results["krippendorff_alpha_quality"] = round(krippendorff_alpha_ordinal(piv_q), 4)
    return results


def compute_ctt_and_distractors(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    student_total = clean.groupby("student_id")["is_correct"].sum().rename("total_score")
    df = clean.merge(student_total, on="student_id", how="left")
    item_rows, dist_rows = [], []
    for (item_id, source), grp in df.groupby(["item_id", "source"]):
        valid = grp.dropna(subset=["is_correct"])
        p_val = valid["is_correct"].mean()
        r_pb = valid["is_correct"].corr(valid["total_score"]) if valid["is_correct"].nunique() > 1 else np.nan
        bloom_group = grp["bloom_group"].iloc[0]
        key = grp["key"].iloc[0]
        item_rows.append({"item_id": item_id, "source": source, "bloom_group": bloom_group, "n_responses": len(valid), "p_value": p_val, "r_pb": r_pb})
        for opt in [o for o in ("A", "B", "C", "D") if o != key]:
            chosen_flag = (valid["chosen_option"] == opt).astype(int)
            prop = chosen_flag.mean()
            d_disc = chosen_flag.corr(valid["total_score"]) if chosen_flag.nunique() > 1 else np.nan
            dist_rows.append({
                "item_id": item_id, "source": source, "bloom_group": bloom_group, "option": opt,
                "selection_prop": prop, "is_nfd": int(prop < NFD_THRESHOLD),
                "distractor_disc": d_disc, "is_ambiguous": int((not np.isnan(d_disc)) and (d_disc > 0)),
            })
    return pd.DataFrame(item_rows), pd.DataFrame(dist_rows)


def compute_scorecard(item_df: pd.DataFrame, dist_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cond in CONDITIONS:
        i_sub = item_df[item_df["source"] == cond]
        d_sub = dist_df[dist_df["source"] == cond]
        rows.append({
            "source": cond,
            "mean_p": round(float(i_sub["p_value"].mean()), 4),
            "mean_r_pb": round(float(i_sub["r_pb"].mean()), 4),
            "nfd_pct": round(float(100.0 * d_sub["is_nfd"].mean()), 2),
            "ambiguity_pct": round(float(100.0 * d_sub["is_ambiguous"].mean()), 2),
        })
    sc = pd.DataFrame(rows).set_index("source")
    base = sc.loc["Human"]
    sc["tax_delta_p"] = (sc["mean_p"] - base["mean_p"]).round(4)
    sc["tax_delta_nfd_pct"] = (sc["nfd_pct"] - base["nfd_pct"]).round(2)
    sc["tax_delta_amb_pct"] = (sc["ambiguity_pct"] - base["ambiguity_pct"]).round(2)
    return sc.reset_index()


def run_hypothesis_tests(item_df: pd.DataFrame, dist_df: pd.DataFrame) -> dict:
    results = {}
    for metric in ("is_nfd", "is_ambiguous"):
        ct = pd.crosstab(dist_df["source"], dist_df[metric])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        results[f"chi2_{metric}"] = {"chi2": round(float(chi2), 4), "dof": int(dof), "p_value": round(float(p_val), 6)}
    for metric in ("p_value", "r_pb"):
        piv = item_df.pivot(index="item_id", columns="source", values=metric).dropna()
        stat, p_val = stats.friedmanchisquare(piv["Human"], piv["LLM_ZeroShot"], piv["LLM_MisconceptionAware"])
        pairs = list(combinations(CONDITIONS, 2))
        posthoc = {}
        for c1, c2 in pairs:
            w_stat, wp = stats.wilcoxon(piv[c1], piv[c2])
            posthoc[f"{c1}_vs_{c2}"] = {"wilcoxon_stat": round(float(w_stat), 4), "p_bonferroni": round(min(float(wp) * len(pairs), 1.0), 6)}
        results[f"friedman_{metric}"] = {"stat": round(float(stat), 4), "p_value": round(float(p_val), 6), "posthoc_bonferroni": posthoc}
    return results


def compute_kr20_summary(clean: pd.DataFrame) -> dict:
    out = {"by_form": {}, "by_condition": {}}
    for form, grp in clean.groupby("form"):
        out["by_form"][f"Form_{form}"] = round(kr20(grp.pivot_table(index="student_id", columns="item_id", values="is_correct")), 4)
    for cond, grp in clean.groupby("source"):
        out["by_condition"][cond] = round(kr20(grp.pivot_table(index="student_id", columns="item_id", values="is_correct")), 4)
    return out


def main() -> None:
    audit = pd.read_csv(AUDIT_CSV)
    responses = pd.read_csv(RESPONSES_CSV)
    twotier = pd.read_csv(TWOTIER_CSV)

    # Save provenance
    prov = {}
    for p in (AUDIT_CSV, RESPONSES_CSV, TWOTIER_CSV):
        df = pd.read_csv(p)
        prov[p.name] = {
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    with (REPORTS_DIR / "data_provenance.json").open("w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)

    clean, flow = apply_exclusions(responses)
    reliability = compute_audit_reliability(audit)
    kr20_summary = compute_kr20_summary(clean)
    item_df, dist_df = compute_ctt_and_distractors(clean)
    scorecard = compute_scorecard(item_df, dist_df)
    tests = run_hypothesis_tests(item_df, dist_df)
    tt_valid = twotier[twotier["student_id"].isin(clean["student_id"].unique())]
    tt_pct = (pd.crosstab(tt_valid["source"], tt_valid["code_category"], normalize="index") * 100.0).round(2)

    clean.to_csv(DATA_PROCESSED_DIR / "responses_clean.csv", index=False)
    item_df.to_csv(DATA_PROCESSED_DIR / "ctt_items.csv", index=False)
    dist_df.to_csv(DATA_PROCESSED_DIR / "ctt_distractors.csv", index=False)
    scorecard.to_csv(DATA_PROCESSED_DIR / "misconception_tax_scorecard.csv", index=False)
    tt_pct.to_csv(DATA_PROCESSED_DIR / "twotier_breakdown_pct.csv")

    summary = {
        "alpha": ALPHA_LEVEL, "data_provenance": prov, "participant_flow": flow,
        "expert_reliability": reliability, "kr20_reliability": kr20_summary,
        "misconception_tax_scorecard": scorecard.to_dict(orient="records"),
        "hypothesis_tests": tests, "twotier_breakdown_pct": tt_pct.to_dict(orient="index"),
    }
    report_path = REPORTS_DIR / "analysis_summary.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== MISCONCEPTION TAX SCORECARD (UPLOADED DATA) ===")
    print(scorecard.to_string(index=False))
    print(f"\n[OK] Full JSON report saved to: {report_path}")


if __name__ == "__main__":
    main()
