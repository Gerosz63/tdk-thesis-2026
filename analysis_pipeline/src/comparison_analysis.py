"""
================================================================================
7T MRI ePVS Modular Pipeline: Weighting & T1/T2 Modality Comparison Module
================================================================================
Executes comprehensive statistical agreement and correlation analyses:
  1. Intra-modality Weighted (w_i) vs. Unweighted strain shifts across e_axial,
     e_cross, e_perp1 (e_n1), e_perp2 (e_n2), |cos(alpha)|, tr(E), and det(J)-1.
  2. Cross-modality T1 vs. T2 SyN registration agreement at both Subject-Macro
     and 1-to-1 matched Vessel-Micro levels.
Can be executed automatically after cohort runs or standalone via
`python compute_pvs.py --only-comparisons`.
================================================================================
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis_context import BaseAnalysisModule, SubjectContext
import src.plots_comparison as plots_comparison


def _compute_agreement_row(
    arr1: np.ndarray,
    arr2: np.ndarray,
    label: str,
) -> str:
    """Computes Mean Bias ± SD, 95% Limits of Agreement, Pearson r, Spearman rho, and paired p-values."""
    a1 = np.asarray(arr1, dtype=float)
    a2 = np.asarray(arr2, dtype=float)
    ok = np.isfinite(a1) & np.isfinite(a2)
    a1, a2 = a1[ok], a2[ok]
    n = len(a1)
    if n < 3:
        return f"| **{label}** | {n} | - | - | - | - | - |"

    diffs = a1 - a2
    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    loa_lo = bias - 1.96 * sd
    loa_hi = bias + 1.96 * sd

    r_val, _ = stats.pearsonr(a1, a2) if (np.var(a1) > 1e-12 and np.var(a2) > 1e-12) else (0.0, 1.0)
    rho_val, _ = stats.spearmanr(a1, a2) if (np.var(a1) > 1e-12 and np.var(a2) > 1e-12) else (0.0, 1.0)
    _, p_t = stats.ttest_rel(a1, a2)
    try:
        _, p_w = stats.wilcoxon(a1, a2)
    except Exception:
        p_w = 1.0

    p_t_str = "<0.001" if p_t < 0.001 else f"{p_t:.4f}"
    p_w_str = "<0.001" if p_w < 0.001 else f"{p_w:.4f}"

    return (
        f"| **{label}** | {n} | {bias:+.4f} ± {sd:.4f} | [{loa_lo:+.4f}, {loa_hi:+.4f}] | "
        f"{r_val:.3f} / {rho_val:.3f} | $p_t={p_t_str}, p_w={p_w_str}$ |"
    )


class ComparisonAnalysisModule(BaseAnalysisModule):
    """Pluggable module for Weighted vs. Unweighted and T1 vs. T2 Modality Bland-Altman comparisons."""

    @property
    def name(self) -> str:
        return "comparison_analysis"

    def run(self, context: SubjectContext) -> dict:
        # Per-subject metrics are already populated by StrainAnalysisModule
        return {}

    def generate_subject_report(self, context: SubjectContext, results: dict) -> str:
        return ""

    def generate_cohort_summary(
        self,
        cohort_results: list[dict],
        cohort_out_dir: Path | str,
        aggregation_mode: str = "both",
    ) -> str:
        cohort_out_dir = Path(cohort_out_dir)
        run_dir = cohort_out_dir.parent
        results_root = run_dir.parent
        parts = run_dir.name.rsplit("_", 1)
        mask_tag = parts[0] if len(parts) == 2 else run_dir.name
        curr_mod = parts[1].upper() if len(parts) == 2 else "T2"

        return self.execute_standalone_comparisons(
            results_root=results_root,
            mask_tag=mask_tag,
            primary_modality=curr_mod,
            generate_plots=False,
        )

    def generate_plots(
        self,
        context: SubjectContext | None,
        cohort_results: list[dict] | None,
        images_dir: Path | str,
        is_cohort: bool = False,
    ) -> list[Path]:
        if not is_cohort:
            return []
        images_dir = Path(images_dir)
        run_dir = images_dir.parent
        results_root = run_dir.parent
        parts = run_dir.name.rsplit("_", 1)
        mask_tag = parts[0] if len(parts) == 2 else run_dir.name
        curr_mod = parts[1].upper() if len(parts) == 2 else "T2"

        _, created_plots = self._run_comparison_pipeline(
            results_root=results_root,
            mask_tag=mask_tag,
            primary_modality=curr_mod,
            generate_plots=True,
        )
        return created_plots

    def execute_standalone_comparisons(
        self,
        results_root: Path,
        mask_tag: str,
        primary_modality: str = "T2",
        generate_plots: bool = True,
    ) -> str:
        """Standalone entrypoint invoked by `--only-comparisons` or at cohort completion."""
        report_md, _ = self._run_comparison_pipeline(
            results_root=results_root,
            mask_tag=mask_tag,
            primary_modality=primary_modality,
            generate_plots=generate_plots,
        )
        return report_md

    def _run_comparison_pipeline(
        self,
        results_root: Path,
        mask_tag: str,
        primary_modality: str = "T2",
        generate_plots: bool = True,
    ) -> tuple[str, list[Path]]:
        results_root = Path(results_root)
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        created_plots: list[Path] = []
        report_sections: list[str] = [
            f"# 7T MRI ePVS Weighting & Modality Concordance Report (`{mask_tag}`)\n"
        ]

        # 1. Discover available modality runs (T1 and/or T2)
        mod_cohort_dfs: dict[str, pd.DataFrame] = {}
        mod_vessel_dfs: dict[str, pd.DataFrame] = {}

        for mod in ("T1", "T2"):
            run_dir = results_root / f"{mask_tag}_{mod}"
            cohort_csv = run_dir / "cohort_summary" / "cohort_overview_metrics.csv"
            if cohort_csv.is_file():
                df_c = pd.read_csv(cohort_csv)
                mod_cohort_dfs[mod] = df_c

                # Pool vessel-level CSVs for this modality
                v_dfs = []
                for sid in df_c["subject_id"].dropna().unique():
                    v_csv = run_dir / str(sid) / "pvs_metrics_summary.csv"
                    if v_csv.is_file() and v_csv.stat().st_size > 0:
                        v_dfs.append(pd.read_csv(v_csv))
                if v_dfs:
                    mod_vessel_dfs[mod] = pd.concat(v_dfs, ignore_index=True)

        if not mod_cohort_dfs:
            msg = f"[!] No completed cohort summaries found under '{results_root}' for mask_tag='{mask_tag}'."
            print(msg)
            return msg, created_plots

        # ======================================================================
        # SECTION 1: WEIGHTED (w_i) VS. UNWEIGHTED AGREEMENT PER MODALITY
        # ======================================================================
        report_sections.append("## 1. Volume- & Length-Weighted ($w_i$) vs. Unweighted Subject-Level Agreement\n")
        for mod, df_c in mod_cohort_dfs.items():
            run_dir = results_root / f"{mask_tag}_{mod}"
            img_dir = run_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)

            for tp_tag, tp_label in [("tp1", "TP1 (Green–Lagrange $E$)"), ("tp2", "TP2 (Eulerian–Almansi $e$)")]:
                pairs = [
                    (f"{tp_tag}_wmean_axial_strain", f"{tp_tag}_mean_axial_strain", "Axial Strain ($\\epsilon_{\\text{axial}}$)"),
                    (f"{tp_tag}_wmean_transverse_strain", f"{tp_tag}_mean_transverse_strain", "Cross-Sectional Dilation ($\\epsilon_{\\text{cross}}$)"),
                    (f"{tp_tag}_wmean_perp1_strain", f"{tp_tag}_mean_perp1_strain", "Max Principal Transverse ($\\epsilon_{\\perp,1} / \\epsilon_{n1}$)"),
                    (f"{tp_tag}_wmean_perp2_strain", f"{tp_tag}_mean_perp2_strain", "Min Principal Transverse ($\\epsilon_{\\perp,2} / \\epsilon_{n2}$)"),
                    (f"{tp_tag}_wmean_radial_alignment_cos", f"{tp_tag}_mean_radial_alignment_cos", "Radial Collinearity ($|\\cos\\alpha|$)"),
                    (f"{tp_tag}_wmean_volumetric_strain_trE", f"{tp_tag}_mean_volumetric_strain_trE", "Strain Tensor Trace ($\\text{tr}(E)$)"),
                    (f"{tp_tag}_wmean_jacobian_vol_strain", f"{tp_tag}_mean_jacobian_vol_strain", "Jacobian Volumetric Strain ($\\det(J) - 1$)"),
                ]
                rows = [
                    "| Strain Metric | $N$ | Bias (Weighted − Unweighted) ± SD | 95% Limits of Agreement | Pearson $r$ / Spearman $\\rho$ | Paired Tests ($t$ / Wilcoxon) |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
                for w_col, u_col, lbl in pairs:
                    if w_col in df_c.columns and u_col in df_c.columns:
                        rows.append(_compute_agreement_row(df_c[w_col].to_numpy(), df_c[u_col].to_numpy(), lbl))
                report_sections.append(f"### Modality: {mod} — {tp_label}\n" + "\n".join(rows) + "\n")

                if generate_plots:
                    p_ba = plots_comparison.plot_weighted_vs_unweighted_bland_altman(df_c, mod, img_dir, tp_tag=tp_tag)
                    if p_ba:
                        created_plots.append(p_ba)

        # ======================================================================
        # SECTION 2: T1 VS. T2 REGISTRATION MODALITY CONCORDANCE (MACRO & MICRO)
        # ======================================================================
        if "T1" in mod_cohort_dfs and "T2" in mod_cohort_dfs:
            report_sections.append("---\n## 2. Cross-Modality Registration Concordance: T1 vs. T2 SyNOnly\n")
            df_t1 = mod_cohort_dfs["T1"]
            df_t2 = mod_cohort_dfs["T2"]
            merged_macro = pd.merge(df_t1, df_t2, on="subject_id", suffixes=("_T1", "_T2"))

            # A. Macro Subject-Level (Unweighted & Weighted)
            for is_w, w_tag, col_pref in [
                (False, "Macro Subject-Level (Unweighted)", "tp1_mean"),
                (True, "Macro Subject-Level (Weighted $w_i$)", "tp1_wmean"),
            ]:
                macro_specs = [
                    (f"{col_pref}_axial_strain_T1", f"{col_pref}_axial_strain_T2", "Axial Strain ($\\epsilon_{\\text{axial}}$)"),
                    (f"{col_pref}_transverse_strain_T1", f"{col_pref}_transverse_strain_T2", "Cross Dilation ($\\epsilon_{\\text{cross}}$)"),
                    (f"{col_pref}_perp1_strain_T1", f"{col_pref}_perp1_strain_T2", "Max Transverse ($\\epsilon_{\\perp,1} / \\epsilon_{n1}$)"),
                    (f"{col_pref}_perp2_strain_T1", f"{col_pref}_perp2_strain_T2", "Min Transverse ($\\epsilon_{\\perp,2} / \\epsilon_{n2}$)"),
                    (f"{col_pref}_radial_alignment_cos_T1", f"{col_pref}_radial_alignment_cos_T2", "Radial Collinearity ($|\\cos\\alpha|$)"),
                    (f"{col_pref}_jacobian_vol_strain_T1", f"{col_pref}_jacobian_vol_strain_T2", "Volumetric Strain ($\\det(J) - 1$)"),
                ]
                rows_m = [
                    "| Strain Metric | $N$ | Bias (T1 − T2) ± SD | 95% Limits of Agreement | Pearson $r$ / Spearman $\\rho$ | Paired Tests ($t$ / Wilcoxon) |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
                for c1, c2, lbl in macro_specs:
                    if c1 in merged_macro.columns and c2 in merged_macro.columns:
                        rows_m.append(_compute_agreement_row(merged_macro[c1].to_numpy(), merged_macro[c2].to_numpy(), lbl))
                report_sections.append(f"### {w_tag}\n" + "\n".join(rows_m) + "\n")

                if generate_plots:
                    for mod_target in ("T1", "T2"):
                        img_dir = results_root / f"{mask_tag}_{mod_target}" / "images"
                        img_dir.mkdir(parents=True, exist_ok=True)
                        lvl_lbl = "Macro Weighted" if is_w else "Macro Unweighted"
                        ba_p, sc_p = plots_comparison.plot_modality_comparison_suite(
                            merged_macro, "T1", "T2", macro_specs, lvl_lbl, img_dir, pt_color="#00b894", pt_alpha=0.85
                        )
                        if ba_p:
                            created_plots.append(ba_p)
                        if sc_p:
                            created_plots.append(sc_p)

            # B. Micro 1-to-1 Matched Vessel-Level (T1 vs. T2 paired on identical subject_id + timepoint_source + comp_id)
            if "T1" in mod_vessel_dfs and "T2" in mod_vessel_dfs:
                v_t1 = mod_vessel_dfs["T1"]
                v_t2 = mod_vessel_dfs["T2"]
                v_t1_tp1 = v_t1[v_t1["timepoint_source"] == "tp1"].copy()
                v_t2_tp1 = v_t2[v_t2["timepoint_source"] == "tp1"].copy()

                merged_micro = pd.merge(
                    v_t1_tp1,
                    v_t2_tp1,
                    on=["subject_id", "comp_id"],
                    suffixes=("_T1", "_T2"),
                )
                if len(merged_micro) >= 3:
                    micro_specs = [
                        ("mean_eps_axial_T1", "mean_eps_axial_T2", "Axial Strain ($\\epsilon_{\\text{axial}}$)"),
                        ("mean_eps_transverse_T1", "mean_eps_transverse_T2", "Cross Dilation ($\\epsilon_{\\text{cross}}$)"),
                        ("mean_eps_perp1_T1", "mean_eps_perp1_T2", "Max Transverse ($\\epsilon_{\\perp,1} / \\epsilon_{n1}$)"),
                        ("mean_eps_perp2_T1", "mean_eps_perp2_T2", "Min Transverse ($\\epsilon_{\\perp,2} / \\epsilon_{n2}$)"),
                        ("mean_radial_alignment_cos_T1", "mean_radial_alignment_cos_T2", "Radial Collinearity ($|\\cos\\alpha|$)"),
                        ("jacobian_volumetric_strain_T1", "jacobian_volumetric_strain_T2", "Volumetric Strain ($\\det(J) - 1$)"),
                    ]
                    rows_v = [
                        "| Strain Metric (1-to-1 Matched Vessels, TP1) | $N_{\\text{vessels}}$ | Bias (T1 − T2) ± SD | 95% Limits of Agreement | Pearson $r$ / Spearman $\\rho$ | Paired Tests ($t$ / Wilcoxon) |",
                        "| :--- | :--- | :--- | :--- | :--- | :--- |",
                    ]
                    for c1, c2, lbl in micro_specs:
                        if c1 in merged_micro.columns and c2 in merged_micro.columns:
                            rows_v.append(_compute_agreement_row(merged_micro[c1].to_numpy(), merged_micro[c2].to_numpy(), lbl))
                    report_sections.append("### Micro 1-to-1 Matched Vessel-Level (Pooled TP1 Vessels)\n" + "\n".join(rows_v) + "\n")

                    if generate_plots:
                        for mod_target in ("T1", "T2"):
                            img_dir = results_root / f"{mask_tag}_{mod_target}" / "images"
                            img_dir.mkdir(parents=True, exist_ok=True)
                            ba_p, sc_p = plots_comparison.plot_modality_comparison_suite(
                                merged_micro, "T1", "T2", micro_specs, "Micro Vessels", img_dir, pt_color="#e17055", pt_alpha=0.35
                            )
                            if ba_p:
                                created_plots.append(ba_p)
                            if sc_p:
                                created_plots.append(sc_p)
        else:
            avail = ", ".join(mod_cohort_dfs.keys())
            report_sections.append(
                f"---\n## 2. Cross-Modality Registration Concordance (T1 vs. T2)\n"
                f"*Note: Only `{avail}` modality output was found under `{results_root}`. "
                f"Run both `--modality T1` and `--modality T2` (or run `--only-comparisons` afterwards) "
                f"to populate T1 vs. T2 cross-modality Bland–Altman and concordance analyses.*\n"
            )

        full_report = "\n".join(report_sections)
        for mod in mod_cohort_dfs.keys():
            out_dir = results_root / f"{mask_tag}_{mod}" / "cohort_summary"
            out_dir.mkdir(parents=True, exist_ok=True)
            rep_path = out_dir / "cohort_modality_and_weighting_comparison_report.md"
            rep_path.write_text(full_report, encoding="utf-8")
            print(f"[+] Comparison report saved to: {rep_path}")

        return full_report, created_plots