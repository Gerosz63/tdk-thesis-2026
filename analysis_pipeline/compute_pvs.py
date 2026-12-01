"""
================================================================================
7T MRI ePVS Unified Cohort Compute Engine: Modular Batch Execution
================================================================================
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import matplotlib
matplotlib.use("Agg")
import nibabel as nib
import numpy as np
import pandas as pd
import gzip
import pickle

import src.config as config
from src.analysis_context import SubjectContext, BaseAnalysisModule
from src.volume_turnover import VolumeTurnoverModule
from src.strain_analysis import StrainAnalysisModule
from src.comparison_analysis import ComparisonAnalysisModule
from src.dti_analysis import DTIAnalysisModule


# Easily extendable: add any custom BaseAnalysisModule subclass here!
ANALYSIS_MODULES: list[BaseAnalysisModule] = [
    VolumeTurnoverModule(),
    #StrainAnalysisModule(),
    DTIAnalysisModule(),
    #ComparisonAnalysisModule(),
]


def validate_subject_inputs_or_exit(
    subj_dir: Path,
    mask_tag: str,
    modality: str = config.DEFAULT_MODALITY,
    with_dti: bool = False
) -> dict[str, Path]:
    """Strictly validates all required input files. Stops execution immediately if any file is missing."""
    subj_dir = Path(subj_dir)
    tp1_mask_name = config.MASK_TEMPLATE.format(tp=1, mask_tag=mask_tag)
    tp2_mask_name = config.MASK_TEMPLATE.format(tp=2, mask_tag=mask_tag)
    jac_name = config.JACOBIAN_TEMPLATE.format(modality=modality)
    disp_name = config.DISPLACEMENT_TEMPLATE.format(modality=modality)
    log_jac_name = config.LOG_JAC_TEMPLATE.format(modality=modality)

    required_files: dict[str, Path] = {
        "tp1_mask": subj_dir / tp1_mask_name,
        "tp2_mask": subj_dir / tp2_mask_name,
        "jacobian": subj_dir / jac_name,
        "displacement": subj_dir / disp_name,
        "log_jac": subj_dir / log_jac_name,
        "brain_parcellation": subj_dir / config.BRAIN_PARCELLATION_FILENAME,
    }

    if with_dti:
        for tp in (1, 2):
            required_files[f"tp{tp}_dti_fa"] = subj_dir / config.DTI_FA_TEMPLATE.format(tp=tp)
            required_files[f"tp{tp}_dti_md"] = subj_dir / config.DTI_MD_TEMPLATE.format(tp=tp)
            required_files[f"tp{tp}_dti_v1"] = subj_dir / config.DTI_V1_TEMPLATE.format(tp=tp)

    missing = []
    for key, fpath in required_files.items():
        if not fpath.is_file():
            missing.append((key, fpath))

    if missing:
        print("\n" + "!" * 78)
        print(f"[!] PRE-FLIGHT VALIDATION ERROR: Required input file(s) missing in '{subj_dir}'.")
        for key, fpath in missing:
            print(f"    - Missing [{key}]: {fpath.name}")
            print(f"      Full path expected: {fpath}")
        print("[!] Execution stopped. Please verify that all required NIfTI files exist.")
        print("!" * 78 + "\n")
        sys.exit(1)

    return required_files


def process_single_subject(
    subj_id: str,
    subj_dir: Path,
    results_root: Path,
    model_type: str,
    input_type: str,
    modality: str,
    calc_union: bool,
    generate_plots: bool,
    num_workers: int = config.DEFAULT_NUM_WORKERS,
    with_dti: bool = False,
    subjec_plots: bool = True,
    syn_match: bool = False
) -> dict:
    """Pre-flights, initializes, and executes all registered analysis modules for one subject."""
    subj_dir = Path(subj_dir)
    results_root = Path(results_root)
    mask_tag = f"{model_type}_{input_type}"
    run_tag = f"{mask_tag}_{modality}_synmatch" if syn_match else f"{mask_tag}_{modality}"
    resolved_files = validate_subject_inputs_or_exit(subj_dir, mask_tag, modality, with_dti)

    # Output paths: results_root / [Mask_identifier]_[Modality] / [subj_id]
    out_subj_dir = results_root / run_tag / subj_id
    # Subject-level plots placed into dedicated subfolder: images / [subj_id]
    subj_images_dir = results_root / run_tag / "images" / subj_id
    out_subj_dir.mkdir(parents=True, exist_ok=True)
    subj_images_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"[*] PROCESSING SUBJECT: {subj_id}")
    print(f"    Mask Tag Identifier                : {mask_tag} (Model: {model_type}, Input: {input_type})")
    print(f"    Deformation Modality               : {modality}")
    print(f"    TP1 Mask File                      : {resolved_files['tp1_mask'].name}")
    print(f"    TP2 Mask File                      : {resolved_files['tp2_mask'].name}")
    print(f"    Jacobian Tensor File               : {resolved_files['jacobian'].name}")
    print(f"    Displacement File                  : {resolved_files['displacement'].name}")
    print(f"    Log-Jacobian File                  : {resolved_files['log_jac'].name}")
    if with_dti:
        print(f"    TP1 Mean Diffusivity DTI file      : {resolved_files["tp1_dti_md"].name}")
        print(f"    TP1 Fractional Anisotropy DTI file : {resolved_files["tp1_dti_fa"].name}")
        print(f"    TP1 V1 DTI file                    : {resolved_files["tp1_dti_v1"].name}")
        print(f"    TP2 Mean Diffusivity DTI file      : {resolved_files["tp2_dti_md"].name}")
        print(f"    TP2 Fractional Anisotropy DTI file : {resolved_files["tp2_dti_fa"].name}")
        print(f"    TP2 V1 DTI file                    : {resolved_files["tp2_dti_v1"].name}")
    print(f"    Input Directory                    : {subj_dir}")
    print(f"    Output Directory                   : {out_subj_dir}")
    print(f"    Subject Images Dir                 : {subj_images_dir}")
    print(f"    Calculate Union                    : {calc_union}")
    print(f"    Generate Plots                     : {generate_plots}")
    print(f"    Component Workers                  : {num_workers}")
    print("=" * 78)

    nii_tp1 = nib.load(resolved_files["tp1_mask"])
    affine = nii_tp1.affine
    spacing = nii_tp1.header.get_zooms()[:3]
    voxel_vol = float(np.prod(spacing))
    vol_tp1 = (np.asanyarray(nii_tp1.dataobj) > 0).astype(np.uint8)

    nii_tp2 = nib.load(resolved_files["tp2_mask"])
    vol_tp2 = (np.asanyarray(nii_tp2.dataobj) > 0).astype(np.uint8)

    nii_log_jac = nib.load(resolved_files["log_jac"])
    log_jac_data = np.asanyarray(nii_log_jac.dataobj)

    nii_parc = nib.load(resolved_files["brain_parcellation"])
    parc_data = np.asanyarray(nii_parc.dataobj)

    context = SubjectContext(
        subject_id=subj_id,
        subj_dir=subj_dir,
        out_subj_dir=out_subj_dir,
        images_dir=subj_images_dir,
        mask_tag=mask_tag,
        model_type=model_type,
        input_type=input_type,
        modality=modality,
        calc_union=calc_union,
        tp1_mask_path=resolved_files["tp1_mask"],
        tp2_mask_path=resolved_files["tp2_mask"],
        jacobian_path=resolved_files["jacobian"],
        displacement_path=resolved_files["displacement"],
        log_jac_path=resolved_files["log_jac"],
        brain_parcellation_path=resolved_files["brain_parcellation"],
        tp1_dti_fa_path=resolved_files["tp1_dti_md"] if with_dti else None,
        tp2_dti_fa_path=resolved_files["tp2_dti_md"] if with_dti else None,
        tp1_dti_md_path=resolved_files["tp1_dti_fa"] if with_dti else None,
        tp2_dti_md_path=resolved_files["tp2_dti_fa"] if with_dti else None,
        tp1_dti_v1_path=resolved_files["tp1_dti_v1"] if with_dti else None,
        tp2_dti_v1_path=resolved_files["tp2_dti_v1"] if with_dti else None,
        num_workers=max(1, int(num_workers)),
        affine=affine,
        spacing=spacing,
        voxel_vol=voxel_vol,
        grid_shape=vol_tp1.shape,
        vol_tp1=vol_tp1,
        vol_tp2=vol_tp2,
        nii_tp1_header=nii_tp1.header,
        log_jac_data=log_jac_data,
        brain_parcellation_data=parc_data,
        with_dti=with_dti,
        syn_match=syn_match
    )

    subject_summary = {"subject_id": subj_id, "modality": modality}
    mod_results_map = {}

    # 1. Execute all compute modules first so context.shared_data is fully populated
    for module in ANALYSIS_MODULES:
        mod_results = module.run(context)
        mod_results_map[module.name] = mod_results
        subject_summary.update(mod_results)
        print(f"Analysis module {module.name} completed for {subj_id}")

    # 2. Generate reports and plots once all inter-module data is ready
    for module in ANALYSIS_MODULES:
        module.generate_subject_report(context, mod_results_map[module.name])
        if generate_plots and subjec_plots:
            module.generate_plots(context=context, cohort_results=None, images_dir=subj_images_dir, is_cohort=False)

    return subject_summary


def _process_subject_task(task_args: tuple) -> dict:
    """Top-level picklable wrapper for ProcessPoolExecutor subject-level parallelism."""
    return process_single_subject(*task_args)


def run_plots_only_from_cache(
    results_root: Path,
    model_type: str,
    input_type: str,
    modality: str,
    target_subject: str | None,
    with_dti: bool = False,
    subjec_plots: bool = True,
    syn_match: bool = False
):
    """Re-renders subject and/or cohort plots directly from saved CSVs and .pkl.gz caches

    without reloading any 7T NIfTI volumes or recomputing skeletons/strains.
    """
    start_time = time.time()
    results_root = Path(results_root)
    mask_tag = f"{model_type}_{input_type}"
    run_tag = f"{mask_tag}_{modality}_synmatch" if syn_match else f"{mask_tag}_{modality}"
    run_dir = results_root / run_tag
    cohort_csv = run_dir / "cohort_summary" / "cohort_overview_metrics.csv"
    images_dir = run_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.is_dir():
        print(f"[!] ERROR: Run output directory not found: '{run_dir}'. Run full compute first.")
        sys.exit(1)

    # Discover cached subject output folders
    if target_subject and target_subject.lower() != "all":
        subj_ids = [target_subject] if (run_dir / target_subject).is_dir() else []
    else:
        subj_ids = sorted(
            p.name for p in run_dir.iterdir()
            if p.is_dir() and p.name not in ("cohort_summary", "images")
            and (p / "pvs_dataset_cache.pkl.gz").is_file()
        )

    if not subj_ids:
        print(f"[!] No cached subject outputs found under '{run_dir}'.")
        sys.exit(1)

    print(f"[*] [--only-plots] Re-rendering plots from cache for {len(subj_ids)} subject(s) in '{run_dir}'...")

    def _safe_read_csv(path: Path) -> pd.DataFrame:
        return pd.read_csv(path) if (path.is_file() and path.stat().st_size > 0) else pd.DataFrame()

    # 1. Re-render Subject-Level Plots
    if subjec_plots:
        for sid in subj_ids:
            out_subj_dir = run_dir / sid
            subj_images_dir = images_dir / sid
            subj_images_dir.mkdir(parents=True, exist_ok=True)

            dummy = Path()
            context = SubjectContext(
                subject_id=sid,
                subj_dir=dummy,
                out_subj_dir=out_subj_dir,
                images_dir=subj_images_dir,
                mask_tag=mask_tag,
                model_type=model_type,
                input_type=input_type,
                modality=modality,
                calc_union=False,
                tp1_mask_path=dummy,
                tp2_mask_path=dummy,
                jacobian_path=dummy,
                displacement_path=dummy,
                log_jac_path=dummy,
                brain_parcellation_path=dummy,
                with_dti=with_dti,
            )

            # Populate shared_data from saved CSVs & caches
            context.shared_data["df_matched"] = _safe_read_csv(out_subj_dir / "pvs_longitudinal_matched_objects.csv")
            context.shared_data["df_disapp"] = _safe_read_csv(out_subj_dir / "pvs_disappearing_objects.csv")
            context.shared_data["df_app"] = _safe_read_csv(out_subj_dir / "pvs_appearing_objects.csv")
            context.shared_data["df_strains"] = _safe_read_csv(out_subj_dir / "pvs_metrics_summary.csv")

            cache_p = out_subj_dir / "pvs_dataset_cache.pkl.gz"
            if cache_p.is_file():
                with gzip.open(cache_p, "rb") as f_in:
                    payload = pickle.load(f_in)
                context.shared_data["pvs_objects_tp1"] = payload.get("tp1_objects", [])
                context.shared_data["pvs_objects_tp2"] = payload.get("tp2_objects", [])
                context.shared_data["pvs_objects_union"] = payload.get("union_objects", [])
                context.shared_data["arc_profiles"] = payload.get("arc_profiles", [])

            if with_dti:
                context.shared_data["df_dti"] = _safe_read_csv(out_subj_dir / "pvs_dti_metrics_summary.csv")
                dti_cache_p = out_subj_dir / "pvs_dti_cache.pkl.gz"
                if dti_cache_p.is_file():
                    with gzip.open(dti_cache_p, "rb") as f_in:
                        context.shared_data["dti_arc_profiles"] = pickle.load(f_in).get("dti_arc_profiles", [])

            for module in ANALYSIS_MODULES:
                module.generate_plots(context=context, cohort_results=None, images_dir=subj_images_dir, is_cohort=False)
            print(f"    [+] Rendered subject plots: {sid}")

    # 2. Re-render Cohort-Level Plots (when processing 'all' or no single subject filter)
    if (not target_subject or target_subject.lower() == "all") and cohort_csv.is_file():
        cohort_summaries = pd.read_csv(cohort_csv).to_dict(orient="records")
        for module in ANALYSIS_MODULES:
            module.generate_plots(context=None, cohort_results=cohort_summaries, images_dir=images_dir, is_cohort=True)
        print(f"[+] Rendered all cohort plots into: {images_dir}")

    print(f"\n[+] Plot-only regeneration finished in {time.time() - start_time:.2f} seconds.")

def run_cohort_batch(
    data_root: Path,
    results_root: Path,
    target_subject: str | None,
    model_type: str,
    input_type: str,
    modality: str,
    calc_union: bool,
    cohort_aggregation: str,
    generate_plots: bool,
    num_workers: int = config.DEFAULT_NUM_WORKERS,
    subject_workers: int = config.DEFAULT_SUBJECT_WORKERS,
    only_comparisons: bool = False,
    with_dti: bool = False,
    subjec_plots: bool = True,
    syn_match: bool = False
):
    """Discovers subjects matching '<subjid>/tp1_mid_tp2' and coordinates batch or comparison-only analysis."""
    start_time = time.time()
    data_root = Path(data_root)
    results_root = Path(results_root)
    mask_tag = f"{model_type}_{input_type}"
    run_tag = f"{mask_tag}_{modality}_synmatch" if syn_match else f"{mask_tag}_{modality}"
    results_root.mkdir(parents=True, exist_ok=True)

    if only_comparisons:
        print("\n" + "=" * 78)
        print(f"[*] RUNNING STANDALONE WEIGHTING & MODALITY COMPARISON SUITE ({mask_tag})")
        print("=" * 78)
        comp_mod = ComparisonAnalysisModule()
        comp_mod.execute_standalone_comparisons(
            results_root=results_root,
            mask_tag=mask_tag,
            primary_modality=modality,
            generate_plots=generate_plots,
        )
        print(f"\n[+] Standalone comparison analysis finished in {time.time() - start_time:.2f} seconds.")
        return

    candidate_dirs: list[tuple[str, Path]] = []
    if target_subject and target_subject.lower() != "all":
        subj_p = data_root / target_subject / config.SUBFOLDER_NAME
        if not subj_p.is_dir():
            print(f"[!] Subject '{target_subject}' does not contain expected subfolder '{config.SUBFOLDER_NAME}'. Skipping.")
        else:
            candidate_dirs.append((target_subject, subj_p))
    else:
        if data_root.exists():
            for full_p in sorted(data_root.iterdir()):
                if full_p.is_dir():
                    mid_p = full_p / config.SUBFOLDER_NAME
                    if mid_p.is_dir():
                        candidate_dirs.append((full_p.name, mid_p))
                    else:
                        print(f"[!] Subject '{full_p.name}' does not contain expected subfolder '{config.SUBFOLDER_NAME}'. Skipping.")

    if not candidate_dirs:
        print(f"[!] No valid subjects found under '{data_root}'. Stopping execution.")
        sys.exit(1)

    print(
        f"[*] Discovered {len(candidate_dirs)} valid subject dataset(s) for batch execution "
        f"(Modality: {modality}, Component Workers: {num_workers}, Subject Workers: {subject_workers})."
    )

    tasks = [
        (
            subj_id,
            in_dir,
            results_root,
            model_type,
            input_type,
            modality,
            calc_union,
            generate_plots,
            num_workers,
            with_dti,
            subjec_plots,
            syn_match,
        )
        for subj_id, in_dir in candidate_dirs
    ]

    if subject_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=subject_workers) as pool:
            cohort_summaries = list(pool.map(_process_subject_task, tasks))
    else:
        cohort_summaries = [_process_subject_task(t) for t in tasks]

    # Master cohort outputs: results_root / [Mask_identifier]_[Modality] / cohort_summary
    cohort_out_dir = results_root / run_tag / "cohort_summary"
    images_dir = results_root / run_tag / "images"
    cohort_out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    df_cohort = pd.DataFrame(cohort_summaries)
    cohort_csv_path = cohort_out_dir / "cohort_overview_metrics.csv"
    df_cohort.to_csv(cohort_csv_path, index=False)
    print(f"\n[+] Master cohort summary CSV saved to: {cohort_csv_path}")

    # Invoke module-specific cohort summaries and reports
    for module in ANALYSIS_MODULES:
        module.generate_cohort_summary(
            cohort_results=cohort_summaries,
            cohort_out_dir=cohort_out_dir,
            aggregation_mode=cohort_aggregation,
        )
        if generate_plots:
            module.generate_plots(context=None, cohort_results=cohort_summaries, images_dir=images_dir, is_cohort=True)

    print(f"\n[+] Batch processing finished in {time.time() - start_time:.2f} seconds.")


def main():
    parser = argparse.ArgumentParser(
        description="7T MRI ePVS Modular Cohort Compute Engine (Volume Turnover, Biomechanical Strain & Modality Concordance)."
    )
    parser.add_argument(
        "--data_root", type=Path, default=config.BASE_DATA_DIR,
        help="Root directory containing subject subfolders: <data_root>/<subjid>/tp1_mid_tp2/"
    )
    parser.add_argument(
        "--results_root", type=Path, default=config.RESULTS_DIR,
        help="Root directory for output folders: <results_root>/<mask_tag>_<modality>/<subjid>/"
    )
    parser.add_argument(
        "--subject", default=None,
        help="Specify single subject ID to process (e.g. 'ac99'), or 'all' to process all discovered subjects."
    )
    parser.add_argument(
        "--model_type", default=config.DEFAULT_MODEL_TYPE,
        help="Model type identifier in the mask filename (e.g. 'Valentin')."
    )
    parser.add_argument(
        "--input_type", default=config.DEFAULT_INPUT_TYPE,
        help="Input type identifier in the mask filename (e.g. 'sks')."
    )
    parser.add_argument(
        "--mask_tag", default=None,
        help="Direct combined mask identifier override (e.g. 'Valentin_sks')."
    )
    parser.add_argument(
        "--modality", default=config.DEFAULT_MODALITY, choices=["T1", "T2", "t1", "t2"],
        help="MRI modality used to compute the SyNOnly deformation fields: 'T1' or 'T2' (default: 'T2')."
    )
    parser.add_argument(
        "--calc-union", dest="calc_union", action="store_true", default=False,
        help="Calculate directional strain vectors on the combined in-memory Union mask as well as TP1 and TP2."
    )
    parser.add_argument(
        "--cohort_aggregation", default="both", choices=["macro", "micro", "both"],
        help="Aggregation level for cohort summaries: 'macro' (subject-level), 'micro' (pooled vessels), or 'both'."
    )
    parser.add_argument(
        "--generate-plots", dest="generate_plots", action="store_true", default=True,
        help="Render statistical visualization figures into the central images folder (default: True)."
    )
    parser.add_argument(
        "--no-plots", dest="generate_plots", action="store_false",
        help="Disable automatic plot generation."
    )
    parser.add_argument(
        "--no-subject-plots", dest="generate_subject_plots", action="store_false", default=False,
        help="Disable automatic subject plot generation."
    )
    parser.add_argument(
        "--only-comparisons", dest="only_comparisons", action="store_true", default=False,
        help="Run only the ComparisonAnalysisModule (Weighted vs. Unweighted and T1 vs. T2 Bland-Altman/Concordance) on existing outputs."
    )
    parser.add_argument(
        "-j", "--workers", type=int, default=config.DEFAULT_NUM_WORKERS,
        help=f"Number of parallel threads per subject for component skeletonization and strain analysis (default: {config.DEFAULT_NUM_WORKERS})."
    )
    parser.add_argument(
        "--subject-workers", dest="subject_workers", type=int, default=config.DEFAULT_SUBJECT_WORKERS,
        help=f"Number of subjects to process concurrently in separate processes (default: {config.DEFAULT_SUBJECT_WORKERS})."
    )
    parser.add_argument(
        "--with-dti", dest="with_dti", action="store_true", default=False,
        help="Include DTI microstructure (MD, FA) and 3D diffusion vector (V1) coupling analysis."
    )
    parser.add_argument(
        "--only-plots", dest="only_plots", action="store_true", default=False,
        help="Re-render plots directly from saved CSVs and .pkl.gz caches without recomputing NIfTI data."
    )
    parser.add_argument(
        "--syn-match", dest="syn_match", action="store_true", default=False,
        help="Warp validated TP1 PVS labels into TP2 space via SyNOnly before bipartite turnover matching."
    )
    args = parser.parse_args()

    if args.mask_tag:
        parts = args.mask_tag.split("_", 1)
        m_type = parts[0]
        i_type = parts[1] if len(parts) > 1 else ""
    else:
        m_type = args.model_type
        i_type = args.input_type

    modality = args.modality.upper()

    if args.only_plots:
            run_plots_only_from_cache(
                results_root=args.results_root,
                model_type=m_type,
                input_type=i_type,
                modality=modality,
                target_subject=args.subject,
                with_dti=args.with_dti,
                subjec_plots=args.generate_subject_plots,
                syn_match=args.syn_match
            )
            return
    
    run_cohort_batch(
        data_root=args.data_root,
        results_root=args.results_root,
        target_subject=args.subject,
        model_type=m_type,
        input_type=i_type,
        modality=modality,
        calc_union=args.calc_union,
        cohort_aggregation=args.cohort_aggregation,
        generate_plots=args.generate_plots,
        num_workers=max(1, args.workers),
        subject_workers=max(1, args.subject_workers),
        only_comparisons=args.only_comparisons,
        with_dti=args.with_dti,
        subjec_plots=args.generate_subject_plots,
        syn_match=args.syn_match
    )


if __name__ == "__main__":
    main()