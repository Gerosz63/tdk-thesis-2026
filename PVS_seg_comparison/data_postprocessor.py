from pathlib import Path
import argparse
import re
import shutil
from tqdm import tqdm
import nibabel as nib
import numpy as np

MASK_TYPES = ["raw", "sks", "LPS", "LPSsks", "N4"]


def __detect_type(filename: str) -> str:
    """Detect the mask type from filename, matching longer tags first."""
    for e in reversed(MASK_TYPES):
        if e != "raw" and e in filename:
            return e
    return "raw"


def __extract_subject_id(filename: str) -> str | None:
    """Extract subject and timepoint identifier (e.g., sub01_tp1)."""
    match = re.search(r"[a-z0-9]+_tp[0-9]+", filename, re.IGNORECASE)
    return match.group(0) if match else None


def __find_parc_file(parc_dir: Path, subject_id: str) -> Path | None:
    """Find the corresponding parcellation NIfTI file for a subject."""
    # Look for files matching the subject identifier
    matches = list(parc_dir.glob(f"*{subject_id}*.nii*"))
    if matches:
        return matches[0]
    return None


def post_process(
    types: list[str],
    models: list[str] | None,
    mask_path: Path,
    output_dir: Path,
    parc_path: Path | None = None,
    mask_labels: list[int] | None = None,
):
    """
    Post-process ePVS segmentation results.

    Args:
        types (list[str]): List of types to post-process.
        models (list[str] | None): List of models to post-process.
        mask_path (Path): Path to the input mask directory.
        output_dir (Path): Directory to save the post-processed results.
        parc_path (Path | None): Path to the parcellation directory.
        mask_labels (list[int] | None): List of parcellation labels to remove.
    """
    if not types:
        raise ValueError("No types specified for post-processing.")
    if parc_path is not None and not parc_path.exists():
        raise FileNotFoundError(f"Parcellation directory not found: {parc_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask directory not found: {mask_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if not models:
        # If no models specified, inspect subdirectories in mask_path
        models = [d.name for d in mask_path.iterdir() if d.is_dir()]
        if not models:
            raise ValueError(f"No model subdirectories found in {mask_path}.")

    masking = True
    if mask_labels is None or len(mask_labels) == 0 or parc_path is None:
        print("[Info] No mask labels specified or parcellation folder given. Masking step will be skipped.")
        masking = False
    else:
        # Convert to numpy array for fast membership testing
        mask_labels_arr = np.array(mask_labels)

    tp_mapper = {}
    origin_tp_folder = output_dir.parent.parent / "7T-segmentations"
    for subj in origin_tp_folder.iterdir():
        if subj.is_dir():
            for i, _tp in enumerate(sorted(subj.iterdir())):
                if _tp.is_dir():
                    tp_mapper[f"{subj.name}_tp{i+1}"] = _tp.name
    pathlist = []
    for model in models:
        model_p = mask_path / model
        if not model_p.exists():
            print(f"[Warning] {model} does not exist in {mask_path}. Skipping.")
            continue

        for t in types:
            if t == "all":
                pathlist.extend([
                    (model, __detect_type(e.name), e, __extract_subject_id(e.name))
                    for e in model_p.glob("*.nii.gz") if e.is_file()
                ])
                
                break
            elif t == "raw":
                pathlist.extend([
                    (model, t, e, __extract_subject_id(e.name))
                    for e in model_p.glob("*.nii.gz")
                    if e.is_file() and __detect_type(e.name) == "raw"
                ])
            else:   
                pathlist.extend([
                    (model, t, e, __extract_subject_id(e.name))
                    for e in model_p.glob(f"*_{t}.nii.gz") if e.is_file()
                ])
    # Remove duplicates if any pattern overlapped
    pathlist = list({(m, t, fp, s_id): None for m, t, fp, s_id in pathlist}.keys())
    # Process masks
    for model, m_type, fp, subj_id in tqdm(pathlist, desc="Postprocessing ePVS masks"):
        target_dir = output_dir / model / m_type
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = target_dir / f"{tp_mapper[subj_id]}.nii.gz"

        parc_file = __find_parc_file(parc_path, subj_id) if (masking and subj_id) else None

        if masking:
            if parc_file is None or not parc_file.exists():
                print(f"\n[Warning] Parcellation file not found for {fp.name} (ID: {subj_id}). Copying unmasked.")
                shutil.copy2(fp, dest_path)
                continue

            # Load mask and parcellation volumes
            mask_nii = nib.load(fp)
            mask_data = mask_nii.get_fdata().copy()

            parc_nii = nib.load(parc_file)
            parc_data = np.asanyarray(parc_nii.dataobj)

            if mask_data.shape != parc_data.shape:
                print(f"\n[Error] Dimension mismatch between {fp.name} {mask_data.shape} "
                      f"and {parc_file.name} {parc_data.shape}. Copying without modification.")
                shutil.copy2(fp, dest_path)
                continue

            # Set voxels overlapping with specified labels to 0
            voxels_to_remove = np.isin(parc_data, mask_labels_arr)
            mask_data[voxels_to_remove] = 0

            # Save modified mask preserving header and affine
            cleaned_nii = nib.Nifti1Image(mask_data.astype(mask_nii.get_data_dtype()), mask_nii.affine, mask_nii.header)
            nib.save(cleaned_nii, dest_path)
        else:
            shutil.copy2(fp, dest_path)


def main():
    parser = argparse.ArgumentParser(description="Post-process ePVS segmentation results.")
    parser.add_argument(
        "--types",
        nargs="+",
        choices=["all"] + MASK_TYPES,
        default=["raw", "sks"],
        help="List of types to post-process.",
    )
    parser.add_argument(
        "--mask-dir", 
        "-m",
        default="ePVS_masks/",
        type=Path,
        required=True,
        help="Path to the mask directory.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default="../../longitudinal_ePVS_analysis/sleep_study_data/nnUNet/segmentation_outputs",
        type=Path,
        required=True,
        help="Directory to save the post-processed results.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="List of models to post-process. If not specified, all models will be processed.",
    )
    parser.add_argument(
        "--parc-dir",
        "-p",
        default="brain_parcellations/",
        type=Path,
        help="Path to the parcellation directory.",
    )
    parser.add_argument(
        "--mask-labels",
        nargs="+",
        type=int,
        default=[4, 5, 14, 15, 31, 43, 44, 63, 0, 24],
        help="List of mask labels to consider for post-processing. Default: [4, 5, 14, 15, 31, 43, 44, 63, 0, 24]",
    )
    args = parser.parse_args()

    post_process(
        types=args.types,
        models=args.models,
        mask_path=args.mask_dir,
        output_dir=args.output_dir,
        parc_path=args.parc_dir,
        mask_labels=args.mask_labels,
    )


if __name__ == "__main__":
    main()