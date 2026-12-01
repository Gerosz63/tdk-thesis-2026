#!/usr/bin/env python3
"""Neuroimaging Preprocessing CLI for nnU-Net ePVS Pipeline

- Subcommand 'parcellation': Registers FreeSurfer parcellations to T2w space
using ANTsPy.
- Subcommand 'epvs_inputs': Renames, copies, and runs FreeSurfer SynthStrip via
WSL for nnU-Net.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import SimpleITK as sitk


try:
    from tqdm import tqdm
except ImportError:
    print("Error: 'tqdm' is required. Install it with: pip install tqdm")
    sys.exit(1)

try:
    import ants
except ImportError:
    ants = None


def log_msg(msg: str) -> None:
    """Prints messages safely above active tqdm progress bars."""
    tqdm.write(f"[INFO] {msg}")


def log_warn(msg: str) -> None:
    """Prints warnings safely above active tqdm progress bars."""
    tqdm.write(f"\033[93m[WARNING] {msg}\033[0m")


def run_cmd(cmd: list[str]) -> None:
    """Execute standard shell commands with error handling."""
    cmd_str = " ".join(cmd)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tqdm.write(
            f"\033[91m[ERROR] Command failed: {cmd_str}\n{result.stderr}\033[0m"
        )
        raise RuntimeError(result.stderr)


def to_wsl_path(win_path: Path) -> str:
    """Converts a Windows Path to a WSL-accessible POSIX path (/mnt/c/...)."""
    resolved_path = win_path.resolve()
    try:
        # Use wslpath for native translation
        res = subprocess.run(
            ["wsl", "wslpath", "-u", str(resolved_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        # Programmatic fallback
        drive = resolved_path.drive.replace(":", "").lower()
        posix_tail = resolved_path.as_posix().split(":", 1)[-1]
        return f"/mnt/{drive}{posix_tail}"


def run_synthstrip_wsl(input_file: Path, output_file: Path) -> None:
    """Executes FreeSurfer's mri_synthstrip inside a WSL login bash shell."""
    wsl_in = to_wsl_path(input_file)
    wsl_out = to_wsl_path(output_file)

    # bash -lc ensures .bashrc / FreeSurfer environment exports are loaded
    wsl_cmd = f"mri_synthstrip -i '{wsl_in}' -o '{wsl_out}'"
    cmd = ["wsl", "bash", "-ic", wsl_cmd]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tqdm.write(
            f"\033[91m[ERROR] WSL SynthStrip failed:\n{result.stderr}\033[0m"
        )
        raise RuntimeError(result.stderr)


# ==========================================
# (A) Brain Parcellation Preprocessor (ANTsPy)
# ==========================================
def preprocess_parcellation(
    input_dir: Path,
    output_dir: Path,
    parc_name: str,
    mat_name: str,
    ref_name: str,
    interpolator: str = "genericLabel",
) -> None:
    """Finds parcellation maps and applies ITK/ANTs transform to T2 space with tqdm tracking."""
    if ants is None:
        raise ImportError(
            "ANTsPy is not installed. Please install it with: pip install antspyx"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    session_paths = [
        sess_path
        for subj_path in sorted(input_dir.iterdir())
        if subj_path.is_dir()
        for sess_path in sorted(subj_path.iterdir())
        if sess_path.is_dir() and sess_path.name in ["tp1", "tp2"]
    ]

    if not session_paths:
        log_warn(f"No session directories found inside {input_dir}")
        return

    log_msg(
        f"Found {len(session_paths)} session folders. Starting ANTsPy parcellation transforms..."
    )

    success_count = 0
    pbar = tqdm(
        session_paths, desc="Parcellation (A)", unit="sess", dynamic_ncols=True
    )

    for sess_path in pbar:
        session_id = sess_path.name
        pbar.set_postfix_str(f"Transforming: {session_id}")

        parc_file = sess_path / parc_name
        mat_file = sess_path / mat_name
        ref_file = sess_path / ref_name

        missing = [
            f.name
            for f in (parc_file, mat_file, ref_file)
            if not f.is_file()
        ]
        if missing:
            log_warn(f"Skipping {session_id} - missing: {', '.join(missing)}")
            continue

        out_file = output_dir / f"{sess_path.parent.name}_{session_id}_brain_parcellation_T2w.nii.gz"

        if out_file.exists():
            continue

        ref_img = ants.image_read(str(ref_file))
        parc_img = ants.image_read(str(parc_file))

        transformed_parc = ants.apply_transforms(
            fixed=ref_img,
            moving=parc_img,
            transformlist=[str(mat_file)],
            interpolator=interpolator,
        )

        ants.image_write(transformed_parc, str(out_file))
        success_count += 1

    pbar.set_postfix_str("Complete")
    log_msg(
        f"Finished parcellation transforms: {success_count}/{len(session_paths)} processed."
    )


# ==========================================
# (B) ePVS Input Preprocessor (with WSL SynthStrip)
# ==========================================
def preprocess_epvs_inputs(
    raw_dir: Path,
    lps_dir: Path,
    output_dir: Path,
    raw_t2_filename: str,
) -> None:
    """Prepares and stages all 4 input configurations for nnU-Net v2."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check WSL executable
    if shutil.which("wsl") is None:
        raise EnvironmentError(
            "WSL was not detected on this system. Ensure WSL is enabled and available in PATH."
        )

    # Check that mri_synthstrip exists within the WSL environment
    check_synth = subprocess.run(
        ["wsl", "bash", "-ic", "command -v mri_synthstrip"],
        capture_output=True,
        text=True,
    )
    if check_synth.returncode != 0:
        raise EnvironmentError(
            "FreeSurfer 'mri_synthstrip' was not found inside your WSL environment. "
            "Make sure FreeSurfer is installed and sourced in ~/.bashrc within WSL."
        )

    session_items = [
        (subj_path.name, sess_path, f"tp{i+1}")
        for subj_path in sorted(raw_dir.iterdir())
        if subj_path.is_dir()
        for i, sess_path in enumerate(sorted(subj_path.iterdir()))
        if sess_path.is_dir()
    ]

    if not session_items:
        log_warn(f"No session directories found inside {raw_dir}")
        return

    log_msg(
        f"Found {len(session_items)} session folders. Starting ePVS input staging..."
    )

    success_count = 0
    pbar = tqdm(
        session_items, desc="ePVS Inputs (B)", unit="sess", dynamic_ncols=True
    )

    for subj_id, sess_path, tp in pbar:
        session_id = subj_id + "_" + tp
        pbar.set_postfix_str(f"Session: {session_id}")

        # ----------------------------------------------------
        # 1. First Input Path: Raw T2
        # ----------------------------------------------------
        raw_t2_src = sess_path / raw_t2_filename
        if raw_t2_src.is_file():
            # Case 1: Raw T2w -> [session_id]_0000.nii.gz
            raw_dest = output_dir / f"{session_id}_0000.nii.gz"
            if not raw_dest.exists():
                shutil.copy2(raw_t2_src, raw_dest)

            # Case 2: Skull-stripped Raw T2w -> [session_id]_sks_0000.nii.gz
            raw_sks_dest = output_dir / f"{session_id}_sks_0000.nii.gz"
            if not raw_sks_dest.exists():
                pbar.set_postfix_str(f"WSL SynthStrip: {session_id}")
                run_synthstrip_wsl(raw_t2_src, raw_sks_dest)
        else:
            log_warn(f"Missing raw scan for {session_id} ({raw_t2_filename})")

        # ----------------------------------------------------
        # 2. Second Input Path: LPS T2
        # ----------------------------------------------------
        lps_sess_path = lps_dir / subj_id / tp
        if not lps_sess_path.is_dir():
            log_warn(f"Missing LPS directory: {lps_sess_path}")
            continue

        lps_src = lps_sess_path / "T2w.nii.gz"
        lps_sks_src = lps_sess_path / "T2w_sks.nii.gz"

        # Case 3: LPS T2w -> [session_id]_LPS_0000.nii.gz
        if lps_src.is_file():
            lps_dest = output_dir / f"{session_id}_LPS_0000.nii.gz"
            if not lps_dest.exists():
                shutil.copy2(lps_src, lps_dest)
        else:
            log_warn(f"Missing LPS file: {lps_src}")

        # Case 4: LPS Skull-stripped T2w -> [session_id]_LPSsks_0000.nii.gz
        if lps_sks_src.is_file():
            lps_sks_dest = output_dir / f"{session_id}_LPSsks_0000.nii.gz"
            if not lps_sks_dest.exists():
                shutil.copy2(lps_sks_src, lps_sks_dest)
        else:
            log_warn(f"Missing LPS sks file: {lps_sks_src}")

        success_count += 1

    pbar.set_postfix_str("Complete")
    log_msg(
        f"Staged {success_count}/{len(session_items)} sessions successfully."
    )

def reorient_not_LPS(path):
    p = Path(path)
    f_list = tqdm([
        f
        for f in p.glob("*/*")
        if f.is_file() and ("LPS" not in f.name) and f.suffix in [".nii", ".nii.gz", ".gz"]
    ], desc="Reorienting images to LPS")
    for f in f_list:
        tqdm.write(f"Reorienting {f} to LPS...")
        img = sitk.ReadImage(str(f))
        img_lps = sitk.DICOMOrient(img, "LPS")
        sitk.WriteImage(img_lps, str(f))


def copy_segementations(
        from_p: Path|str,
        to_p: Path|str,
        mask_name: str|None = None,
) -> None:
    from_p = Path(from_p)
    to_p = Path(to_p)

    for f in from_p.glob("*.nii.gz"):
        new_p = to_p / f"{f.name.replace(".nii.gz", "")}{(("_" + mask_name) if mask_name else "")}.nii.gz"
        shutil.copy(str(f), str(new_p))


# ==========================================
# CLI Parser Definition
# ==========================================
def main():
    parser = argparse.ArgumentParser(
        description="CLI Preprocessor for Brain Parcellation and ePVS nnU-Net Inputs (with WSL SynthStrip)"
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, help="Subcommand to execute"
    )

    # Subcommand: parcellation (A)
    p_parc = subparsers.add_parser(
        "parcellation",
        help="Apply rigid transform to FreeSurfer parcellations using ANTsPy.",
    )
    p_parc.add_argument(
        "--input_path",
        "-i",
        type=Path,
        required=True,
        help="Root path containing [subject_id]/[session_id]/ folders.",
    )
    p_parc.add_argument(
        "--output_path",
        "-o",
        type=Path,
        required=True,
        help="Destination directory for transformed parcellations.",
    )
    p_parc.add_argument(
        "--parc_name",
        default="brain_parcellation.nii.gz",
        help="Filename of the parcellation image (default: brain_parcellation.nii.gz).",
    )
    p_parc.add_argument(
        "--mat_name",
        default="T1_to_T2_Rigid.mat",
        help="Filename of the ITK/ANTs affine matrix (default: T1_to_T2_Rigid.mat).",
    )
    p_parc.add_argument(
        "--ref_name",
        default="T2w_sks.nii.gz",
        help="Filename of the reference image in T2 space (default: T2w_sks.nii.gz).",
    )
    p_parc.add_argument(
        "--interpolator",
        default="genericLabel",
        choices=["genericLabel", "nearestNeighbor"],
        help="Interpolation mode (default: genericLabel).",
    )

    # Subcommand: epvs_inputs (B)
    p_epvs = subparsers.add_parser(
        "epvs_inputs",
        help="Prepare nnU-Net inputs: Raw, Raw-SKS, LPS, and LPS-SKS.",
    )
    p_epvs.add_argument(
        "--input_raw",
        "-r",
        type=Path,
        required=True,
        help="Path containing raw T2 sessions.",
    )
    p_epvs.add_argument(
        "--input_lps",
        "-l",
        type=Path,
        required=True,
        help="Path containing LPS T2 sessions.",
    )
    p_epvs.add_argument(
        "--output_path",
        "-o",
        type=Path,
        required=True,
        help="Destination folder for nnU-Net ready images.",
    )
    p_epvs.add_argument(
        "--raw_filename",
        default="hT2w_0p5_spc_fast_TR2000_b1Med_tf80_3x2.nii.gz",
        help="Name of the raw T2 scan inside sessions.",
    )

    p_reorient = subparsers.add_parser(
        "reorient",
        help="Reorient all images in a directory to LPS orientation.",
    )
    p_reorient.add_argument(
        "--input_path",
        "-i",
        type=Path,
        required=True,
        help="Root path containing images to reorient.",
    )

    p_segcopy = subparsers.add_parser("segm_copy")
    p_segcopy.add_argument("--input-folder", "-i", type=Path, help="Folder containing epvs masks")
    p_segcopy.add_argument("--output-folder", "-o", type=Path, help="Folder to copy epvs masks")
    p_segcopy.add_argument("--mask-name", "-m", type=str, help="Name of the mask")


    args = parser.parse_args()

    if args.command == "parcellation":
        preprocess_parcellation(
            input_dir=args.input_path,
            output_dir=args.output_path,
            parc_name=args.parc_name,
            mat_name=args.mat_name,
            ref_name=args.ref_name,
            interpolator=args.interpolator,
        )
    elif args.command == "epvs_inputs":
        preprocess_epvs_inputs(
            raw_dir=args.input_raw,
            lps_dir=args.input_lps,
            output_dir=args.output_path,
            raw_t2_filename=args.raw_filename,
        )
    elif args.command == "reorient":
        reorient_not_LPS(args.input_path)
    elif args.command == "segm_copy":
        copy_segementations(args.input_folder, args.output_folder, args.mask_name)

if __name__ == "__main__":
    main()