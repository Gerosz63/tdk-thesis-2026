import os
from pathlib import Path
import pandas as pd
import pydicom
import io
import os
import re
import sys
import subprocess
from collections import defaultdict
import zipfile
import json
import argparse
from tqdm import tqdm
import shutil as sh

project_dir = Path(__file__).resolve().parent.parent
base_dir = project_dir.parent

zip_folder = project_dir / "zipped"

PVT_sources = [
     zip_folder / "PVT_basline_tp.zip",
     zip_folder / "PVT_night_tps.zip",
     zip_folder / "PVT_last_tp.zip",
     zip_folder / "Daten.zip", 
     zip_folder / "PVT_b2.zip", 
     zip_folder / "Daten2.zip",
     zip_folder / "PVT_data.zip"
]

MRI_sources = [
     # zip_folder / "C04_RESET.zip",
     # zip_folder / "C04_RESET2.zip",
     # zip_folder / "C04_RESET3.zip",
     # zip_folder / "C04_RESET4.zip",
     # zip_folder / "C04_RESET5.zip",
     zip_folder / "C04_RESET6.zip",
     zip_folder / "C04_RESET7.zip",
]

FS_seg_sources = [zip_folder / "results.zip",
                  zip_folder / "results2.zip"]
nnUnet_source = zip_folder / "weights.zip"

outdir = project_dir / "Data"
PVT_out = outdir / "PVT" / "raw"
MRI_out = outdir / "MRI"
nnUnet_out = outdir / "nnUnet"

PVT_out.mkdir(parents=True, exist_ok=True)
MRI_out.mkdir(parents=True, exist_ok=True)
nnUnet_out.mkdir(parents=True, exist_ok=True)


outdir2 = base_dir / "longitudinal_ePVS_analysis" / "sleep_study_data"
NIFTI_out = outdir2 / "7T-segmentations"
FS_out = outdir2 / "7T-FastSurfer"
DTI_out = outdir2 / "7T-DTI"

prep_MRI_source = outdir2 / "7T-processed"

MRI_seqs = {
               "yt_ep2d_dti-ivim_1p5_3x2_ap": "DTI_AP",
               "yt_ep2d_dti-ivim_1p5_3x2_pa": "DTI_PA",
               "hm_fg_mp2_0p7_cs4_6000_fastwe_UNI-DEN": "T1w",
               "hT2w_0p5_spc_fast_TR2000_b1Med_tf80_3x2": "T2w",
}
FS_files = ["orig/001.mgz",
            "aparc.DKTatlas+aseg.deep.mgz"]

def PVT_preprocess():
     for p in PVT_sources:
          with zipfile.ZipFile(p, 'r') as zf:
               for fileinfo in zf.infolist():
                    if fileinfo.filename.lower().endswith(".txt") and fileinfo.filename.lower().__contains__("pvt"):
                         zf.extract(fileinfo, PVT_out / p.name)

def MRI_preprocess():
     for p in tqdm(MRI_sources):
          print(f"Processing {p.name}...")
          with zipfile.ZipFile(p, 'r') as zf:
               series_map = defaultdict(list)
               zipname = p.name.replace(".zip", "/").lower()
               for fileinfo in zf.infolist():
                    if fileinfo.filename.lower().endswith(".dcm") and not fileinfo.filename.lower().startswith("_"):
                         series_dir = os.path.dirname(fileinfo.filename)
                         series_map[series_dir].append(fileinfo)
               print(f"Found {len(series_map)} series in {p.name}.")
               for series_dir, files in series_map.items():
                    sample_file = files[0]
                    
                    with zf.open(sample_file) as dcm_bytes:
                         try:
                              ds = pydicom.dcmread(
                                   io.BytesIO(dcm_bytes.read()), 
                                   stop_before_pixels=True
                              )
                         except Exception as e:
                              print(f"Skipping {series_dir}: unable to parse DICOM header ({e})")
                              continue

                    series_desc = getattr(ds, "SeriesDescription", "")
                    
                    if series_desc in MRI_seqs.keys():
                         print(f"[MATCH] Extracting: {series_dir} -> '{series_desc}' ({len(files)} slices)")
                         is_DTI = "DTI" in MRI_seqs[series_desc]
                         for f in files:
                              if is_DTI:
                                   target_path = MRI_out / Path("/".join(f.filename.split("/")[2:5]) + f"_{MRI_seqs[series_desc]}") / f"{f.filename.split("/")[-1]}"
                              else:
                                   target_path = MRI_out / Path("/".join(f.filename.split("/")[2:4])) / f"{MRI_seqs[series_desc]}.dcm"
                              if target_path.exists():
                                   print("[SKIP] File already exists!")
                                   continue
                              target_path.parent.mkdir(parents=True, exist_ok=True)

                              with zf.open(f) as src, open(target_path, "wb") as dst:
                                   dst.write(src.read())
                    else:
                         print(f"[SKIP]  {series_dir} -> '{series_desc}'")

ENDS_MAP = {
     "AP_NII": "AP.nii.gz",
     "AP_bvec": "AP.bvec",
     "AP_bval": "AP.bval",
     "AP_json": "AP.json",
     "PA_NII": "PA.nii.gz",
     "PA_bvec": "PA.bvec",
     "PA_bval": "PA.bval",
     "PA_json": "PA.json",
}

def DTI_preprocessing():
     TP_folders = [(tp.name, tp) for subj in NIFTI_out.iterdir() if not subj.name.startswith(".") for tp in subj.iterdir()]
     for (name, fpath) in tqdm(TP_folders):
          print("=" * 60)
          print(f"Processing {name}...")
          if not fpath.exists():
               print(f"[ERR] Folder does not exists at: {fpath}!")
          if not fpath.is_dir():
               print(f"[ERR] Path point into a nondirectory object!")

          outp = DTI_out / fpath.parent.name / fpath.name
          outp.mkdir(parents=True, exist_ok=True)
          for appa in fpath.iterdir():
               dti_paths = {}
               if not appa.is_dir():
                    continue
               NII_P = appa.glob("*.nii.gz").__next__()
               bvec_P = appa.glob("*.bvec").__next__()
               bval_P = appa.glob("*.bval").__next__()
               json_P = appa.glob("*.json").__next__()
               ps = list([NII_P, bvec_P, bval_P, json_P])
               for e in ps:
                    if not e.exists():
                         print(f"[ERR] Missing file(s): {e}")
                         exit(0)
                    else:
                         print(e)
               
               with open(json_P, 'r', encoding='utf-8') as f:
                    dti_json = json.load(f)
               j = dti_json.get("PhaseEncodingDirection", None)
               if j is None:
                    print("[ERR] j is NONE!")
               if "PHASE" in dti_json.get("ImageType",[]):
                    print("[INFO] Phase file")
                    NII_P.unlink(True)
                    bvec_P.unlink(True)
                    bval_P.unlink(True)
                    json_P.unlink(True)
                    appa.rmdir()
                    continue

               if "-" in j:
                    print("[INFO] AP file")
                    dti_paths["AP_NII"] = NII_P
                    dti_paths["AP_bvec"] = bvec_P
                    dti_paths["AP_bval"] = bval_P
                    dti_paths["AP_json"] = json_P
               else:
                    print("[INFO] PA file")
                    dti_paths["PA_NII"] = NII_P
                    dti_paths["PA_bvec"] = bvec_P
                    dti_paths["PA_bval"] = bval_P
                    dti_paths["PA_json"] = json_P

               for k, v in dti_paths.items():
                    sh.move(v, outp / f"dti_{ENDS_MAP[k]}")
               appa.rmdir()
          print("=" * 60)


def windows_to_wsl_path(windows_path: Path | str) -> str:
    """
    Converts a standard Windows path (C:/...) to a WSL path (/mnt/c/...).
    """
    abs_path = os.path.abspath(windows_path).replace("\\", "/")
    if ":" in abs_path:
        drive, rest = abs_path.split(":", 1)
        return f"/mnt/{drive.lower()}{rest}"
    return abs_path

def run_dcm2niix_in_wsl(dicom_input: Path,
    output_dir: Path,
    is_dti_dir: bool = False,
    output_prefix: str | None = None,
) -> None:
     """
     Executes dcm2niix inside WSL using Windows subprocess.
     """
     output_dir.mkdir(parents=True, exist_ok=True)

     wsl_input = windows_to_wsl_path(dicom_input)
     wsl_output = windows_to_wsl_path(output_dir)

     filename_fmt = output_prefix if output_prefix else ("%s_%d" if is_dti_dir else "%p")

     command = ["wsl.exe", "dcm2niix"]
     if not is_dti_dir:
          command.extend(["-s", "y"])
     command.extend([
          "-b", "y",
          "-z", "y",
          "-f", filename_fmt,
          "-o", wsl_output,
          wsl_input,
     ])

     try:
          subprocess.run(command, capture_output=True, text=True, check=True)
          print(f"[OK] {dicom_input.name} -> {output_dir}")
     except subprocess.CalledProcessError as e:
          print(f"\n[ERROR] dcm2niix failed for {dicom_input}", file=sys.stderr)
          print("STDERR:\n", e.stderr, file=sys.stderr)
          print("STDOUT:\n", e.stdout, file=sys.stderr)


def convert_dicom_to_nifti(skip_existing: bool = True):
     items = [
          (patient, tp, entry)
          for patient in sorted(MRI_out.iterdir())
          if patient.is_dir() and not patient.name.startswith(".")
          for tp in sorted(patient.iterdir())
          if tp.is_dir() and not tp.name.startswith(".")
          for entry in sorted(tp.iterdir())
          if not entry.name.startswith(".") and (entry.is_dir() or entry.suffix.lower() == ".dcm")
     ]

     for patient, tp, entry in tqdm(items, desc="Converting DICOMs"):
          is_dti_dir = entry.is_dir()
          outdir = NIFTI_out / patient.name / tp.name
          if is_dti_dir:
               outdir = outdir / entry.name

          if skip_existing and outdir.exists():
               if is_dti_dir and any(outdir.glob("*.nii.gz")):
                    continue
               if not is_dti_dir and (outdir / f"{entry.stem}.nii.gz").exists():
                    continue

          run_dcm2niix_in_wsl(
               dicom_input=entry,
               output_dir=outdir,
               is_dti_dir=is_dti_dir,
               output_prefix=None,
          )

def DTI_rename():
     for subj in DTI_out.iterdir():
          for tp in subj.iterdir():
               for f in tp.iterdir():
                    n = f.name.replace("nii", "nii.gz")
                    sh.move(f, f.parent / n)

def main():
     parser = argparse.ArgumentParser(description="Preprocessing CLIs")
     subparsers = parser.add_subparsers(dest="command", required=True)

     # PVT command
     p_pvt = subparsers.add_parser("PVT", help="Preprocess PVT data: extract text files from zip and organize them.")
     p_pvt.set_defaults(func=PVT_preprocess)

     # MRI command
     p_mri = subparsers.add_parser("MRI", help="Preprocess MRI data: extract DICOM files from zip and organize them.")
     p_mri.set_defaults(func=MRI_preprocess)

     # convert DICOM to NIfTI command
     p_dcm2niix = subparsers.add_parser("MRI-NIFTII", help="Convert DICOM files to NIfTI format.")
     p_dcm2niix.set_defaults(func=convert_dicom_to_nifti)

     # preprocess DTI image to fsl preprocession ready format
     p_dti = subparsers.add_parser("DTI", help="Preprocess DTI data")
     p_dti.set_defaults(func=DTI_preprocessing)

     p_dti_rename = subparsers.add_parser("DTI-RENAME", help="Rename")
     p_dti_rename.set_defaults(func=DTI_rename)

     args = parser.parse_args()
     args.func()

if __name__ == "__main__":
     main()