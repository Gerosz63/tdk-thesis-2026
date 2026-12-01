"""
================================================================================
7T MRI ePVS Deformation Pipeline: Configuration & Multi-Subject Setup
================================================================================
Central configuration defining directory roots, exact file naming rules,
modality templates, mask templates, and physical modeling thresholds.
================================================================================
"""

from pathlib import Path
import os
from enum import Enum

# ==============================================================================
# 1. DIRECTORY ROOTS & MULTI-SUBJECT LAYOUT
# ==============================================================================
PROJECT_DIR = Path(__file__).parent.parent.parent.parent.resolve()  # Thesis path
BASE_DATA_DIR = "" # Path to midspace data
RESULTS_DIR = Path(__file__).parent.resolve() / "output"
REACTION_TIME_CSV_PATH = "" # Path to reaction time csv


DEFAULT_SUBJECT_ID = "ac99"
SUBFOLDER_NAME = "tp1_mid_tp2"

# ==============================================================================
# 2. EXACT INPUT FILENAME SPECIFICATIONS & TEMPLATES
# ==============================================================================
DEFAULT_MODALITY = "T2"
VALID_MODALITIES = ("T1", "T2")

# Modality-specific ANTs SyNOnly deformation field templates
JACOBIAN_TEMPLATE = "tp1_to_tp2_{modality}_SyNOnly_def_gradient_tensor.nii.gz"
DISPLACEMENT_TEMPLATE = "tp1_to_tp2_{modality}_SyNOnly_displacement_field.nii.gz"
LOG_JAC_TEMPLATE = "tp1_to_tp2_{modality}_SyNOnly_log_jac.nii.gz"

# DTI midspace templates (used when --with-dti is enabled)
DTI_FA_TEMPLATE = "tp{tp}_DTI_FA_in_mid.nii.gz"
DTI_MD_TEMPLATE = "tp{tp}_DTI_MD_in_mid.nii.gz"
DTI_V1_TEMPLATE = "tp{tp}_DTI_V1_in_mid.nii.gz"

# Default fallback filenames resolved with DEFAULT_MODALITY
JACOBIAN_FILENAME = JACOBIAN_TEMPLATE.format(modality=DEFAULT_MODALITY)
DISPLACEMENT_FILENAME = DISPLACEMENT_TEMPLATE.format(modality=DEFAULT_MODALITY)
LOG_JAC_FILENAME = LOG_JAC_TEMPLATE.format(modality=DEFAULT_MODALITY)

BRAIN_PARCELLATION_FILENAME = "brain_parcellation_in_mid.nii.gz"

# Mask naming pattern: tp{tp}_unet_seg_{model_type}_{input_type}_in_mid.nii.gz
MASK_TEMPLATE = "tp{tp}_unet_seg_{mask_tag}_in_mid.nii.gz"
DEFAULT_MODEL_TYPE = "Valentin"
DEFAULT_INPUT_TYPE = "sks"
DEFAULT_MASK_TAG = f"{DEFAULT_MODEL_TYPE}_{DEFAULT_INPUT_TYPE}"

# ==============================================================================
# 3. MORPHOMETRIC, SKELETONIZATION & FILTERING THRESHOLDS
# ==============================================================================
MIN_SKELETON_NODES = 2        # Cutoff for sub-resolution noise (< 2 nodes cannot define an edge)
HOOK_MAX_COS_ANGLE = 0.5      # Excises hooks bending sharper than 60° (cos theta < 0.5)
SPLINE_EVAL_POINTS = 32       # Resampling resolution per branch segment
EDT_SEARCH_RADIUS = 2         # Radius for sub-voxel line-of-sight centroid refinement
VOXEL_SUBSAMPLE_STRIDE = 1    # Full spatial density: 1 = evaluate all lumen voxels

# Lower bound epsilon for vessel reliability weights w_i in [WEIGHT_MIN_EPSILON, 1.0]:
# w_i = eps + (1 - eps) * 0.5 * (V_tilde + L_tilde)
WEIGHT_MIN_EPSILON = 0.10

# ==============================================================================
# 3B. PARALLEL COMPUTING CONFIGURATION
# ==============================================================================
DEFAULT_NUM_WORKERS = max(1, min(8, (os.cpu_count() or 4)))
DEFAULT_SUBJECT_WORKERS = 1

# ==============================================================================
# 4. STRAIN TENSORS
# ==============================================================================

class StrainTensorType(str, Enum):
    """Supported continuum mechanics strain tensor formulations."""
    GREEN_LAGRANGE = "green_lagrange"                   # E = 0.5 * (J^T J - I_3)
    EULERIAN_ALMANSI = "eulerian_almansi"               # e = 0.5 * (I_3 - J^-T J^-1) with pullback X1 = x2 - u(x2)
    HENCKY_LOGARITHMIC = "hencky_logarithmic"           # H = 0.5 * logm(J^T J), where tr(H) == ln(det J)
    BIOT_STRETCH = "biot_stretch"                       # E_Biot = U - I_3 = sqrtm(J^T J) - I_3
    INFINITESIMAL = "infinitesimal"                     # eps = 0.5 * (J + J^T) - I_3
    EULERIAN_BIOT_STRETCH = "eulerian_biot_stretch"     # e_Biot = I_3 - V^-1 = I_3 - sqrtm(J^-T J^-1)


# Default strain tensor formulations per timepoint mask
DEFAULT_TP1_STRAIN_TENSOR = StrainTensorType.BIOT_STRETCH
DEFAULT_TP2_STRAIN_TENSOR = StrainTensorType.EULERIAN_BIOT_STRETCH
DEFAULT_UNION_STRAIN_TENSOR = StrainTensorType.BIOT_STRETCH

# ==============================================================================
# 4. VISUALIZATION DEFAULTS & COLOR PALETTE
# ==============================================================================
COLOR_VALID_SHELL = "#3498db"
COLOR_NOISE_SHELL = "#e74c3c"
COLOR_RAW_SKEL = "#00d2d3"
COLOR_PRUNED_SKEL = "#2ecc71"
COLOR_EXCISED_HOOKS = "#ff3838"
COLOR_EDT_TUBES = "#ff9f43"
COLOR_BRANCH_SPLINES = "#ffd32a"
COLOR_AXIAL_STRAIN = "#00ffff"
COLOR_TRANSVERSE_STRAIN = "#ff007f"
COLOR_LUMEN_STRAIN = "#f6fa00"

SCALE_FACTOR_AXIAL = 1.5
SCALE_FACTOR_TRANSVERSE = 1.5
SCALE_FACTOR_LUMEN = 4.5

RADIUS_RAW_TUBE = 0.035
RADIUS_PRUNED_TUBE = 0.045
RADIUS_HOOK_TUBE = 0.070
RADIUS_EDT_TUBE = 0.040
RADIUS_SPLINE_TUBE = 0.045
RADIUS_HIGHLIGHT_TUBE = 0.080