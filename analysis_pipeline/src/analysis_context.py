"""
================================================================================
7T MRI ePVS Modular Pipeline: Context & Pluggable Base Architecture
================================================================================
Defines the shared SubjectContext data structure and the BaseAnalysisModule
interface, allowing researchers to plug arbitrary new analytical modules into
the processing stream without altering core orchestration logic.
================================================================================
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import nibabel as nib
import numpy as np


@dataclass
class SubjectContext:
    """Holds all validated paths, loaded NIfTI volumes, and shared data for a subject."""
    subject_id: str
    subj_dir: Path
    out_subj_dir: Path
    images_dir: Path
    mask_tag: str
    model_type: str
    input_type: str
    modality: str
    calc_union: bool

    # Resolved input file paths
    tp1_mask_path: Path
    tp2_mask_path: Path
    jacobian_path: Path
    displacement_path: Path
    log_jac_path: Path
    brain_parcellation_path: Path

    # Optional DTI paths and loaded arrays (populated when --with-dti is passed)
    with_dti: bool = False
    tp1_dti_fa_path: Path | None = None
    tp2_dti_fa_path: Path | None = None
    tp1_dti_md_path: Path | None = None
    tp2_dti_md_path: Path | None = None
    tp1_dti_v1_path: Path | None = None
    tp2_dti_v1_path: Path | None = None

    # Parallel execution settings
    num_workers: int = 4

    # Spatial coordinate information
    affine: np.ndarray = field(default_factory=lambda: np.eye(4))
    spacing: tuple = (0.5, 0.5, 0.5)
    voxel_vol: float = 0.125
    grid_shape: tuple = (0, 0, 0)

    # In-memory binary segmentation volumes
    vol_tp1: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.uint8))
    vol_tp2: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.uint8))
    vol_union: np.ndarray | None = None

    # Reference images and auxiliary tensors
    nii_tp1_header: nib.nifti1.Nifti1Header | None = None
    log_jac_data: np.ndarray | None = None
    brain_parcellation_data: np.ndarray | None = None

    # Shared inter-module cache (e.g. deformation field managers, labeled volumes)
    shared_data: dict = field(default_factory=dict)
    
    # Optional longitudinal matching mode (True = warp TP1 labels with SyNOnly before bipartite matching)
    syn_match: bool = False

class BaseAnalysisModule(ABC):
    """Abstract base class for all pluggable analysis modules."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns the unique descriptive identifier of the analysis module."""
        pass

    @abstractmethod
    def run(self, context: SubjectContext) -> dict:
        """Executes analysis on the given subject context.

        Returns a dictionary of summary metrics to be aggregated into the subject
        and cohort-level summary tables.
        """
        pass

    @abstractmethod
    def generate_subject_report(self, context: SubjectContext, results: dict) -> str:
        """Generates and writes the dedicated subject-level Markdown report."""
        pass

    @abstractmethod
    def generate_cohort_summary(
        self,
        cohort_results: list[dict],
        cohort_out_dir: Path,
        aggregation_mode: str = "both",
    ) -> str:
        """Aggregates cohort results (macro, micro, or both) and writes the Markdown report."""
        pass

    def generate_plots(
        self,
        context: SubjectContext | None,
        cohort_results: list[dict] | None,
        images_dir: Path,
        is_cohort: bool = False,
    ) -> list[Path]:
        """Optional hook to render diagrams (PNG/PDF) into the central images folder."""
        return []