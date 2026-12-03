#!/usr/bin/env python3
"""
Voxel-Based Morphometry (VBM) Analysis Workflow

Performs group-level statistical analysis of brain structure using tissue probability maps.
Follows FSL VBM-style analysis with spatial normalization, optional modulation, and smoothing.

VBM Workflow:
1. Subject-level preparation:
   - Use tissue segmentation from anatomical preprocessing
   - Normalize tissue maps to MNI152 template space
   - Optional: Modulate by Jacobian determinant to preserve volume
   - Smooth normalized maps (typically 2-8mm FWHM)

2. Group-level analysis:
   - Create design matrix from participant demographics
   - Run FSL randomise for voxel-wise statistics
   - Generate cluster reports with anatomical localization

Usage:
    # Prepare subject data (using design matrix subject list - RECOMMENDED)
    python vbm_workflow.py prepare \
        --derivatives-dir /study/derivatives \
        --subject-list /study/designs/vbm/subject_list.txt \
        --output-dir /study/analysis/vbm \
        --tissue GM \
        --smooth-fwhm 4

    # Or specify subjects manually
    python vbm_workflow.py prepare \
        --derivatives-dir /study/derivatives \
        --subjects sub-001 sub-002 ... \
        --output-dir /study/analysis/vbm \
        --tissue GM \
        --smooth-fwhm 4

    # Run group statistics
    python vbm_workflow.py analyze \
        --vbm-dir /study/analysis/vbm \
        --participants /study/participants.tsv \
        --design age+sex \
        --contrasts age_positive,age_negative

Or from Python:
    from neurovrai.analysis.anat.vbm_workflow import prepare_vbm_data, run_vbm_analysis

    # Prepare data
    prepare_vbm_data(
        subjects=['sub-001', 'sub-002', ...],
        derivatives_dir=Path('/study/derivatives'),
        output_dir=Path('/study/analysis/vbm'),
        tissue_type='GM',
        smooth_fwhm=4.0
    )

    # Run analysis
    run_vbm_analysis(
        vbm_dir=Path('/study/analysis/vbm'),
        participants_file=Path('/study/participants.tsv'),
        formula='age + sex',
        contrasts={'age_positive': [1, 0, 0]}
    )
"""

import logging
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Union, Tuple
import pandas as pd
import numpy as np

import nibabel as nib
from nipype.interfaces import fsl
from nipype.pipeline import engine as pe
from nipype.interfaces.utility import IdentityInterface, Function

# Design matrices now generated separately with generate_design_matrices.py
from neurovrai.analysis.stats.randomise_wrapper import run_randomise
from neurovrai.analysis.stats.nilearn_glm import run_second_level_glm, summarize_glm_results

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def identify_atropos_tissue(
    seg_dir: Path,
    t1w_file: Path,
    tissue_type: str
) -> Optional[Path]:
    """
    Identify which Atropos POSTERIOR file corresponds to the requested tissue type.

    Atropos with K-means initialization produces posteriors in arbitrary order.
    This function identifies tissues based on mean intensity in the original T1w image:
    - CSF: lowest intensity
    - GM: intermediate intensity
    - WM: highest intensity

    Args:
        seg_dir: Segmentation directory with POSTERIOR_*.nii.gz files
        t1w_file: Original T1w brain image
        tissue_type: Requested tissue ('GM', 'WM', or 'CSF')

    Returns:
        Path to the correct POSTERIOR file, or None if identification fails
    """
    try:
        # Load T1w image
        t1w_img = nib.load(t1w_file)
        t1w_data = t1w_img.get_fdata()

        # Load all posteriors and calculate mean T1w intensity
        posteriors = {}
        for post_file in sorted(seg_dir.glob('POSTERIOR_*.nii.gz')):
            post_img = nib.load(post_file)
            post_data = post_img.get_fdata()

            # Calculate weighted mean intensity (posterior probability * T1w intensity)
            masked_intensity = t1w_data * post_data
            mean_intensity = np.sum(masked_intensity) / (np.sum(post_data) + 1e-10)

            posteriors[post_file] = mean_intensity

        # Sort by mean intensity
        sorted_posteriors = sorted(posteriors.items(), key=lambda x: x[1])

        # Assign tissue types (CSF=lowest, GM=middle, WM=highest)
        if len(sorted_posteriors) >= 3:
            tissue_map = {
                'CSF': sorted_posteriors[0][0],  # Lowest intensity
                'GM': sorted_posteriors[1][0],   # Middle intensity
                'WM': sorted_posteriors[2][0]    # Highest intensity
            }

            logger.debug(f"Identified tissues in {seg_dir.name}:")
            for tissue, post_file in tissue_map.items():
                intensity = posteriors[post_file]
                logger.debug(f"  {tissue}: {post_file.name} (intensity: {intensity:.2f})")

            return tissue_map.get(tissue_type)

    except Exception as e:
        logger.warning(f"Failed to identify Atropos tissues: {e}")
        return None

    return None


def normalize_tissue_map(
    tissue_file: Path,
    reference: Path,
    transform_file: Path,
    output_file: Path,
    modulate: bool = False
) -> Path:
    """
    Normalize tissue probability map to standard space

    Args:
        tissue_file: Subject's tissue probability map (e.g., GM)
        reference: Reference template (e.g., MNI152 T1)
        transform_file: Warp field from anatomical preprocessing
        output_file: Output normalized tissue map
        modulate: Whether to modulate by Jacobian (preserves volume)

    Returns:
        Path to normalized tissue map
    """
    logger.info(f"Normalizing {tissue_file.name}...")

    # Detect transform format and use appropriate tool
    if transform_file.suffix == '.h5':
        # Use ANTs for .h5 composite transforms
        from nipype.interfaces import ants

        apply_transform = ants.ApplyTransforms()
        apply_transform.inputs.input_image = str(tissue_file)
        apply_transform.inputs.reference_image = str(reference)
        apply_transform.inputs.transforms = [str(transform_file)]
        apply_transform.inputs.interpolation = 'Linear'
        apply_transform.inputs.output_image = str(output_file)

        result = apply_transform.run()

    else:
        # Use FSL for .nii.gz warp fields
        applywarp = fsl.ApplyWarp()
        applywarp.inputs.in_file = str(tissue_file)
        applywarp.inputs.ref_file = str(reference)
        applywarp.inputs.field_file = str(transform_file)
        applywarp.inputs.out_file = str(output_file)
        applywarp.inputs.output_type = 'NIFTI_GZ'

        if modulate:
            # Modulate by Jacobian determinant to preserve volume
            applywarp.inputs.premat = None  # Use warp field directly
            # Note: FSL's applywarp doesn't have direct modulation
            # For proper modulation, need to compute Jacobian separately
            logger.warning("Modulation requested but not fully implemented - using standard warping")

        result = applywarp.run()

    logger.info(f"  ✓ Created: {output_file}")
    return Path(output_file)


def smooth_tissue_map(
    tissue_file: Path,
    output_file: Path,
    fwhm: float = 4.0
) -> Path:
    """
    Smooth tissue probability map

    Args:
        tissue_file: Input tissue map
        output_file: Output smoothed map
        fwhm: Full-width half-maximum of Gaussian kernel (mm)

    Returns:
        Path to smoothed tissue map
    """
    logger.info(f"Smoothing {tissue_file.name} (FWHM={fwhm}mm)...")

    # Convert FWHM to sigma for fslmaths -s
    # sigma = FWHM / (2 * sqrt(2 * ln(2)))
    import math
    sigma = fwhm / (2 * math.sqrt(2 * math.log(2)))

    # Use fslmaths for smoothing (more direct control)
    from nipype.interfaces import fsl
    smooth = fsl.ImageMaths()
    smooth.inputs.in_file = str(tissue_file)
    smooth.inputs.op_string = f'-s {sigma:.4f}'
    smooth.inputs.out_file = str(output_file)
    smooth.inputs.output_type = 'NIFTI_GZ'

    result = smooth.run()

    logger.info(f"  ✓ Created: {output_file}")
    return Path(output_file)


def prepare_vbm_data(
    subjects: List[str],
    derivatives_dir: Path,
    output_dir: Path,
    tissue_type: str = 'GM',
    smooth_fwhm: float = 4.0,
    modulate: bool = False,
    reference: Optional[Path] = None,
    mask: Optional[Path] = None
) -> Dict:
    """
    Prepare tissue probability maps for VBM analysis

    Args:
        subjects: List of subject IDs
        derivatives_dir: Base derivatives directory
        output_dir: Output directory for prepared VBM data
        tissue_type: Tissue type to analyze ('GM', 'WM', or 'CSF')
        smooth_fwhm: Smoothing kernel FWHM in mm (0 = no smoothing)
        modulate: Whether to modulate by Jacobian (preserves volume)
        reference: Reference template (default: MNI152 2mm)
        mask: Group mask (will be created if not provided)

    Returns:
        Dictionary with preparation results

    Outputs:
        {output_dir}/
            subjects/
                {subject}_tissue_mni.nii.gz - Normalized tissue maps
                {subject}_tissue_mni_smooth.nii.gz - Smoothed normalized maps
            merged_tissue.nii.gz - 4D merged volume for all subjects
            subject_list.txt - List of subjects included
            group_mask.nii.gz - Group mask
            vbm_info.json - Analysis metadata
    """
    output_dir = Path(output_dir)
    subjects_dir = output_dir / 'subjects'
    subjects_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = output_dir / f"vbm_preparation_{timestamp}.log"

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    logger.info("=" * 80)
    logger.info("VBM DATA PREPARATION")
    logger.info("=" * 80)
    logger.info(f"Subjects: {len(subjects)}")
    logger.info(f"Tissue type: {tissue_type}")
    logger.info(f"Smoothing: {smooth_fwhm}mm FWHM")
    logger.info(f"Modulation: {modulate}")
    logger.info(f"Output: {output_dir}")
    logger.info("")

    # Map tissue type to segmentation file
    # Support:
    # 1. Standardized names (from standardize_atropos_tissues.py)
    # 2. FSL FAST (pve_*.nii.gz) - fixed ordering
    # 3. ANTs Atropos (POSTERIOR_*.nii.gz) - requires auto-identification
    tissue_map_standard = {
        'GM': 'gm.nii.gz',
        'WM': 'wm.nii.gz',
        'CSF': 'csf.nii.gz'
    }

    tissue_map_fast = {
        'GM': 'pve_1.nii.gz',  # Grey matter
        'WM': 'pve_2.nii.gz',  # White matter
        'CSF': 'pve_0.nii.gz'  # CSF
    }

    if tissue_type not in tissue_map_fast:
        raise ValueError(f"Unknown tissue type: {tissue_type}. Must be one of {list(tissue_map_fast.keys())}")

    # Set defaults
    if reference is None:
        reference = Path('/usr/local/fsl/data/standard/MNI152_T1_2mm.nii.gz')
        logger.info(f"Using default reference: {reference}")

    # Process each subject
    processed_files = []
    missing_subjects = []
    failed_subjects = []

    for subject in subjects:
        logger.info(f"\n{'=' * 40}")
        logger.info(f"Processing: {subject}")
        logger.info('=' * 40)

        try:
            # Locate tissue probability map from anatomical preprocessing
            # Try in order of preference: standardized names, FAST, Atropos
            seg_dir = derivatives_dir / subject / 'anat' / 'segmentation'
            tissue_file = None

            # 1. Try standardized naming (gm.nii.gz, wm.nii.gz, csf.nii.gz)
            tissue_file_standard = seg_dir / tissue_map_standard[tissue_type]
            if tissue_file_standard.exists():
                tissue_file = tissue_file_standard
                logger.info(f"  Found tissue file (standardized): {tissue_file.name}")

            # 2. Try FSL FAST (has fixed ordering: pve_0=CSF, pve_1=GM, pve_2=WM)
            elif (seg_dir / tissue_map_fast[tissue_type]).exists():
                tissue_file = seg_dir / tissue_map_fast[tissue_type]
                logger.info(f"  Found tissue file (FAST): {tissue_file.name}")

            # 3. Try Atropos with automatic tissue identification
            elif seg_dir.exists() and any(seg_dir.glob('POSTERIOR_*.nii.gz')):
                # Find the original T1w brain file for intensity-based identification
                t1w_brain = derivatives_dir / subject / 'anat' / 'brain.nii.gz'
                if not t1w_brain.exists():
                    # Try alternative naming
                    t1w_brain = derivatives_dir / subject / 'anat' / 'T1w_brain.nii.gz'

                if t1w_brain.exists():
                    logger.info(f"  Identifying Atropos tissue posteriors...")
                    tissue_file = identify_atropos_tissue(seg_dir, t1w_brain, tissue_type)

                    if tissue_file and tissue_file.exists():
                        logger.info(f"  Found tissue file (Atropos): {tissue_file.name}")
                    else:
                        logger.warning(f"  ✗ Could not identify {tissue_type} posterior in Atropos output")
                        missing_subjects.append(subject)
                        continue
                else:
                    logger.warning(f"  ✗ T1w brain file not found for tissue identification: {t1w_brain}")
                    missing_subjects.append(subject)
                    continue

            if tissue_file is None or not tissue_file.exists():
                logger.warning(f"  ✗ Tissue file not found (tried both FAST and Atropos)")
                logger.warning(f"    FAST: {seg_dir / tissue_map_fast[tissue_type]}")
                logger.warning(f"    Atropos: {seg_dir / 'POSTERIOR_*.nii.gz'}")
                missing_subjects.append(subject)
                continue

            # Locate transform (warp field) from anatomical preprocessing
            # Check standardized location first, then fall back to legacy locations
            study_root = derivatives_dir.parent if (derivatives_dir.parent / 'transforms').exists() else derivatives_dir
            possible_transforms = [
                # Standardized naming convention (check first)
                study_root / 'transforms' / subject / 't1w-mni-composite.h5',
                study_root / 'transforms' / subject / 't1w-mni-warp.nii.gz',
                # Legacy naming conventions
                study_root / 'transforms' / subject / 'T1w_to_MNI152_composite.h5',
                study_root / 'transforms' / subject / 'T1w_to_MNI152_warp.nii.gz',
                derivatives_dir / subject / 'anat' / 'transforms' / 'ants_Composite.h5',
                derivatives_dir / subject / 'anat' / 'transforms' / 'highres2standard_warp.nii.gz',
                derivatives_dir / subject / 'anat' / 'highres2standard_warp.nii.gz',
            ]

            transform_file = None
            for tf in possible_transforms:
                if tf.exists():
                    transform_file = tf
                    logger.info(f"  Found transform: {tf}")
                    break

            if transform_file is None:
                logger.warning(f"  ✗ Transform not found for {subject}")
                logger.warning(f"    Tried: {[str(tf) for tf in possible_transforms[:3]]}")
                missing_subjects.append(subject)
                continue

            # Normalize tissue map to MNI space
            normalized_file = subjects_dir / f"{subject}_{tissue_type}_mni.nii.gz"
            normalize_tissue_map(
                tissue_file=tissue_file,
                reference=reference,
                transform_file=transform_file,
                output_file=normalized_file,
                modulate=modulate
            )

            # Smooth if requested
            if smooth_fwhm > 0:
                smoothed_file = subjects_dir / f"{subject}_{tissue_type}_mni_smooth.nii.gz"
                smooth_tissue_map(
                    tissue_file=normalized_file,
                    output_file=smoothed_file,
                    fwhm=smooth_fwhm
                )
                final_file = smoothed_file
            else:
                final_file = normalized_file

            processed_files.append(str(final_file))
            logger.info(f"  ✓ {subject} complete")

        except Exception as e:
            logger.error(f"  ✗ Failed to process {subject}: {e}", exc_info=True)
            failed_subjects.append(subject)

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("PROCESSING SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Processed: {len(processed_files)}/{len(subjects)}")
    logger.info(f"Missing data: {len(missing_subjects)}")
    logger.info(f"Failed: {len(failed_subjects)}")

    if len(processed_files) < 2:
        raise ValueError(f"Need at least 2 subjects for VBM analysis, only processed {len(processed_files)}")

    # Merge into 4D volume
    logger.info("\nMerging tissue maps...")
    merged_file = output_dir / f"merged_{tissue_type}.nii.gz"

    merge = fsl.Merge()
    merge.inputs.in_files = processed_files
    merge.inputs.dimension = 't'
    merge.inputs.merged_file = str(merged_file)
    merge.inputs.output_type = 'NIFTI_GZ'
    merge.run()

    logger.info(f"✓ Created 4D merged volume: {merged_file}")

    # Create group mask if not provided
    if mask is None:
        logger.info("\nCreating group mask...")
        mask = output_dir / 'group_mask.nii.gz'

        # Create mask by thresholding mean image
        maths = fsl.ImageMaths()
        maths.inputs.in_file = str(merged_file)
        maths.inputs.op_string = '-Tmean -thr 0.1 -bin'
        maths.inputs.out_file = str(mask)
        maths.inputs.output_type = 'NIFTI_GZ'
        maths.run()

        logger.info(f"✓ Created group mask: {mask}")

    # Save subject list
    subject_list_file = output_dir / 'subject_list.txt'
    with open(subject_list_file, 'w') as f:
        for i, pf in enumerate(processed_files):
            subject_id = subjects[i] if i < len(subjects) else f"subject_{i}"
            f.write(f'{subject_id}\t{pf}\n')

    # Save metadata
    vbm_info = {
        'timestamp': timestamp,
        'n_subjects': len(processed_files),
        'tissue_type': tissue_type,
        'smooth_fwhm': smooth_fwhm,
        'modulate': modulate,
        'reference': str(reference),
        'merged_file': str(merged_file),
        'mask_file': str(mask),
        'subject_list': str(subject_list_file),
        'processed_subjects': [Path(f).stem.split('_')[0] for f in processed_files],
        'missing_subjects': missing_subjects,
        'failed_subjects': failed_subjects
    }

    info_file = output_dir / 'vbm_info.json'
    with open(info_file, 'w') as f:
        json.dump(vbm_info, f, indent=2)

    logger.info("\n" + "=" * 80)
    logger.info("VBM DATA PREPARATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Merged data: {merged_file}")
    logger.info(f"Group mask: {mask}")
    logger.info(f"Metadata: {info_file}")
    logger.info(f"Log: {log_file}")
    logger.info("=" * 80 + "\n")

    return vbm_info


def run_vbm_analysis(
    vbm_dir: Path,
    design_dir: Path,
    method: str = 'randomise',
    n_permutations: int = 5000,
    tfce: bool = True,
    cluster_threshold: float = 0.95,
    z_threshold: float = 2.3,
    analysis_name: Optional[str] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
) -> Dict:
    """
    Run group-level VBM statistical analysis using pre-generated design matrices

    Args:
        vbm_dir: Directory containing prepared VBM data (from prepare_vbm_data)
        design_dir: Directory containing pre-generated design.mat, design.con, and participants file
                   (generated by generate_design_matrices.py)
        method: Statistical method ('randomise', 'glm', or 'both')
        n_permutations: Number of permutations for randomise
        tfce: Use Threshold-Free Cluster Enhancement (randomise only)
        cluster_threshold: Cluster significance threshold (default: 0.95 = p<0.05 for randomise)
        z_threshold: recorded only: the GLM maps are thresholded by FDR and Bonferroni at alpha 0.05
        analysis_name: the analysis's name in its id, anat/vbm/<name> (default: the tissue)
        title, description: the analysis folder's (randomise; written when the design has its
            record, design.json)

    Returns:
        Dictionary with analysis results

    Outputs:
        {vbm_dir}/stats/
            design.mat, design.con - Copied from design_dir
            randomise_output/ - Statistical maps from randomise (if method='randomise' or 'both')
            glm_output/ - Statistical maps from GLM (if method='glm' or 'both')
            cluster_reports/ - Cluster tables and visualizations
    """
    # Validate method
    valid_methods = ['randomise', 'glm', 'both']
    if method not in valid_methods:
        raise ValueError(f"Invalid method '{method}'. Must be one of: {valid_methods}")
    vbm_dir = Path(vbm_dir)
    stats_dir = vbm_dir / 'stats'
    stats_dir.mkdir(exist_ok=True)

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = stats_dir / f"vbm_analysis_{timestamp}.log"

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    logger.info("=" * 80)
    logger.info("VBM GROUP ANALYSIS")
    logger.info("=" * 80)

    # Load pre-generated design matrices from design_dir
    logger.info("\n" + "=" * 80)
    logger.info("LOADING PRE-GENERATED DESIGN MATRICES")
    logger.info("=" * 80)
    logger.info(f"Design directory: {design_dir}")

    design_dir = Path(design_dir)
    source_design_mat = design_dir / 'design.mat'
    source_design_con = design_dir / 'design.con'
    source_design_summary = design_dir / 'design_summary.json'
    participants_file = design_dir / 'participants_matched.tsv'

    # Validate design files exist
    if not source_design_mat.exists():
        raise FileNotFoundError(f"Design matrix not found: {source_design_mat}")
    if not source_design_con.exists():
        raise FileNotFoundError(f"Contrast file not found: {source_design_con}")
    if not participants_file.exists():
        raise FileNotFoundError(f"Participants file not found: {participants_file}")

    # Load design summary
    if source_design_summary.exists():
        with open(source_design_summary, 'r') as f:
            design_summary = json.load(f)
        logger.info("✓ Design summary loaded:")
        for key in ('n_subjects', 'n_predictors', 'columns', 'contrasts'):
            if key in design_summary:
                logger.info(f"    {key}: {design_summary[key]}")
    else:
        design_summary = {}
        logger.warning(f"Design summary not found: {source_design_summary}")

    # Load VBM metadata
    info_file = vbm_dir / 'vbm_info.json'
    if not info_file.exists():
        raise FileNotFoundError(f"VBM info file not found: {info_file}. Run prepare_vbm_data first.")

    with open(info_file) as f:
        vbm_info = json.load(f)

    merged_file = Path(vbm_info['merged_file'])
    mask_file = Path(vbm_info['mask_file'])
    processed_subjects = vbm_info['processed_subjects']

    logger.info(f"\nInput data: {merged_file}")
    logger.info(f"Mask: {mask_file}")
    logger.info(f"Subjects: {len(processed_subjects)}")
    logger.info("")

    # Load participant demographics
    participants_df = pd.read_csv(participants_file, sep='\t')

    # Filter to processed subjects
    participants_df = participants_df[participants_df['participant_id'].isin(processed_subjects)]
    participants_df = participants_df.set_index('participant_id')
    participants_df = participants_df.loc[processed_subjects]  # Ensure same order

    logger.info(f"Loaded demographics for {len(participants_df)} subjects")

    # Validate design alignment with MRI data using validation utility
    from neurovrai.analysis.utils.design_validation import validate_design_alignment
    
    validation_result = validate_design_alignment(
        design_dir=design_dir,
        mri_files=[merged_file],  # 4D merged file
        subject_ids=processed_subjects,
        analysis_type="VBM"
    )

    logger.info(f"✓ Design validation passed: {validation_result['n_subjects']} subjects aligned")

    # Copy design files to stats directory
    design_mat_file = stats_dir / 'design.mat'
    design_con_file = stats_dir / 'design.con'
    design_summary_file = stats_dir / 'design_summary.json'

    shutil.copy(source_design_mat, design_mat_file)
    shutil.copy(source_design_con, design_con_file)
    if source_design_summary.exists():
        shutil.copy(source_design_summary, design_summary_file)
    if (design_dir / 'design.json').exists():   # the design's record
        shutil.copy(design_dir / 'design.json', stats_dir / 'design.json')

    # The design as matrices, with its column and contrast names (design.json, then
    # design_summary.json, then design.con). Until 2026-12-03 design_mat, column_names,
    # contrasts and formula were used below without being defined, so the run failed after
    # randomise.
    from neurovrai.analysis.stats.design_record import read_vest
    from neurovrai.analysis.stats.readout import design_names
    design_mat, _ = read_vest(design_mat_file)
    contrast_matrix, _ = read_vest(design_con_file)
    column_names, contrast_names = design_names(design_dir, design_mat.shape[1], contrast_matrix.shape[0])
    contrasts = dict(zip(contrast_names, contrast_matrix))
    formula = design_summary.get('formula')

    logger.info(f"✓ Copied design files to stats directory:")
    logger.info(f"    - {design_mat_file}")
    logger.info(f"    - {design_con_file}")
    if source_design_summary.exists():
        logger.info(f"    - {design_summary_file}")

    # Initialize results
    randomise_result = None
    glm_result = None

    # Run statistical analysis (randomise and/or GLM)
    if method in ['randomise', 'both']:
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING RANDOMISE (Nonparametric)")
        logger.info("=" * 80)

        randomise_dir = stats_dir / 'randomise_output'
        randomise_dir.mkdir(exist_ok=True)

        randomise_result = run_randomise(
            input_file=merged_file,
            design_mat=design_mat_file,
            contrast_con=design_con_file,
            mask=mask_file,
            output_dir=randomise_dir,
            n_permutations=n_permutations,
            tfce=tfce,
            tfce_2d=False  # volumetric data: 3-D TFCE
        )

        logger.info(f"✓ Randomise complete: {randomise_dir}")

    if method in ['glm', 'both']:
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING GLM (Nilearn SecondLevelModel)")
        logger.info("=" * 80)

        glm_dir = stats_dir / 'glm_output'
        glm_dir.mkdir(exist_ok=True)

        # Split 4D merged file into individual 3D subject files
        merged_img = nib.load(str(merged_file))
        merged_data = merged_img.get_fdata()
        n_subjects = merged_data.shape[-1]

        subject_files = []
        for i in range(n_subjects):
            subject_data = merged_data[..., i]
            subject_img = nib.Nifti1Image(subject_data, merged_img.affine, merged_img.header)
            subject_file = glm_dir / f'subject_{i:03d}.nii.gz'
            nib.save(subject_img, str(subject_file))
            subject_files.append(subject_file)

        logger.info(f"Split merged file into {len(subject_files)} subject maps")

        # Create design matrix DataFrame for nilearn
        design_df = pd.DataFrame(design_mat, columns=column_names)

        # Run nilearn GLM
        glm_result = run_second_level_glm(
            input_files=subject_files,
            design_matrix=design_df,
            contrasts=contrasts,
            output_dir=glm_dir,
            mask=mask_file,
            smoothing_fwhm=None,  # Already smoothed
            n_jobs=-1
        )

        # Summarize with multiple comparison corrections
        glm_summary = summarize_glm_results(
            glm_results=glm_result,
            output_dir=glm_dir,
            alpha=0.05,
            corrections=['fdr', 'bonferroni']
        )

        logger.info(f"✓ GLM complete: {glm_dir}")

    # Generate cluster reports for randomise results (if available)
    cluster_results = {}

    if randomise_result:
        logger.info("\n" + "=" * 80)
        logger.info("GENERATING CLUSTER REPORTS (Randomise)")
        logger.info("=" * 80)

        cluster_reports_dir = stats_dir / 'cluster_reports_randomise'
        cluster_reports_dir.mkdir(exist_ok=True)

        # Import enhanced cluster reporting (with atlas localization)
        from neurovrai.analysis.stats.enhanced_cluster_report import create_enhanced_cluster_report

        for idx, contrast_name in enumerate(contrasts.keys(), start=1):
            logger.info(f"\nProcessing contrast: {contrast_name}")

            # Find corresponding statistical maps
            stat_map = randomise_dir / f"randomise_tstat{idx}.nii.gz"
            corrp_map = randomise_dir / f"randomise_tfce_corrp_tstat{idx}.nii.gz"

            if not stat_map.exists() or not corrp_map.exists():
                logger.warning(f"  Statistical maps not found for {contrast_name}")
                continue

            # Create enhanced cluster report with visualization
            try:
                report = create_enhanced_cluster_report(
                    stat_map=stat_map,
                    corrp_map=corrp_map,
                    threshold=1.0 - cluster_threshold,  # Convert to p-value (e.g., 0.95 -> 0.05)
                    output_dir=cluster_reports_dir,
                    contrast_name=contrast_name,
                    max_clusters=10,  # Top 10 clusters
                    liberal_threshold=0.7,  # p<0.3 for exploratory view
                    background_image=None  # Will use MNI152 T1 template
                )
                cluster_results[contrast_name] = report
                logger.info(f"  ✓ Report: {report.get('report_html', 'N/A')}")

            except Exception as e:
                logger.error(f"  ✗ Failed to create report: {e}", exc_info=True)

    # The analysis folder for the results specification (randomise): tables always; with
    # neurovrai[results], also column dictionaries, analysis.json and provenance.json
    results_report = None
    if randomise_result:
        import os
        from neurovrai.analysis import results as R
        from neurovrai.analysis.stats.readout_results import analysis_id
        tissue = vbm_info['tissue_type']
        fsldir = Path(os.environ.get("FSLDIR", "/usr/local/fsl"))
        # the template the tissue maps were normalised to (prepare_vbm_data's reference)
        reference = Path(vbm_info.get('reference') or '')
        background = (reference if reference.is_file()
                      else fsldir / "data" / "standard" / "MNI152_T1_2mm.nii.gz")

        def regions():
            """Harvard-Oxford names, when the maps are on its 2 mm MNI grid; else none."""
            atlas = R.harvard_oxford(2.0)
            if atlas.parcellation.shape != nib.load(str(mask_file)).shape[:3]:
                logger.warning("Clusters unnamed: the maps are not on Harvard-Oxford's 2 mm MNI grid")
                return None
            return atlas

        results_report = R.write_after_run(
            stats_dir, tissue, R.RandomiseRun(randomise_dir, merged_file),
            design_dir=stats_dir, mask=mask_file, atlas=regions, logger=logger,
            mask_name="brain mask", analysis_id=analysis_id("anat", "vbm", analysis_name or tissue),
            title=title or f"VBM {tissue}", **({"description": description} if description else {}),
            analysis_type="vbm", modality="anat", space=R.FSL_MNI, background=background)

    # Save results summary
    results = {
        'timestamp': timestamp,
        'vbm_dir': str(vbm_dir),
        'n_subjects': len(processed_subjects),
        'tissue_type': vbm_info['tissue_type'],
        'formula': formula,
        'contrasts': list(contrasts.keys()),
        'method': method,
        'design_matrix': str(design_mat_file),
        'design_contrasts': str(design_con_file)
    }

    # Add method-specific results
    if randomise_result:
        results.update({
            'n_permutations': n_permutations,
            'tfce': tfce,
            'randomise_dir': str(randomise_dir),
            'cluster_reports': {k: v['report_html'] for k, v in cluster_results.items()} if cluster_results else {}
        })

    if glm_result:
        results.update({
            'z_threshold': z_threshold,
            'glm_dir': str(glm_dir),
            'glm_summary': glm_summary
        })

    results['analysis_folder'] = (None if results_report is None else
                                  "conforms" if results_report.ok else "does not conform (see the log)")

    results_file = stats_dir / 'vbm_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    logger.info("\n" + "=" * 80)
    logger.info("VBM ANALYSIS COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Results: {results_file}")

    if randomise_result:
        logger.info(f"Randomise output: {randomise_dir}")
        if cluster_results:
            logger.info(f"Cluster reports (randomise): {cluster_reports_dir}")

    if glm_result:
        logger.info(f"GLM output: {glm_dir}")
        # summarize_glm_results: {contrast: {'thresholded': {correction: {'n_significant_voxels'}}}}
        for name, c in glm_summary['contrasts'].items():
            counts = ", ".join(f"{k}: {v.get('n_significant_voxels', 0)} voxels"
                               for k, v in c['thresholded'].items())
            logger.info(f"  {name}: {counts}")

    logger.info(f"Log: {log_file}")
    logger.info("=" * 80 + "\n")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="VBM analysis workflow"
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Prepare command
    prepare_parser = subparsers.add_parser('prepare', help='Prepare VBM data')
    prepare_parser.add_argument(
        '--derivatives-dir',
        type=Path,
        required=True,
        help='Derivatives directory'
    )
    prepare_parser.add_argument(
        '--subjects',
        nargs='+',
        help='List of subject IDs'
    )
    prepare_parser.add_argument(
        '--subject-list',
        type=Path,
        help='Path to text file with subject IDs (one per line). '
             'If provided, subjects will be processed in the exact order specified. '
             'This should match your design matrix subject order.'
    )
    prepare_parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Output directory'
    )
    prepare_parser.add_argument(
        '--tissue',
        choices=['GM', 'WM', 'CSF'],
        default='GM',
        help='Tissue type (default: GM)'
    )
    prepare_parser.add_argument(
        '--smooth-fwhm',
        type=float,
        default=4.0,
        help='Smoothing FWHM in mm (default: 4.0, 0=no smoothing)'
    )
    prepare_parser.add_argument(
        '--modulate',
        action='store_true',
        help='Modulate by Jacobian to preserve volume'
    )

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Run VBM group analysis')
    analyze_parser.add_argument(
        '--vbm-dir',
        type=Path,
        required=True,
        help='VBM directory (from prepare step)'
    )
    analyze_parser.add_argument(
        '--design-dir',
        type=Path,
        required=True,
        help='The pre-generated design: design.mat, design.con, participants_matched.tsv '
             '(and design.json, its record, for the analysis folder)'
    )
    analyze_parser.add_argument('--name', help="the analysis's name in its id, anat/vbm/<name> "
                                               "(default: the tissue)")
    analyze_parser.add_argument('--title', help="the analysis folder's title")
    analyze_parser.add_argument('--description', help="the analysis folder's description")
    analyze_parser.add_argument(
        '--method',
        type=str,
        choices=['randomise', 'glm', 'both'],
        default='randomise',
        help='Statistical method (default: randomise)'
    )
    analyze_parser.add_argument(
        '--n-permutations',
        type=int,
        default=5000,
        help='Number of permutations for randomise (default: 5000)'
    )
    analyze_parser.add_argument(
        '--no-tfce',
        action='store_true',
        help='Disable TFCE correction (randomise only)'
    )
    analyze_parser.add_argument(
        '--z-threshold',
        type=float,
        default=2.3,
        help='Z-score threshold for GLM (default: 2.3, approx p<0.01)'
    )

    args = parser.parse_args()

    if args.command == 'prepare':
        # Validate and load subjects
        if not args.subjects and not args.subject_list:
            parser.error("Must specify either --subjects or --subject-list")

        if args.subjects and args.subject_list:
            parser.error("Cannot specify both --subjects and --subject-list")

        # Read subject list from file if provided
        subjects = None
        if args.subject_list:
            if not args.subject_list.exists():
                parser.error(f"Subject list file not found: {args.subject_list}")

            with open(args.subject_list, 'r') as f:
                subjects = [line.strip() for line in f if line.strip()]

            print(f"Loaded {len(subjects)} subjects from {args.subject_list}")
            print(f"Subjects will be processed in the order specified in the file.")
        else:
            subjects = args.subjects

        # Prepare VBM data
        results = prepare_vbm_data(
            subjects=subjects,
            derivatives_dir=args.derivatives_dir,
            output_dir=args.output_dir,
            tissue_type=args.tissue,
            smooth_fwhm=args.smooth_fwhm,
            modulate=args.modulate
        )

        print("\n" + "=" * 80)
        print("VBM DATA PREPARATION COMPLETE")
        print("=" * 80)
        print(f"Processed subjects: {results['n_subjects']}")
        print(f"Tissue type: {results['tissue_type']}")
        print(f"Output: {results['merged_file']}")
        print("=" * 80)

    elif args.command == 'analyze':
        # The design comes pre-generated (design.mat, design.con, participants_matched.tsv).
        # Until 2026-12-03 this passed a formula and contrast names to an older signature of
        # run_vbm_analysis and failed before running.
        results = run_vbm_analysis(
            vbm_dir=args.vbm_dir,
            design_dir=args.design_dir,
            method=args.method,
            n_permutations=args.n_permutations,
            tfce=not args.no_tfce,
            z_threshold=args.z_threshold,
            analysis_name=args.name,
            title=args.title,
            description=args.description,
        )

        print("\n" + "=" * 80)
        print("VBM ANALYSIS COMPLETE")
        print("=" * 80)
        print(f"Subjects: {results['n_subjects']}")
        print(f"Contrasts: {', '.join(results['contrasts'])}")
        print(f"Results: {results.get('randomise_dir') or results.get('glm_dir')}")
        if results.get('analysis_folder'):
            print(f"Analysis folder: {results['analysis_folder']}")
        print("=" * 80)

    else:
        parser.print_help()
