#!/usr/bin/env python3
"""
Diffusion MRI preprocessing workflow using Nipype and FSL.

Workflow steps:
0. MP-PCA denoising and Gibbs-ringing removal of each raw series (dipy, as in neurofaune;
   diffusion.denoise / diffusion.degibbs, see neurovrai/preprocess/utils/dwi_denoise.py)
1. TOPUP distortion correction using reverse phase-encoding acquisition (per shell)
2. Merge multiple DWI acquisitions (bval, bvec, nifti) after TOPUP correction
3. Eddy current and motion correction (eddy with TOPUP integration)
4. Brain extraction
5. DTI tensor fitting (dtifit)
6. BEDPOSTX probabilistic modeling (optional)
7. Probabilistic tractography (probtrackx2, optional)
8. Registration to MNI space using T1w->MNI transforms from TransformRegistry

Key features:
- TOPUP susceptibility distortion correction applied BEFORE merging shells
- Handles multiple DWI shells with automatic concatenation
- Reuses T1w->MNI transformations computed during anatomical preprocessing
"""

import logging
import subprocess
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple
import numpy as np

from nipype import Workflow, Node, MapNode
from nipype.interfaces import fsl, utility as niu
from nipype.interfaces.io import DataSink

from neurovrai.utils.workflow import (
    setup_logging,
    get_node_config,
    get_execution_config,
    validate_inputs
)
from neurovrai.utils.transforms import TransformRegistry, create_transform_registry
from neurovrai.preprocess.utils.bids import get_derivatives_dir
from neurovrai.preprocess.utils.topup_helper import (
    create_topup_files_for_multishell,
    ensure_eddy_acqparams,
)
from neurovrai.preprocess.utils.dwi_normalization import (
    normalize_dwi_to_fmrib58,
    apply_warp_to_metrics
)
from neurovrai.preprocess.workflows.advanced_diffusion import run_advanced_diffusion_models
from neurovrai.preprocess.utils.dti_metrics import calculate_ad_rd
from neurovrai.preprocess.utils.dwi_denoise import denoise_dwi_series


def merge_dwi_files(
    dwi_files: List[Path],
    bval_files: List[Path],
    bvec_files: List[Path],
    output_dir: Path
) -> Tuple[Path, Path, Path]:
    """
    Merge multiple DWI acquisitions into single files.

    Concatenates bval, bvec, and NIfTI files from multiple shells/acquisitions.
    This should be called AFTER TOPUP correction has been applied to each shell.

    Parameters
    ----------
    dwi_files : list of Path
        DWI NIfTI files to merge
    bval_files : list of Path
        b-value files to merge
    bvec_files : list of Path
        b-vector files to merge
    output_dir : Path
        Output directory for merged files

    Returns
    -------
    tuple
        (merged_dwi, merged_bval, merged_bvec) paths

    Examples
    --------
    >>> merged_dwi, merged_bval, merged_bvec = merge_dwi_files(
    ...     [Path("dwi_b1000.nii.gz"), Path("dwi_b2000.nii.gz")],
    ...     [Path("dwi_b1000.bval"), Path("dwi_b2000.bval")],
    ...     [Path("dwi_b1000.bvec"), Path("dwi_b2000.bvec")],
    ...     Path("/output")
    ... )
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Merge bval files
    bvals = []
    for bval_file in bval_files:
        bval = np.loadtxt(bval_file)
        bvals.append(bval)
    merged_bvals = np.concatenate(bvals)
    merged_bval_file = output_dir / 'dwi_merged.bval'
    np.savetxt(merged_bval_file, merged_bvals, delimiter='\t', newline='\t', fmt='%f')

    # Merge bvec files (paste side-by-side)
    merged_bvec_file = output_dir / 'dwi_merged.bvec'
    with open(merged_bvec_file, 'w') as f:
        subprocess.call(['paste'] + [str(f) for f in bvec_files], stdout=f)

    # Merge NIfTI files
    merge = fsl.Merge()
    merge.inputs.in_files = [str(f) for f in dwi_files]
    merge.inputs.dimension = 't'
    merge.inputs.output_type = 'NIFTI_GZ'
    merge.inputs.merged_file = str(output_dir / 'dwi_merged.nii.gz')
    merge.run()

    merged_dwi_file = output_dir / 'dwi_merged.nii.gz'

    return merged_dwi_file, merged_bval_file, merged_bvec_file


def create_topup_node(
    config: Dict[str, Any],
    name: str = 'topup'
) -> Node:
    """
    Create TOPUP node for susceptibility distortion correction.

    TOPUP estimates the susceptibility-induced off-resonance field using
    pairs of images acquired with opposite phase-encoding directions.

    Parameters
    ----------
    config : dict
        Configuration dictionary
    name : str
        Node name

    Returns
    -------
    Node
        Nipype Node for TOPUP

    Examples
    --------
    >>> topup = create_topup_node(config)
    >>> topup.inputs.in_file = "b0_PA_AP.nii.gz"
    >>> topup.inputs.encoding_file = "acqparams.txt"
    """
    topup_config = get_node_config('topup', config)

    topup = Node(
        fsl.TOPUP(),
        name=name
    )

    # Set parameters from config
    if 'encoding_file' in topup_config:
        topup.inputs.encoding_file = topup_config['encoding_file']

    # Use default configuration file (b02b0.cnf) unless specified
    if 'config' in topup_config:
        topup.inputs.config = topup_config['config']

    topup.inputs.output_type = 'NIFTI_GZ'

    return topup


def create_applytopup_node(
    name: str = 'applytopup'
) -> Node:
    """
    Create ApplyTOPUP node to apply distortion correction.

    Applies the field estimated by TOPUP to correct images.

    Parameters
    ----------
    name : str
        Node name

    Returns
    -------
    Node
        Nipype Node for ApplyTOPUP

    Examples
    --------
    >>> applytopup = create_applytopup_node()
    >>> applytopup.inputs.in_files = ["dwi.nii.gz"]
    >>> applytopup.inputs.in_topup_fieldcoef = "topup_fieldcoef.nii.gz"
    >>> applytopup.inputs.in_topup_movpar = "topup_movpar.txt"
    """
    applytopup = Node(
        fsl.ApplyTOPUP(),
        name=name
    )

    applytopup.inputs.method = 'jac'
    applytopup.inputs.output_type = 'NIFTI_GZ'

    return applytopup


class _Eddy(fsl.Eddy):
    """nipype's Eddy, calling the eddy executable this FSL installs.

    nipype runs 'eddy_cuda' (use_cuda) or 'eddy_openmp'; FSL 6.0.7 installs neither name
    (eddy_cuda11.0, eddy_cpu and a dispatching 'eddy'), so the GPU run failed with
    'command not found'. The choice is made in the method nipype calls whenever use_cuda is
    set, so it also holds after the node is pickled for MultiProc.
    """

    def _use_cuda(self):
        from neurovrai.preprocess.utils.dwi_inputs import eddy_command
        self._cmd = eddy_command(bool(self.inputs.use_cuda))


# eddy refuses data it judges "not shelled" (EDDY::ECScanManager::GetShellIndicies). Its check
# rejects cleanly shelled protocols with a small low shell (the GE NODDI sequence: b=300 x8,
# 700 x32, 2000 x64), so neurovrai decides from the b-values and passes --data_is_shelled.
MAX_EDDY_SHELLS = 8


def bvals_are_shelled(bvals, tolerance: float = 50.0, max_shells: int = MAX_EDDY_SHELLS) -> bool:
    """True when the diffusion-weighted b-values fall on a few distinct shells.

    b-values at or below ``tolerance`` count as b=0. The rest are sorted and split wherever two
    neighbours differ by more than ``tolerance``; the data are shelled when that gives at most
    ``max_shells`` groups, each no wider than ``2 * tolerance`` (q-space grids and continuous
    b-value designs give many groups or wide ones, and are not).
    """
    b = np.sort(np.asarray(bvals, dtype=float).ravel())
    dw = b[b > tolerance]
    if dw.size == 0:
        return False
    groups = np.split(dw, np.flatnonzero(np.diff(dw) > tolerance) + 1)
    return len(groups) <= max_shells and all(g[-1] - g[0] <= 2 * tolerance for g in groups)


def create_eddy_node(
    config: Dict[str, Any],
    name: str = 'eddy',
    use_topup: bool = True,
    bval_file: Optional[Path] = None
) -> Node:
    """
    Create eddy current and motion correction node.

    When use_topup=True, eddy will use TOPUP outputs for improved correction.

    Parameters
    ----------
    config : dict
        Configuration dictionary
    name : str
        Node name
    use_topup : bool
        Use TOPUP outputs for correction (default: True)
    bval_file : Path, optional
        b-values of the input; with ``diffusion.eddy.data_is_shelled: auto`` (the default) they
        decide whether eddy is told the data are shelled (``bvals_are_shelled``)

    Returns
    -------
    Node
        Nipype Node for eddy correction

    Examples
    --------
    >>> eddy = create_eddy_node(config, use_topup=True)
    >>> eddy.inputs.in_file = "dwi.nii.gz"
    >>> eddy.inputs.in_bval = "dwi.bval"
    >>> eddy.inputs.in_bvec = "dwi.bvec"
    >>> eddy.inputs.in_topup_fieldcoef = "topup_fieldcoef.nii.gz"
    >>> eddy.inputs.in_topup_movpar = "topup_movpar.txt"
    """
    eddy_config = get_node_config('eddy', config)

    eddy = Node(
        _Eddy(),
        name=name
    )

    # Set parameters from config
    # Truthiness, not presence: configs/default.yaml ships both keys as null, so
    # `in eddy_config` was true with nothing behind it and eddy got in_acqp=None.
    if eddy_config.get('acqp_file'):
        eddy.inputs.in_acqp = eddy_config['acqp_file']
    if eddy_config.get('index_file'):
        eddy.inputs.in_index = eddy_config['index_file']

    eddy.inputs.method = eddy_config.get('method', 'jac')
    eddy.inputs.repol = eddy_config.get('repol', True)
    eddy.inputs.output_type = 'NIFTI_GZ'

    # Optional quality outputs: shell-wise CNR maps (what eddy_quad summarises) and the
    # per-volume residuals of eddy's Gaussian-process prediction
    if eddy_config.get('cnr_maps'):
        eddy.inputs.cnr_maps = True
    if eddy_config.get('residuals'):
        eddy.inputs.residuals = True

    # --data_is_shelled: true, false, or auto (from the b-values; see bvals_are_shelled)
    shelled = eddy_config.get('data_is_shelled', 'auto')
    if shelled == 'auto':
        shelled = bval_file is not None and bvals_are_shelled(np.loadtxt(bval_file, ndmin=1))
        logging.getLogger(__name__).info(f"  eddy --data_is_shelled: {'yes' if shelled else 'no'} (auto, from the b-values)")
    if shelled is True:
        eddy.inputs.is_shelled = True

    # Use CUDA if available (the executable is resolved by _Eddy, below)
    eddy.inputs.use_cuda = eddy_config.get('use_cuda', True)

    return eddy


def create_dtifit_node(
    name: str = 'dtifit'
) -> Node:
    """
    Create DTI tensor fitting node.

    Computes diffusion tensor and derived metrics (FA, MD, etc.).

    Parameters
    ----------
    name : str
        Node name

    Returns
    -------
    Node
        Nipype Node for dtifit

    Examples
    --------
    >>> dtifit = create_dtifit_node()
    >>> dtifit.inputs.dwi = "dwi_eddy.nii.gz"
    >>> dtifit.inputs.mask = "dwi_mask.nii.gz"
    """
    dtifit = Node(
        fsl.DTIFit(),
        name=name
    )

    dtifit.inputs.output_type = 'NIFTI_GZ'

    return dtifit


def create_bedpostx_node(
    config: Dict[str, Any],
    name: str = 'bedpostx'
) -> Node:
    """
    Create BEDPOSTX node for probabilistic tractography modeling.

    Parameters
    ----------
    config : dict
        Configuration dictionary
    name : str
        Node name

    Returns
    -------
    Node
        Nipype Node for BEDPOSTX

    Examples
    --------
    >>> bedpostx = create_bedpostx_node(config)
    >>> bedpostx.inputs.dwi = "dwi_eddy.nii.gz"
    >>> bedpostx.inputs.mask = "dwi_mask.nii.gz"
    """
    bedpostx_config = get_node_config('bedpostx', config)

    bedpostx = Node(
        fsl.BEDPOSTX(),
        name=name
    )

    # Set parameters
    bedpostx.inputs.n_fibres = bedpostx_config.get('n_fibres', 2)
    bedpostx.inputs.n_jumps = bedpostx_config.get('n_jumps', 1250)
    bedpostx.inputs.burn_in = bedpostx_config.get('burn_in', 1000)
    bedpostx.inputs.use_gpu = bedpostx_config.get('use_gpu', True)

    return bedpostx


def create_apply_warp_node(
    name: str = 'apply_warp'
) -> Node:
    """
    Create node to apply nonlinear warp to diffusion maps.

    Uses FNIRT warp from TransformRegistry to transform FA/MD maps to MNI space.

    Parameters
    ----------
    name : str
        Node name

    Returns
    -------
    Node
        Nipype Node for applying warp

    Examples
    --------
    >>> applywarp = create_apply_warp_node()
    >>> applywarp.inputs.in_file = "FA.nii.gz"
    >>> applywarp.inputs.field_file = "t1w_to_mni_warp.nii.gz"
    >>> applywarp.inputs.ref_file = "MNI152_T1_2mm.nii.gz"
    """
    applywarp = Node(
        fsl.ApplyWarp(),
        name=name
    )

    applywarp.inputs.interp = 'trilinear'
    applywarp.inputs.output_type = 'NIFTI_GZ'

    return applywarp


def run_dwi_multishell_topup_preprocessing(
    config: Dict[str, Any],
    subject: str,
    dwi_files: List[Path],
    bval_files: List[Path],
    bvec_files: List[Path],
    rev_phase_files: Optional[List[Path]] = None,
    output_dir: Path = None,
    work_dir: Optional[Path] = None,
    session: Optional[str] = None,
    run_bedpostx: bool = True
) -> Dict[str, Path]:
    """
    Run complete multi-shell DWI preprocessing with TOPUP correction.

    This function implements the standard FSL multi-shell preprocessing pipeline:
    1. Merge all DWI shells (bval, bvec, nifti) BEFORE correction
    2. Merge all reverse phase-encoding images
    3. Extract b0 volumes from merged DWI and reverse PE
    4. Run TOPUP once on merged b0 volumes
    5. Run eddy with TOPUP outputs on merged DWI (homogeneous correction)
    6. Perform brain extraction, DTI fitting, and optional BEDPOSTX

    This approach ensures homogeneous correction across all shells and follows
    FSL best practices.

    Parameters
    ----------
    config : dict
        Configuration dictionary
    subject : str
        Subject identifier
    dwi_files : list of Path
        DWI NIfTI files (one per shell, in order)
    bval_files : list of Path
        b-value files (corresponding to dwi_files)
    bvec_files : list of Path
        b-vector files (corresponding to dwi_files)
    rev_phase_files : list of Path, optional
        Reverse phase-encoding SE_EPI files (one per shell, in same order)
        If not provided or empty, TOPUP will be skipped and eddy will run without it
    output_dir : Path
        Study root directory (e.g., /path/to/study/)
        Derivatives will be saved to: {output_dir}/derivatives/dwi_topup/{subject}/
    work_dir : Path
        Working directory for temporary Nipype files
        Default: {output_dir}/work/{subject}/dwi_topup/
    session : str, optional
        Session identifier
    run_bedpostx : bool, default=True
        Run BEDPOSTX for fiber orientation estimation (required for connectomics).
        GPU-accelerated: 20-60 min. Can be disabled in config with bedpostx.enabled: false

    Returns
    -------
    dict
        Dictionary with output file paths

    Notes
    -----
    This function requires:
    - acqparams.txt: Phase encoding parameters for each acquisition
    - index.txt: Maps each volume to corresponding line in acqparams.txt

    Examples
    --------
    >>> results = run_dwi_multishell_topup_preprocessing(
    ...     config=config,
    ...     subject="sub-001",
    ...     dwi_files=[Path("b1000.nii.gz"), Path("b2000.nii.gz")],
    ...     bval_files=[Path("b1000.bval"), Path("b2000.bval")],
    ...     bvec_files=[Path("b1000.bvec"), Path("b2000.bvec")],
    ...     rev_phase_files=[Path("b1000_PA.nii.gz"), Path("b2000_PA.nii.gz")],
    ...     output_dir=Path("/data/derivatives"),
    ...     work_dir=Path("/tmp/work")
    ... )
    """
    logger = logging.getLogger(__name__)

    # Determine if TOPUP should be used
    topup_config = config.get('diffusion', {}).get('topup', {})
    topup_enabled = topup_config.get('enabled', 'auto')  # auto, true, false

    # Auto-detect: use TOPUP if reverse PE files are available
    has_reverse_pe = rev_phase_files is not None and len(rev_phase_files) > 0

    if topup_enabled == 'auto':
        use_topup = has_reverse_pe
    elif topup_enabled is True:
        use_topup = True
        if not has_reverse_pe:
            logger.warning("TOPUP enabled in config but no reverse PE files provided")
            logger.warning("Proceeding without TOPUP")
            use_topup = False
    else:  # topup_enabled is False
        use_topup = False
        if has_reverse_pe:
            logger.info("Reverse PE files available but TOPUP disabled in config")

    # Determine if BEDPOSTX should be used
    # Check config first, then fall back to function parameter
    bedpostx_config = config.get('diffusion', {}).get('bedpostx', {})
    bedpostx_enabled = bedpostx_config.get('enabled', run_bedpostx)  # Default to parameter value

    # Override with config if explicitly set
    if isinstance(bedpostx_enabled, bool):
        run_bedpostx = bedpostx_enabled

    logger.info("="*70)
    logger.info(f"STARTING MULTI-SHELL DWI PREPROCESSING")
    logger.info("="*70)
    logger.info(f"Subject: {subject}")
    logger.info(f"Number of shells: {len(dwi_files)}")
    logger.info(f"TOPUP distortion correction: {'ENABLED' if use_topup else 'DISABLED'}")
    if not use_topup and has_reverse_pe:
        logger.info("  (Reverse PE files available but TOPUP disabled in config)")
    elif not use_topup:
        logger.info("  (No reverse PE files available)")
    logger.info("")
    logger.info("Pipeline steps:")
    logger.info("  0. Denoise (MP-PCA) and remove Gibbs ringing, per series")
    logger.info("  1. Merge DWI shells")
    if use_topup:
        logger.info("  2. Merge reverse phase-encoding images")
        logger.info("  3-5. Extract and merge b0 volumes")
        logger.info("  6. Run TOPUP distortion correction (~5-10 min)")
        logger.info("  7. Run eddy correction with TOPUP (~10-30 min)")
    else:
        logger.info("  2. Extract b0 volumes")
        logger.info("  3. Run eddy correction (~10-30 min)")
    logger.info("  " + ("8" if use_topup else "4") + ". Brain extraction and DTI fitting (~5 min)")
    if run_bedpostx:
        logger.info("  " + ("9" if use_topup else "5") + ". Run BEDPOSTX (~1-4 hours)")
    logger.info("")
    logger.info("Estimated total time: " + ("2-5 hours" if run_bedpostx else "20-45 minutes"))
    logger.info("="*70)
    logger.info("")

    # Setup directory structure
    # output_dir is the derivatives base (e.g., /path/to/study/derivatives)
    # Use standardized hierarchy: {outdir}/{subject}/{modality}/
    outdir = Path(output_dir)

    # Create simple, standardized hierarchy
    derivatives_dir = outdir / subject / 'dwi'
    derivatives_dir.mkdir(parents=True, exist_ok=True)

    # Derive study root from output_dir (derivatives directory)
    # output_dir is derivatives, so study_root is one level up
    study_root = outdir.parent

    # Work directory for preprocessing
    # TOPUP files go in dwi_preprocess/, Nipype workflow creates subdirectory
    if work_dir is None:
        work_dir = study_root / 'work' / subject / 'dwi_preprocess'
    else:
        work_dir = Path(work_dir) / 'dwi_preprocess'  # Append workflow name to provided work_dir

    work_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Study root: {study_root}")
    logger.info(f"Derivatives output: {derivatives_dir}")
    logger.info(f"Working directory: {work_dir}")
    logger.info("")

    # Raw inputs, kept for their JSON sidecars (PE direction, readout time)
    from neurovrai.preprocess.utils.dwi_inputs import (
        acquisition_from_sidecars, b0_indices, bval_for, exclude_bvalue_volumes, require_fsl,
    )
    # FSL first: without it every step after denoising fails, an hour in
    require_fsl()
    raw_dwi_files = [Path(f) for f in dwi_files]
    input_record = {'dwi_files': [str(f) for f in raw_dwi_files],
                    'rev_phase_files': [str(f) for f in (rev_phase_files or [])]}

    # Step -1: shells left out of the protocol (diffusion.exclude_bvalues), dropped from each
    # series before anything else sees it, so the run is as if they had not been acquired
    exclude_bvalues = config.get('diffusion', {}).get('exclude_bvalues') or []
    if exclude_bvalues:
        logger.info(f"Step -1: Excluding shells b={exclude_bvalues} from every series")
        dwi_files, bval_files, bvec_files, excl_record = exclude_bvalue_volumes(
            dwi_files, bval_files, bvec_files, exclude_bvalues, work_dir / 'exclude_shells'
        )
        input_record['exclude_bvalues'] = excl_record

    # Step 0: MP-PCA denoising + Gibbs removal, each raw series on its own, before merging
    # (one noise level per decomposition; series differ in scaling), TOPUP and eddy
    logger.info("Step 0: Denoising (MP-PCA) and Gibbs-ringing removal, per series")
    dwi_files, _ = denoise_dwi_series(
        dwi_files, config, work_dir / 'denoise', record_dir=derivatives_dir / 'denoise'
    )

    # Step 1: Merge DWI shells FIRST (before any correction)
    logger.info("Step 1: Merging DWI shells")
    merged_dwi, merged_bval, merged_bvec = merge_dwi_files(
        dwi_files,
        bval_files,
        bvec_files,
        work_dir
    )
    logger.info(f"  Merged DWI: {merged_dwi}")

    # Step 2: Extract the b0 volume(s) TOPUP will see from the merged DWI: the first
    # diffusion.topup.n_b0 (default 1) volumes with b=0, chosen from the b-values
    topup_settings = config.get('diffusion', {}).get('topup', {}) or {}
    n_b0 = int(topup_settings.get('n_b0', 1) or 1)
    logger.info(f"Step 2: Extracting {n_b0} b0 volume(s) from merged DWI")
    import nibabel as _nib

    def _extract_volumes(src: Path, indices: List[int], dest: Path) -> Path:
        img = _nib.load(str(src))
        data = np.asanyarray(img.dataobj)
        sub = data[..., indices] if data.ndim == 4 else data[..., None]
        _nib.save(_nib.Nifti1Image(sub, img.affine, img.header), str(dest))
        return dest

    merged_bvals = np.loadtxt(merged_bval, ndmin=1).ravel()
    dwi_b0_idx = b0_indices(merged_bvals, merged_bvals.size, n_b0)
    b0_dwi = _extract_volumes(merged_dwi, dwi_b0_idx, work_dir / 'b0_dwi.nii.gz')
    input_record['topup_dwi_b0_indices'] = dwi_b0_idx
    logger.info(f"  b0 volume(s) {dwi_b0_idx} extracted: {b0_dwi}")

    # Initialize TOPUP outputs
    topup_fieldcoef = None
    topup_movpar = None
    b0_merged = None

    # Conditional TOPUP steps
    if use_topup:
        # Step 3: Merge reverse phase-encoding images
        logger.info("Step 3: Merging reverse phase-encoding images")
        merged_rev = work_dir / 'rev_phase_merged.nii.gz'
        merge_rev = fsl.Merge(
            in_files=[str(f) for f in rev_phase_files],
            dimension='t',
            merged_file=str(merged_rev)
        )
        merge_rev.run()
        logger.info(f"  Merged reverse PE: {merged_rev}")

        # Step 4: Extract b0 volume(s) from merged reverse PE. A reverse-PE input that is a
        # full DWI series (it has a .bval) gives its b=0 volumes; an SE-EPI b0 series has none,
        # and its first volumes are b=0.
        logger.info(f"Step 4: Extracting {n_b0} b0 volume(s) from merged reverse PE")
        rev_bval_files = [bval_for(Path(f)) for f in rev_phase_files]
        rev_nvols = _nib.load(str(merged_rev)).shape
        rev_nvols = rev_nvols[3] if len(rev_nvols) == 4 else 1
        rev_bvals = None
        if all(b is not None for b in rev_bval_files):
            rev_bvals = np.concatenate([np.loadtxt(b, ndmin=1).ravel() for b in rev_bval_files])
            if rev_bvals.size != rev_nvols:
                logger.warning(f"  Reverse-PE b-values ({rev_bvals.size}) do not match its "
                               f"{rev_nvols} volumes; taking its first volume(s) as b=0")
                rev_bvals = None
        rev_b0_idx = b0_indices(rev_bvals, rev_nvols, n_b0)
        b0_rev = _extract_volumes(merged_rev, rev_b0_idx, work_dir / 'b0_rev.nii.gz')
        input_record['topup_rev_b0_indices'] = rev_b0_idx
        logger.info(f"  Reverse-PE b0 volume(s) {rev_b0_idx} "
                    f"({'from its b-values' if rev_bvals is not None else 'first volumes'})")

        # Step 5: Merge b0 volumes for TOPUP (DWI b0 first, then reverse PE b0)
        logger.info("Step 5: Merging b0 volumes for TOPUP")
        b0_merged = work_dir / 'b0_merged.nii.gz'
        merge_b0 = fsl.Merge(
            in_files=[str(b0_dwi), str(b0_rev)],
            dimension='t',
            merged_file=str(b0_merged)
        )
        merge_b0.run()
        logger.info(f"  Merged b0 for TOPUP: {b0_merged}")

        # Step 6: Run TOPUP
        logger.info("Step 6: Running TOPUP")
        logger.info("  This may take 5-10 minutes...")
        topup_config = get_node_config('topup', config)
        encoding_file = topup_config.get('encoding_file')

        # Auto-generate acqparams.txt if not provided
        if not encoding_file or not Path(encoding_file).exists():
            logger.info("  Auto-generating TOPUP acquisition parameters...")

        # Phase encoding direction and readout time: the JSON sidecars of the raw inputs
        # where they say (diffusion.topup.use_sidecars, default true), else the config
        acq = acquisition_from_sidecars(
            raw_dwi_files[0],
            Path(rev_phase_files[0]),
            config_pe=topup_config.get('pe_direction'),
            config_readout=topup_config.get('readout_time'),
            use_sidecars=topup_settings.get('use_sidecars', True),
        )
        pe_direction = acq['pe_direction']
        readout_time = acq['readout_time']
        input_record['acquisition'] = acq

        # Create param files directory
        param_dir = work_dir / 'topup_params'
        param_dir.mkdir(parents=True, exist_ok=True)

        # acqparams.txt: one row per volume TOPUP sees (n_b0 DWI rows, then n_b0 reverse
        # rows); eddy maps every DWI volume to row 1 through index.txt
        from neurovrai.preprocess.utils.topup_helper import create_acqparams_file, create_index_file
        acqparams_file = create_acqparams_file(
            pe_directions=[pe_direction] * len(dwi_b0_idx) + [acq['rev_pe_direction']] * len(rev_b0_idx),
            readout_times=[readout_time] * len(dwi_b0_idx) + [acq['rev_readout_time']] * len(rev_b0_idx),
            output_file=param_dir / 'acqparams.txt'
        )
        index_file = create_index_file(
            dwi_files=dwi_files,
            acqparams_indices=[1] * len(dwi_files),
            output_file=param_dir / 'index.txt'
        )

        encoding_file = acqparams_file
        logger.info(f"  Generated: {encoding_file}")
        logger.info(f"  Generated: {index_file}")
        logger.info(f"  PE direction: {pe_direction}, Readout time: {readout_time}s")

        # Update config to include auto-generated files for eddy
        # Note: get_node_config('eddy', config) looks for config['diffusion']['eddy']
        if 'diffusion' not in config:
            config['diffusion'] = {}
        if 'eddy' not in config['diffusion']:
            config['diffusion']['eddy'] = {}
        config['diffusion']['eddy']['acqp_file'] = str(acqparams_file)
        config['diffusion']['eddy']['index_file'] = str(index_file)

        topup_out = work_dir / 'topup_results'

        # Run TOPUP with progress logging
        topup_cmd = [
            'topup',
            '--imain=' + str(b0_merged),
            '--datain=' + str(encoding_file),
            '--out=' + str(topup_out),
            '--fout=' + str(topup_out) + '_field',
            '--iout=' + str(topup_out) + '_corrected',
            '--verbose'
        ]

        logger.info("  Running: " + ' '.join(topup_cmd))
        logger.info("  Progress (SSD = sum of squared differences, lower is better):")

        import sys
        process = subprocess.Popen(
            topup_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )

        # Stream output and show progress
        iteration_count = 0
        for line in process.stdout:
            line = line.strip()
            if line:
                # Show SSD lines (these indicate progress)
                if 'SSD' in line:
                    iteration_count += 1
                    logger.info(f"    Iteration {iteration_count}: {line}")
                # Show important messages
                elif any(keyword in line.lower() for keyword in ['error', 'warning', 'finished', 'done']):
                    logger.info(f"    {line}")

        process.wait()

        if process.returncode != 0:
            logger.error(f"TOPUP failed with return code {process.returncode}")
            raise RuntimeError(f"TOPUP failed")

        logger.info(f"  TOPUP completed successfully!")
        logger.info(f"  Field coefficient: {topup_out}_fieldcoef.nii.gz")
        logger.info(f"  Corrected image: {topup_out}_corrected.nii.gz")

        # Set TOPUP outputs for eddy
        topup_fieldcoef = Path(str(topup_out) + '_fieldcoef.nii.gz')
        topup_movpar = Path(str(topup_out) + '_movpar.txt')
    else:
        # No TOPUP - eddy will run without distortion correction
        logger.info("Skipping TOPUP - running eddy without distortion correction")
        topup_fieldcoef = None
        topup_movpar = None

        # eddy still needs --acqp and --index. Only the TOPUP branch above ever
        # wrote them, so this path used to hand eddy a config with neither set.
        acqparams_file, index_file = ensure_eddy_acqparams(config, merged_dwi, work_dir)
        logger.info(f"  Generated: {acqparams_file}")
        logger.info(f"  Generated: {index_file}")

    # Record what went into TOPUP and eddy: inputs, shells left out, b0 volumes, PE and
    # readout time with where each came from
    import json as _json
    input_record['use_topup'] = bool(use_topup)
    (derivatives_dir / 'dwi_inputs.json').write_text(_json.dumps(input_record, indent=2, default=str))

    # Step N: Run eddy correction
    step_num = 7 if use_topup else 3
    logger.info(f"Step {step_num}: Running eddy correction{' with TOPUP integration' if use_topup else ''}")

    # Get execution configuration and set Nipype config BEFORE creating workflow
    # This ensures hash_method is set when nodes are instantiated
    exec_config = get_execution_config(config)

    # Pass parent directory so Nipype workflow files go directly in dwi_preprocess/
    # (Nipype would add workflow name as subdirectory, creating dwi_preprocess/dwi_eddy_dtifit/)
    wf = create_dwi_preprocessing_workflow(
        config=config,
        subject=subject,
        dwi_file=merged_dwi,
        bval_file=merged_bval,
        bvec_file=merged_bvec,
        output_dir=derivatives_dir,  # Pass derivatives directory directly
        work_dir=work_dir.parent,  # Pass {study_root}/work/{subject}/ so workflow creates dwi_eddy_dtifit/ subdirectory
        topup_fieldcoef=topup_fieldcoef,
        topup_movpar=topup_movpar,
        session=session,
        run_bedpostx=run_bedpostx,
        name='dwi_preprocess'  # Changed from 'dwi_eddy_dtifit' to match expected directory
    )

    # Run workflow
    logger.info("  Running Nipype workflow (eddy, brain extraction, DTI fitting)...")
    wf.run(**exec_config)

    # Step 7.0: Copy BEDPOSTX output to derivatives if it was run
    if run_bedpostx:
        logger.info("")
        logger.info("Step 7.0: Copying BEDPOSTX output to derivatives")

        # Find bedpostx.bedpostX folder in work directory
        bedpostx_work_pattern = work_dir / '**' / 'bedpostx.bedpostX'
        bedpostx_work_dirs = list(work_dir.glob('**/bedpostx.bedpostX'))

        if bedpostx_work_dirs:
            bedpostx_work_dir = bedpostx_work_dirs[0]
            bedpostx_dest_dir = derivatives_dir / 'bedpostx'
            bedpostx_input_dir = derivatives_dir / 'bedpostx_input'

            try:
                import shutil
                if bedpostx_dest_dir.exists():
                    logger.info(f"  Removing existing bedpostx directory: {bedpostx_dest_dir}")
                    shutil.rmtree(bedpostx_dest_dir)

                logger.info(f"  Copying: {bedpostx_work_dir}")
                logger.info(f"  To: {bedpostx_dest_dir}")
                # Preserve symlinks (like merged -> .)
                shutil.copytree(bedpostx_work_dir, bedpostx_dest_dir, symlinks=True)
                logger.info("  ✓ BEDPOSTX output copied to derivatives")

                # Copy essential input files from bedpostx_input if it exists
                if bedpostx_input_dir.exists():
                    input_files = ['nodif_brain_mask.nii.gz', 'bvals', 'bvecs']
                    copied = []
                    for fname in input_files:
                        src_file = bedpostx_input_dir / fname
                        if src_file.exists():
                            dest_file = bedpostx_dest_dir / fname
                            if not dest_file.exists():  # Don't overwrite if already present
                                shutil.copy2(src_file, dest_file)
                                copied.append(fname)

                    if copied:
                        logger.info(f"  ✓ Copied input files: {', '.join(copied)}")
                else:
                    logger.warning(f"  ⚠ bedpostx_input directory not found at {bedpostx_input_dir}")

            except Exception as e:
                logger.warning(f"  ⚠ Failed to copy BEDPOSTX output: {e}")
                logger.warning("  BEDPOSTX outputs remain in work directory only")
        else:
            logger.warning(f"  ⚠ BEDPOSTX output not found in work directory: {work_dir}")

    # Step 7.1: Calculate AD and RD from eigenvalues
    logger.info("")
    logger.info("Step 7.1: Calculating AD and RD from eigenvalues")
    dti_dir = derivatives_dir / 'dti'
    if dti_dir.exists():
        ad_file, rd_file = calculate_ad_rd(dti_dir, prefix='dtifit__')
        if ad_file and rd_file:
            logger.info("  ✓ AD and RD calculated successfully")
        else:
            logger.warning("  ⚠ Failed to calculate AD/RD (eigenvalue files may be missing)")
    else:
        logger.warning(f"  ⚠ DTI directory not found: {dti_dir}")

    # Collect outputs
    # derivatives_dir is already set at the top of the function
    # Files are saved directly to derivatives_dir by DataSink

    # Find output files (DataSink puts them in subdirectories)
    eddy_files = list(derivatives_dir.glob('**/eddy_corrected*.nii.gz')) if derivatives_dir.exists() else []
    fa_files = list(derivatives_dir.glob('**/*FA.nii.gz')) if derivatives_dir.exists() else []
    md_files = list(derivatives_dir.glob('**/*MD.nii.gz')) if derivatives_dir.exists() else []
    ad_files = list(derivatives_dir.glob('**/*AD.nii.gz')) if derivatives_dir.exists() else []
    rd_files = list(derivatives_dir.glob('**/*RD.nii.gz')) if derivatives_dir.exists() else []
    mask_files = list(derivatives_dir.glob('**/*mask*.nii.gz')) if derivatives_dir.exists() else []
    bvec_files = list(derivatives_dir.glob('**/*rotated_bvecs*')) if derivatives_dir.exists() else []

    outputs = {
        'merged_dwi': merged_dwi,
        'merged_bval': merged_bval,
        'merged_bvec': merged_bvec,
        'b0_merged': b0_merged,
        'topup_fieldcoef': topup_fieldcoef,  # None if TOPUP was skipped
        'topup_movpar': topup_movpar,  # None if TOPUP was skipped
        'eddy_corrected': eddy_files[0] if eddy_files else None,
        'fa': fa_files[0] if fa_files else None,
        'md': md_files[0] if md_files else None,
        'ad': ad_files[0] if ad_files else None,
        'rd': rd_files[0] if rd_files else None,
        'mask': mask_files[0] if mask_files else None,
        'rotated_bvec': bvec_files[0] if bvec_files else None,
    }

    # Step 7.5: Advanced diffusion models (DKI, NODDI) if multi-shell
    adv_config = config.get('diffusion', {}).get('advanced_models', {})
    adv_enabled = adv_config.get('enabled', 'auto')

    # Auto-detect multi-shell: check if ≥2 non-zero b-values
    is_multishell = False
    if merged_bval and merged_bval.exists():
        bvals = np.loadtxt(merged_bval)
        unique_bvals = np.unique(bvals[bvals > 50])  # Ignore b=0 and noise
        is_multishell = len(unique_bvals) >= 2
        logger.info(f"  Detected {len(unique_bvals)} unique b-values: {unique_bvals}")
        logger.info(f"  Multi-shell data: {is_multishell}")

    # Determine if we should run advanced models
    run_advanced = False
    if adv_enabled == 'auto':
        run_advanced = is_multishell
    elif adv_enabled is True:
        run_advanced = True

    if run_advanced and outputs['eddy_corrected'] and outputs['mask']:
        logger.info("")
        logger.info("="*70)
        logger.info("Step 7.5: Advanced Diffusion Models (DKI/NODDI)")
        logger.info("="*70)
        logger.info("")

        try:
            # Run advanced diffusion models
            adv_results = run_advanced_diffusion_models(
                dwi_file=outputs['eddy_corrected'],
                bval_file=merged_bval,
                bvec_file=outputs['rotated_bvec'],
                mask_file=outputs['mask'],
                output_dir=derivatives_dir,  # Will create dki/ and noddi/ subdirs
                fit_dki=adv_config.get('fit_dki', True),
                fit_noddi=adv_config.get('fit_noddi', True),
                fit_sandi=adv_config.get('fit_sandi', False),
                fit_activeax=adv_config.get('fit_activeax', False),
                use_amico=adv_config.get('use_amico', True)
            )

            # Add advanced model outputs to results
            outputs['advanced_models'] = adv_results
            logger.info("  ✓ Advanced diffusion models completed")

        except Exception as e:
            logger.warning(f"  Advanced diffusion models failed: {e}")
            logger.warning("  Continuing with standard DTI metrics only")
    elif adv_enabled is not False:
        if not is_multishell:
            logger.info("  Skipping advanced models: single-shell data (requires ≥2 b-values)")
        elif not outputs['eddy_corrected']:
            logger.warning("  Skipping advanced models: eddy correction output not found")

    # Step 8: Spatial normalization to FMRIB58_FA template
    if outputs['fa'] and outputs['fa'].exists():
        logger.info("")
        logger.info("="*70)
        logger.info("Step 8: Normalizing DWI metrics to FMRIB58_FA template")
        logger.info("="*70)
        logger.info("")

        # Run normalization
        norm_results = normalize_dwi_to_fmrib58(
            fa_file=outputs['fa'],
            output_dir=derivatives_dir,
            fmrib58_template=None,  # Uses $FSLDIR default
            study_root=study_root,  # For standardized transform storage
            subject=subject
        )

        # Add transform outputs
        outputs['fa_to_fmrib58_affine'] = norm_results['affine_mat']
        outputs['fa_to_fmrib58_warp'] = norm_results['forward_warp']
        outputs['fmrib58_to_fa_warp'] = norm_results['inverse_warp']
        outputs['fa_normalized'] = norm_results['fa_normalized']

        # Collect all DWI metrics for normalization
        dti_dir = derivatives_dir / 'dti'
        metric_files = []

        # Standard DTI metrics
        if dti_dir.exists():
            for metric in ['MD', 'AD', 'RD', 'L1', 'L2', 'L3']:
                metric_file = list(dti_dir.glob(f'*{metric}.nii.gz'))
                if metric_file:
                    metric_files.append(metric_file[0])

        # Check for DKI metrics (if advanced_diffusion was run)
        dki_dir = derivatives_dir / 'dki'
        if dki_dir.exists():
            logger.info("  Found DKI metrics, including in normalization...")
            for metric in ['mean_kurtosis', 'axial_kurtosis', 'radial_kurtosis', 'kurtosis_fa']:
                metric_file = list(dki_dir.glob(f'*{metric}.nii.gz'))
                if metric_file:
                    metric_files.append(metric_file[0])

        # Check for NODDI metrics (if advanced_diffusion was run)
        noddi_dir = derivatives_dir / 'noddi'
        if noddi_dir.exists():
            logger.info("  Found NODDI metrics, including in normalization...")
            for metric in ['ficvf', 'odi', 'fiso']:
                metric_file = list(noddi_dir.glob(f'*{metric}.nii.gz'))
                if metric_file:
                    metric_files.append(metric_file[0])

        # Apply warp to all metrics
        if metric_files:
            logger.info(f"  Normalizing {len(metric_files)} DWI metric maps...")
            normalized_files = apply_warp_to_metrics(
                metric_files=metric_files,
                forward_warp=norm_results['forward_warp'],
                fmrib58_template=None,
                output_dir=derivatives_dir,
                interpolation='spline'
            )
            outputs['normalized_metrics'] = normalized_files
            logger.info(f"  Successfully normalized {len(normalized_files)} metrics")

        logger.info("")
        logger.info("Normalization complete!")
        logger.info(f"  Forward warp (for group analyses): {outputs['fa_to_fmrib58_warp']}")
        logger.info(f"  Inverse warp (for tractography ROIs): {outputs['fmrib58_to_fa_warp']}")
        logger.info(f"  Normalized metrics saved to: {derivatives_dir / 'normalized'}")
        logger.info("")

    # Step 9: Quality Control
    run_qc = config.get('diffusion', {}).get('run_qc', True)
    if run_qc:
        logger.info("")
        logger.info("="*70)
        logger.info("Step 9: Quality Control")
        logger.info("="*70)
        logger.info("")

        # Setup QC directory (study-level)
        qc_dir = study_root / 'qc' / subject / 'dwi'
        qc_dir.mkdir(parents=True, exist_ok=True)

        # Import QC modules
        from neurovrai.preprocess.qc.dwi import TOPUPQualityControl, MotionQualityControl, DTIQualityControl

        # 1. TOPUP QC (if TOPUP was used)
        if use_topup and outputs.get('topup_fieldcoef'):
            logger.info("Running TOPUP QC...")
            topup_qc_dir = qc_dir / 'topup'
            topup_qc_dir.mkdir(parents=True, exist_ok=True)

            topup_qc = TOPUPQualityControl(
                subject=subject,
                work_dir=work_dir / 'dwi_preprocess',
                qc_dir=topup_qc_dir
            )

            try:
                topup_results = topup_qc.run_qc(
                    topup_log=None,  # Will auto-detect
                    fieldcoef_file=outputs.get('topup_fieldcoef')
                )
                outputs['topup_qc'] = topup_results
                logger.info(f"  ✓ TOPUP QC complete: {topup_qc_dir}")
            except Exception as e:
                logger.warning(f"  TOPUP QC failed: {e}")

        # 2. Motion QC (eddy parameters)
        if outputs.get('eddy_corrected'):
            logger.info("Running Motion QC...")
            motion_qc_dir = qc_dir / 'motion'
            motion_qc_dir.mkdir(parents=True, exist_ok=True)

            motion_qc = MotionQualityControl(
                subject=subject,
                work_dir=work_dir / 'dwi_preprocess',
                qc_dir=motion_qc_dir
            )

            try:
                motion_results = motion_qc.run_qc(
                    eddy_params_file=None,  # Will auto-detect
                    fd_threshold=config.get('diffusion', {}).get('fd_threshold', 1.0)
                )
                outputs['motion_qc'] = motion_results
                logger.info(f"  ✓ Motion QC complete: {motion_qc_dir}")
            except Exception as e:
                logger.warning(f"  Motion QC failed: {e}")

        # 3. DTI QC (metrics validation)
        if outputs.get('fa') and outputs.get('md'):
            logger.info("Running DTI QC...")
            dti_qc_dir = qc_dir / 'dti'
            dti_qc_dir.mkdir(parents=True, exist_ok=True)

            dti_qc = DTIQualityControl(
                subject=subject,
                dti_dir=derivatives_dir / 'dti',
                qc_dir=dti_qc_dir
            )

            try:
                dti_results = dti_qc.run_qc(
                    metrics=['FA', 'MD', 'AD', 'RD'],
                    mask_file=outputs.get('mask')
                )
                outputs['dti_qc'] = dti_results
                logger.info(f"  ✓ DTI QC complete: {dti_qc_dir}")
            except Exception as e:
                logger.warning(f"  DTI QC failed: {e}")

        logger.info("")
        logger.info(f"QC reports saved to: {qc_dir}")
        logger.info("")

    logger.info("")
    logger.info("="*70)
    logger.info("PREPROCESSING COMPLETED SUCCESSFULLY!")
    logger.info("="*70)
    logger.info("")
    logger.info("Key outputs:")
    logger.info(f"  Eddy-corrected DWI: {outputs['eddy_corrected']}")
    logger.info("")
    logger.info("DTI metrics:")
    logger.info(f"  FA (Fractional Anisotropy): {outputs['fa']}")
    logger.info(f"  MD (Mean Diffusivity): {outputs['md']}")
    logger.info(f"  AD (Axial Diffusivity): {outputs['ad']}")
    logger.info(f"  RD (Radial Diffusivity): {outputs['rd']}")
    logger.info(f"  Brain mask: {outputs['mask']}")
    logger.info("")
    logger.info("TOPUP outputs:")
    logger.info(f"  Field coefficient: {outputs['topup_fieldcoef']}")
    logger.info(f"  Movement parameters: {outputs['topup_movpar']}")
    logger.info("")
    logger.info("Intermediate files:")
    logger.info(f"  Merged DWI: {outputs['merged_dwi']}")
    logger.info(f"  Merged bval: {outputs['merged_bval']}")
    logger.info(f"  Merged bvec: {outputs['merged_bvec']}")
    logger.info("")
    logger.info(f"Derivatives directory: {derivatives_dir}")
    logger.info("="*70)

    return outputs


def create_dwi_preprocessing_workflow(
    config: Dict[str, Any],
    subject: str,
    dwi_file: Path,
    bval_file: Path,
    bvec_file: Path,
    output_dir: Path,
    work_dir: Path,
    t1w_brain_mask: Optional[Path] = None,
    topup_fieldcoef: Optional[Path] = None,
    topup_movpar: Optional[Path] = None,
    session: Optional[str] = None,
    run_bedpostx: bool = False,
    name: str = 'dwi_preprocess'
) -> Workflow:
    """
    Create complete diffusion preprocessing workflow.

    This workflow:
    1. Runs eddy for motion/distortion correction
    2. Extracts brain using T1w mask
    3. Fits diffusion tensor (DTIFit)
    4. Optionally runs BEDPOSTX for tractography
    5. Transforms outputs to MNI space using T1w�MNI transforms from TransformRegistry

    Parameters
    ----------
    config : dict
        Configuration dictionary
    subject : str
        Subject identifier
    dwi_file : Path
        Input DWI NIfTI file
    bval_file : Path
        b-value file
    bvec_file : Path
        b-vector file
    output_dir : Path
        Output directory for derivatives
    work_dir : Path
        Working directory
    t1w_brain_mask : Path, optional
        T1w brain mask (for registration)
    topup_fieldcoef : Path, optional
        TOPUP field coefficient file from previous TOPUP run
    topup_movpar : Path, optional
        TOPUP movement parameter file from previous TOPUP run
    session : str, optional
        Session identifier
    run_bedpostx : bool
        Run BEDPOSTX (default: False, computationally expensive)
    name : str
        Workflow name

    Returns
    -------
    Workflow
        Nipype workflow ready to run

    Examples
    --------
    >>> wf = create_dwi_preprocessing_workflow(
    ...     config=config,
    ...     subject="sub-001",
    ...     dwi_file=Path("/data/rawdata/sub-001/dwi/sub-001_dwi.nii.gz"),
    ...     bval_file=Path("/data/rawdata/sub-001/dwi/sub-001_dwi.bval"),
    ...     bvec_file=Path("/data/rawdata/sub-001/dwi/sub-001_dwi.bvec"),
    ...     output_dir=Path("/data/derivatives/mri-preprocess"),
    ...     work_dir=Path("/tmp/work")
    ... )
    >>> wf.run()
    """
    # Validate inputs
    validate_inputs(dwi_file, bval_file, bvec_file)

    # Setup logging
    log_dir = Path(config['paths']['logs'])
    logger = setup_logging(log_dir, subject, name)
    logger.info(f"Creating diffusion preprocessing workflow for {subject}")

    # Create workflow
    wf = Workflow(name=name)
    wf.base_dir = str(work_dir)

    # === Create nodes ===

    # Input node
    inputnode = Node(
        niu.IdentityInterface(fields=['dwi', 'bval', 'bvec', 't1w_mask']),
        name='inputnode'
    )
    inputnode.inputs.dwi = str(dwi_file)
    inputnode.inputs.bval = str(bval_file)
    inputnode.inputs.bvec = str(bvec_file)
    if t1w_brain_mask:
        inputnode.inputs.t1w_mask = str(t1w_brain_mask)

    # 1. Brain extraction (BEFORE eddy - eddy needs a mask!)
    # Generate mask from b0 of input DWI
    extract_b0 = Node(
        fsl.ExtractROI(t_min=0, t_size=1),
        name='extract_b0'
    )

    # Get BET parameters from config
    bet_config = config.get('diffusion', {}).get('bet', {})
    bet_frac = bet_config.get('frac', 0.3)  # Default: 0.3 for DWI

    bet_dwi = Node(
        fsl.BET(frac=bet_frac, mask=True, robust=True),
        name='bet_dwi'
    )

    # 2. Eddy correction (uses mask from above)
    eddy = create_eddy_node(config, bval_file=bval_file)

    # Set TOPUP outputs if provided
    if topup_fieldcoef and topup_movpar:
        eddy.inputs.in_topup_fieldcoef = str(topup_fieldcoef)
        eddy.inputs.in_topup_movpar = str(topup_movpar)

    # 3. DTI fitting, on b=0 plus the shells up to diffusion.dti.max_bval (default 1000):
    # the tensor is non-linear above that (see neurovrai/preprocess/utils/dti_shells.py)
    from neurovrai.preprocess.utils.dti_shells import dti_shell_settings, select_dti_volumes_node
    dti_max_bval, dti_tolerance = dti_shell_settings(config)
    select_dti = Node(
        niu.Function(
            input_names=['dwi_file', 'bval_file', 'bvec_file', 'max_bval', 'tolerance'],
            output_names=['dwi', 'bval', 'bvec'],
            function=select_dti_volumes_node,
        ),
        name='select_dti_shells'
    )
    select_dti.inputs.max_bval = dti_max_bval
    select_dti.inputs.tolerance = dti_tolerance
    logger.info(f"DTI tensor fitted on b <= {dti_max_bval:g} s/mm² (plus b=0)")
    dtifit = create_dtifit_node()

    # 4. BEDPOSTX (optional)
    if run_bedpostx:
        bedpostx = create_bedpostx_node(config)

    # Output node
    outputnode = Node(
        niu.IdentityInterface(
            fields=[
                'eddy_corrected',
                'rotated_bvec',
                'dwi_mask',
                'fa',
                'md',
                'l1',
                'l2',
                'l3',
                'tensor',
                'dti_bval',
                'dti_bvec',
                'fa_mni',
                'md_mni'
            ]
        ),
        name='outputnode'
    )

    # DataSink
    # output_dir is now the full derivatives directory path (e.g., /study/derivatives/dwi_topup/subject/)
    datasink = Node(
        DataSink(),
        name='datasink'
    )
    datasink.inputs.base_directory = str(output_dir)
    datasink.inputs.container = ''  # No container, already in subject directory

    # === Connect workflow ===

    # Brain extraction (from input DWI, before eddy)
    wf.connect([
        (inputnode, extract_b0, [('dwi', 'in_file')]),
        (extract_b0, bet_dwi, [('roi_file', 'in_file')]),
        (bet_dwi, outputnode, [('mask_file', 'dwi_mask')])
    ])

    # Eddy correction (using mask from above)
    wf.connect([
        (inputnode, eddy, [
            ('dwi', 'in_file'),
            ('bval', 'in_bval'),
            ('bvec', 'in_bvec')
        ]),
        (bet_dwi, eddy, [('mask_file', 'in_mask')]),  # Connect mask to eddy
        (eddy, outputnode, [
            ('out_corrected', 'eddy_corrected'),
            ('out_rotated_bvecs', 'rotated_bvec')
        ])
    ])

    # DTI fitting: select b <= max_bval from the eddy-corrected data and rotated bvecs first
    wf.connect([
        (eddy, select_dti, [
            ('out_corrected', 'dwi_file'),
            ('out_rotated_bvecs', 'bvec_file')
        ]),
        (inputnode, select_dti, [('bval', 'bval_file')]),
        (select_dti, dtifit, [
            ('dwi', 'dwi'),
            ('bvec', 'bvecs'),
            ('bval', 'bvals')
        ]),
        (select_dti, outputnode, [('bval', 'dti_bval'), ('bvec', 'dti_bvec')]),
        (bet_dwi, dtifit, [('mask_file', 'mask')]),
        (dtifit, outputnode, [
            ('FA', 'fa'),
            ('MD', 'md'),
            ('L1', 'l1'),
            ('L2', 'l2'),
            ('L3', 'l3'),
            ('tensor', 'tensor')
        ])
    ])

    # BEDPOSTX (if requested)
    if run_bedpostx:
        wf.connect([
            (eddy, bedpostx, [
                ('out_corrected', 'dwi'),
                ('out_rotated_bvecs', 'bvecs')
            ]),
            (inputnode, bedpostx, [('bval', 'bvals')]),
            (bet_dwi, bedpostx, [('mask_file', 'mask')])
        ])

    # Save outputs
    wf.connect([
        (outputnode, datasink, [
            ('eddy_corrected', 'eddy_corrected'),
            ('rotated_bvec', 'rotated_bvec'),
            ('dwi_mask', 'mask'),
            ('fa', 'dti.@fa'),
            ('md', 'dti.@md'),
            ('l1', 'dti.@l1'),
            ('l2', 'dti.@l2'),
            ('l3', 'dti.@l3'),
            ('tensor', 'dti.@tensor'),
            ('dti_bval', 'dti.@bval'),
            ('dti_bvec', 'dti.@bvec')
        ])
    ])

    logger.info("Diffusion preprocessing workflow created")

    return wf


def run_dwi_preprocessing(
    config: Dict[str, Any],
    subject: str,
    dwi_file: Path,
    bval_file: Path,
    bvec_file: Path,
    output_dir: Path,
    work_dir: Path,
    session: Optional[str] = None,
    run_bedpostx: bool = False,
    warp_to_mni: bool = True
) -> Dict[str, Path]:
    """
    Run diffusion preprocessing with TransformRegistry integration.

    This is the main entry point for diffusion preprocessing.
    It creates and runs the workflow, then optionally warps outputs
    to MNI space using transforms from the TransformRegistry.

    Parameters
    ----------
    config : dict
        Configuration dictionary
    subject : str
        Subject identifier
    dwi_file : Path
        Input DWI file
    bval_file : Path
        b-value file
    bvec_file : Path
        b-vector file
    output_dir : Path
        Output directory
    work_dir : Path
        Working directory
    session : str, optional
        Session identifier
    run_bedpostx : bool
        Run BEDPOSTX (default: False)
    warp_to_mni : bool
        Warp outputs to MNI using TransformRegistry (default: True)

    Returns
    -------
    dict
        Dictionary with output file paths

    Examples
    --------
    >>> results = run_dwi_preprocessing(
    ...     config=config,
    ...     subject="sub-001",
    ...     dwi_file=Path("/data/rawdata/sub-001/dwi/sub-001_dwi.nii.gz"),
    ...     bval_file=Path("/data/rawdata/sub-001/dwi/sub-001_dwi.bval"),
    ...     bvec_file=Path("/data/rawdata/sub-001/dwi/sub-001_dwi.bvec"),
    ...     output_dir=Path("/data/derivatives/mri-preprocess"),
    ...     work_dir=Path("/tmp/work")
    ... )
    >>> print(results['fa'])
    """
    logger = logging.getLogger(__name__)

    # Get execution configuration and set Nipype config BEFORE creating workflow
    # This ensures hash_method is set when nodes are instantiated
    exec_config = get_execution_config(config)

    # Step 0: MP-PCA denoising + Gibbs removal before eddy (as in the multi-shell pipeline)
    logger.info("Step 0: Denoising (MP-PCA) and Gibbs-ringing removal")
    (dwi_file,), _ = denoise_dwi_series(
        [Path(dwi_file)], config, Path(work_dir) / 'denoise',
        record_dir=get_derivatives_dir(output_dir, 'mri-preprocess', subject, session) / 'dwi' / 'denoise',
    )

    # Create workflow
    wf = create_dwi_preprocessing_workflow(
        config=config,
        subject=subject,
        dwi_file=dwi_file,
        bval_file=bval_file,
        bvec_file=bvec_file,
        output_dir=output_dir,
        work_dir=work_dir,
        session=session,
        run_bedpostx=run_bedpostx
    )

    # Run workflow
    wf.run(**exec_config)

    # Collect outputs
    derivatives_dir = get_derivatives_dir(
        output_dir, 'mri-preprocess', subject, session
    )
    dwi_dir = derivatives_dir / 'dwi'
    dti_dir = dwi_dir / 'dti'

    outputs = {
        'eddy_corrected': list(dwi_dir.glob('*eddy_corrected*.nii.gz'))[0] if dwi_dir.exists() else None,
        'fa': list(dti_dir.glob('*FA.nii.gz'))[0] if dti_dir.exists() else None,
        'md': list(dti_dir.glob('*MD.nii.gz'))[0] if dti_dir.exists() else None,
        'mask': list(dwi_dir.glob('*mask.nii.gz'))[0] if dwi_dir.exists() else None,
    }

    # === CRITICAL: Use TransformRegistry for MNI warping ===
    # This demonstrates the compute-once-reuse-everywhere pattern
    if warp_to_mni and outputs['fa'] and outputs['md']:
        logger.info("Warping DTI metrics to MNI space using TransformRegistry...")

        # Load transforms from registry
        registry = create_transform_registry(config, subject, session)

        # Check if T1w�MNI transform exists
        if registry.has_transform('T1w', 'MNI152', 'nonlinear'):
            logger.info(" Found T1w�MNI152 transform in registry - reusing!")

            warp_file, affine_file = registry.get_nonlinear_transform('T1w', 'MNI152')

            from neurovrai.utils.workflow import get_reference_template
            mni_ref = get_reference_template('mni152_t1_2mm', config)

            # Warp FA to MNI
            import subprocess
            fa_mni = dti_dir / (outputs['fa'].stem.replace('.nii', '_mni.nii') + '.gz')
            cmd = [
                'applywarp',
                '--in=' + str(outputs['fa']),
                '--ref=' + str(mni_ref),
                '--warp=' + str(warp_file),
                '--out=' + str(fa_mni)
            ]
            subprocess.run(cmd, check=True)
            outputs['fa_mni'] = fa_mni
            logger.info(f"Created FA in MNI space: {fa_mni}")

            # Warp MD to MNI
            md_mni = dti_dir / (outputs['md'].stem.replace('.nii', '_mni.nii') + '.gz')
            cmd = [
                'applywarp',
                '--in=' + str(outputs['md']),
                '--ref=' + str(mni_ref),
                '--warp=' + str(warp_file),
                '--out=' + str(md_mni)
            ]
            subprocess.run(cmd, check=True)
            outputs['md_mni'] = md_mni
            logger.info(f"Created MD in MNI space: {md_mni}")

        else:
            logger.warning("� T1w�MNI152 transform not found in registry")
            logger.warning("  Run anatomical preprocessing first to compute transforms")

    return outputs


def run_dwi_singleshell_preprocessing(
    config: Dict[str, Any],
    subject: str,
    dwi_file: Path,
    bval_file: Path,
    bvec_file: Path,
    output_dir: Path = None,
    work_dir: Optional[Path] = None,
    session: Optional[str] = None,
    pe_direction: str = 'AP',
    readout_time: float = 0.05,
    run_bedpostx: bool = True
) -> Dict[str, Path]:
    """
    Run single-shell DWI preprocessing without TOPUP correction.

    This function handles single-shell acquisitions that lack reverse phase
    encoding data for TOPUP. It performs:
    1. Eddy correction (motion + eddy currents, no TOPUP distortion correction)
    2. Brain extraction
    3. DTI fitting (FA, MD, AD, RD)
    4. Optional BEDPOSTX
    5. Spatial normalization to FMRIB58_FA

    Parameters
    ----------
    config : dict
        Configuration dictionary
    subject : str
        Subject identifier
    dwi_file : Path
        Input DWI NIfTI file
    bval_file : Path
        b-value file
    bvec_file : Path
        b-vector file
    output_dir : Path
        Study root directory. Derivatives saved to {output_dir}/derivatives/{subject}/dwi/
    work_dir : Path, optional
        Working directory for temporary files
    session : str, optional
        Session identifier
    pe_direction : str, default='AP'
        Phase encoding direction ('AP', 'PA', 'LR', 'RL')
    readout_time : float, default=0.05
        Total readout time in seconds
    run_bedpostx : bool, default=True
        Run BEDPOSTX for fiber orientation estimation

    Returns
    -------
    dict
        Dictionary with output file paths

    Notes
    -----
    Single-shell data can only produce DTI metrics (FA, MD, AD, RD).
    Advanced models (DKI, NODDI) require multi-shell data and will be skipped.

    Examples
    --------
    >>> results = run_dwi_singleshell_preprocessing(
    ...     config=config,
    ...     subject="sub-001",
    ...     dwi_file=Path("dwi_b800.nii.gz"),
    ...     bval_file=Path("dwi_b800.bval"),
    ...     bvec_file=Path("dwi_b800.bvec"),
    ...     output_dir=Path("/data/study"),
    ...     pe_direction='AP',
    ...     readout_time=0.05
    ... )
    """
    logger = logging.getLogger(__name__)

    # Convert paths
    dwi_file = Path(dwi_file)
    bval_file = Path(bval_file)
    bvec_file = Path(bvec_file)
    output_dir = Path(output_dir)

    # Setup directories
    derivatives_dir = output_dir / 'derivatives' / subject / 'dwi'
    derivatives_dir.mkdir(parents=True, exist_ok=True)

    if work_dir is None:
        work_dir = output_dir / 'work' / subject / 'dwi_singleshell'
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Determine if BEDPOSTX should be run
    bedpostx_config = config.get('bedpostx', {})
    bedpostx_enabled = bedpostx_config.get('enabled', True)
    run_bedpostx = run_bedpostx and bedpostx_enabled

    logger.info("="*70)
    logger.info("SINGLE-SHELL DWI PREPROCESSING")
    logger.info("="*70)
    logger.info(f"Subject: {subject}")
    logger.info(f"Input DWI: {dwi_file.name}")
    logger.info(f"Phase encoding: {pe_direction}")
    logger.info(f"Readout time: {readout_time}s")
    logger.info(f"Output: {derivatives_dir}")
    logger.info(f"BEDPOSTX: {'enabled' if run_bedpostx else 'disabled'}")
    logger.info("")

    # Check b-values
    bvals = np.loadtxt(bval_file)
    unique_bvals = np.unique(bvals[bvals > 50])
    logger.info(f"Detected b-values: {unique_bvals}")
    if len(unique_bvals) > 1:
        logger.warning(f"Multiple b-values detected ({len(unique_bvals)}). Consider using multi-shell pipeline.")

    # Step 0: MP-PCA denoising + Gibbs removal before eddy (as in the multi-shell pipeline)
    logger.info("Step 0: Denoising (MP-PCA) and Gibbs-ringing removal")
    (dwi_file,), _ = denoise_dwi_series(
        [dwi_file], config, work_dir / 'denoise', record_dir=derivatives_dir / 'denoise'
    )

    # Get number of volumes
    n_vols = _get_nvols(dwi_file)
    logger.info(f"Number of volumes: {n_vols}")

    # Step 1: Create acqparams.txt for eddy
    logger.info("")
    logger.info("Step 1: Creating acquisition parameters for eddy")
    acqparams_file = work_dir / 'acqparams.txt'

    # Map direction to vector
    direction_map = {
        'AP': (0, -1, 0), 'j-': (0, -1, 0),
        'PA': (0, 1, 0), 'j': (0, 1, 0),
        'LR': (-1, 0, 0), 'i-': (-1, 0, 0),
        'RL': (1, 0, 0), 'i': (1, 0, 0),
    }

    if pe_direction not in direction_map:
        raise ValueError(f"Invalid PE direction: {pe_direction}. Use AP, PA, LR, or RL")

    pe_vec = direction_map[pe_direction]
    with open(acqparams_file, 'w') as f:
        f.write(f"{pe_vec[0]} {pe_vec[1]} {pe_vec[2]} {readout_time}\n")
    logger.info(f"  Created: {acqparams_file}")

    # Step 2: Create index.txt (all volumes map to line 1)
    logger.info("Step 2: Creating index file for eddy")
    index_file = work_dir / 'index.txt'
    with open(index_file, 'w') as f:
        f.write(' '.join(['1'] * n_vols) + '\n')
    logger.info(f"  Created: {index_file}")

    # Step 3: Create initial brain mask for eddy
    logger.info("")
    logger.info("Step 3: Creating initial brain mask")

    # Extract first b0 volume
    b0_file = work_dir / 'b0.nii.gz'
    b0_indices = np.where(bvals < 50)[0]
    if len(b0_indices) == 0:
        # No b0, use first volume
        logger.warning("No b=0 volume found, using first volume for mask")
        b0_idx = 0
    else:
        b0_idx = b0_indices[0]

    subprocess.run([
        'fslroi', str(dwi_file), str(b0_file), str(b0_idx), '1'
    ], check=True)

    # BET on b0
    b0_mask_file = work_dir / 'b0_brain_mask.nii.gz'
    subprocess.run([
        'bet', str(b0_file), str(work_dir / 'b0_brain'),
        '-f', '0.3', '-m'
    ], check=True)
    logger.info(f"  Brain mask: {b0_mask_file}")

    # Step 4: Run eddy correction
    logger.info("")
    logger.info("Step 4: Running eddy correction (without TOPUP)")

    eddy_config = config.get('diffusion', {}).get('eddy_config', {})
    use_cuda = eddy_config.get('use_cuda', True)

    eddy_output = work_dir / 'dwi_eddy'
    from neurovrai.preprocess.utils.dwi_inputs import eddy_command
    eddy_cmd = [
        eddy_command(use_cuda),
        f'--imain={dwi_file}',
        f'--mask={b0_mask_file}',
        f'--acqp={acqparams_file}',
        f'--index={index_file}',
        f'--bvecs={bvec_file}',
        f'--bvals={bval_file}',
        f'--out={eddy_output}',
        '--flm=linear',
        '--slm=linear',
        '--repol',
        '--data_is_shelled'
    ]

    logger.info(f"  Running: {' '.join(eddy_cmd)}")
    result = subprocess.run(eddy_cmd, capture_output=True, text=True)

    if result.returncode != 0:
        if use_cuda:
            logger.warning("CUDA eddy failed, trying CPU version")
            eddy_cmd[0] = 'eddy'
            result = subprocess.run(eddy_cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"Eddy failed: {result.stderr}")
            raise RuntimeError("Eddy correction failed")

    eddy_corrected = Path(str(eddy_output) + '.nii.gz')
    rotated_bvec = Path(str(eddy_output) + '.eddy_rotated_bvecs')
    logger.info(f"  Eddy corrected: {eddy_corrected.name}")

    # Copy to derivatives
    final_dwi = derivatives_dir / 'dwi_eddy_corrected.nii.gz'
    final_bvec = derivatives_dir / 'dwi_eddy_rotated.bvec'
    final_bval = derivatives_dir / 'dwi.bval'

    import shutil
    shutil.copy(eddy_corrected, final_dwi)
    shutil.copy(rotated_bvec, final_bvec)
    shutil.copy(bval_file, final_bval)

    # Step 5: Brain extraction on eddy-corrected data
    logger.info("")
    logger.info("Step 5: Brain extraction on eddy-corrected data")

    mean_dwi = derivatives_dir / 'dwi_mean.nii.gz'
    subprocess.run(['fslmaths', str(final_dwi), '-Tmean', str(mean_dwi)], check=True)

    mask_file = derivatives_dir / 'dwi_brain_mask.nii.gz'
    brain_file = derivatives_dir / 'dwi_brain.nii.gz'
    subprocess.run([
        'bet', str(mean_dwi), str(brain_file), '-f', '0.3', '-m'
    ], check=True)

    # Rename mask (bet creates _mask suffix)
    bet_mask = derivatives_dir / 'dwi_brain_mask.nii.gz'
    if bet_mask.exists():
        mask_file = bet_mask
    logger.info(f"  Brain mask: {mask_file.name}")

    # Step 6: DTI fitting
    logger.info("")
    logger.info("Step 6: Fitting diffusion tensor (DTIFit)")

    dti_dir = derivatives_dir / 'dti'
    dti_dir.mkdir(exist_ok=True)
    dti_basename = dti_dir / 'dti'

    # Fit on b=0 plus the shells up to diffusion.dti.max_bval (default 1000); dti.bval/dti.bvec
    # in dti/ record what the tensor was fitted on
    from neurovrai.preprocess.utils.dti_shells import dti_shell_settings, select_dti_volumes
    dti_max_bval, dti_tolerance = dti_shell_settings(config)
    dti_dwi, dti_bval, dti_bvec = select_dti_volumes(
        final_dwi, final_bval, final_bvec, dti_dir, dti_max_bval, dti_tolerance)
    logger.info(f"  Tensor fitted on b <= {dti_max_bval:g} s/mm² (plus b=0): {dti_bval}")

    subprocess.run([
        'dtifit',
        '-k', str(dti_dwi),
        '-m', str(mask_file),
        '-r', str(dti_bvec),
        '-b', str(dti_bval),
        '-o', str(dti_basename)
    ], check=True)
    if Path(dti_dwi) != Path(final_dwi):
        Path(dti_dwi).unlink()  # the subset image is only needed for the fit

    # Calculate AD and RD
    logger.info("  Calculating AD and RD...")
    ad_file, rd_file = calculate_ad_rd(
        l1_file=dti_dir / 'dti_L1.nii.gz',
        l2_file=dti_dir / 'dti_L2.nii.gz',
        l3_file=dti_dir / 'dti_L3.nii.gz',
        output_dir=dti_dir
    )

    fa_file = dti_dir / 'dti_FA.nii.gz'
    md_file = dti_dir / 'dti_MD.nii.gz'
    logger.info(f"  FA: {fa_file.name}")
    logger.info(f"  MD: {md_file.name}")
    logger.info(f"  AD: {ad_file.name}")
    logger.info(f"  RD: {rd_file.name}")

    # Collect outputs
    outputs = {
        'eddy_corrected': final_dwi,
        'bval': final_bval,
        'bvec': final_bvec,
        'mask': mask_file,
        'fa': fa_file,
        'md': md_file,
        'ad': ad_file,
        'rd': rd_file,
    }

    # Step 7: BEDPOSTX (optional)
    if run_bedpostx:
        logger.info("")
        logger.info("="*70)
        logger.info("Step 7: Running BEDPOSTX (fiber orientation estimation)")
        logger.info("="*70)

        # Create BEDPOSTX input directory
        bedpostx_input = derivatives_dir / 'bedpostx_input'
        bedpostx_input.mkdir(exist_ok=True)

        # BEDPOSTX requires specific file names
        shutil.copy(final_dwi, bedpostx_input / 'data.nii.gz')
        shutil.copy(mask_file, bedpostx_input / 'nodif_brain_mask.nii.gz')
        shutil.copy(final_bval, bedpostx_input / 'bvals')
        shutil.copy(final_bvec, bedpostx_input / 'bvecs')

        # Check for GPU
        bedpostx_gpu = bedpostx_config.get('use_gpu', True)

        bedpostx_cmd = 'bedpostx_gpu' if bedpostx_gpu else 'bedpostx'

        logger.info(f"  Running {bedpostx_cmd}...")
        result = subprocess.run([
            bedpostx_cmd, str(bedpostx_input)
        ], capture_output=True, text=True)

        if result.returncode != 0:
            if bedpostx_gpu:
                logger.warning("GPU BEDPOSTX failed, trying CPU version")
                result = subprocess.run([
                    'bedpostx', str(bedpostx_input)
                ], capture_output=True, text=True)

        # BEDPOSTX creates output in input.bedpostX
        bedpostx_created = bedpostx_input.with_suffix('.bedpostX')
        if bedpostx_created.exists():
            bedpostx_output = derivatives_dir / 'bedpostx'
            if bedpostx_output.exists():
                shutil.rmtree(bedpostx_output)
            shutil.move(str(bedpostx_created), str(bedpostx_output))
            outputs['bedpostx_dir'] = bedpostx_output
            logger.info(f"  BEDPOSTX output: {bedpostx_output}")
        else:
            logger.warning(f"  BEDPOSTX output not found")

    # Step 8: Spatial normalization to FMRIB58_FA
    logger.info("")
    logger.info("="*70)
    logger.info("Step 8: Normalizing to FMRIB58_FA template")
    logger.info("="*70)

    if fa_file.exists():
        try:
            norm_outputs = normalize_dwi_to_fmrib58(
                fa_file=fa_file,
                output_dir=derivatives_dir / 'normalized',
                fnirt_config=None
            )

            # Warp other metrics
            if norm_outputs.get('warp_field'):
                warped = apply_warp_to_metrics(
                    metrics={'md': md_file, 'ad': ad_file, 'rd': rd_file},
                    warp_field=norm_outputs['warp_field'],
                    ref_file=norm_outputs['reference'],
                    output_dir=derivatives_dir / 'normalized'
                )
                outputs.update({
                    'fa_mni': norm_outputs.get('fa_normalized'),
                    'md_mni': warped.get('md'),
                    'ad_mni': warped.get('ad'),
                    'rd_mni': warped.get('rd'),
                    'warp_to_mni': norm_outputs.get('warp_field'),
                })
                logger.info("  ✓ Normalization complete")
        except Exception as e:
            logger.warning(f"  Normalization failed: {e}")
    else:
        logger.warning("  FA file not found, skipping normalization")

    # Summary
    logger.info("")
    logger.info("="*70)
    logger.info("SINGLE-SHELL PREPROCESSING COMPLETE")
    logger.info("="*70)
    logger.info(f"Output directory: {derivatives_dir}")
    for key, path in outputs.items():
        if path and Path(path).exists():
            logger.info(f"  {key}: {Path(path).name}")

    return outputs


def _get_nvols(nifti_file: Path) -> int:
    """Get number of volumes in a 4D NIfTI file."""
    import nibabel as nib
    img = nib.load(str(nifti_file))
    shape = img.shape
    if len(shape) == 4:
        return shape[3]
    return 1
