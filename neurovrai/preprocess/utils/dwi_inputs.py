"""Input handling for multi-shell DWI before TOPUP and eddy.

Three things the multi-shell entry point used to take on trust:

* **Phase-encoding direction and readout time** came only from the study config
  (``diffusion.topup.pe_direction`` / ``readout_time``, defaults AP and 0.05 s). dcm2niix writes
  both into each series' JSON sidecar (``PhaseEncodingDirection``, ``TotalReadoutTime``), and a
  study whose two series run in opposite directions (AP and PA, each processed as the main series
  in turn) cannot be described by one config value. :func:`acquisition_from_sidecars` reads the
  sidecars and falls back to the config only for what they do not say.
* **Which volumes TOPUP sees.** The first volume of the DWI and of the reverse-PE input was
  taken as its b=0. That holds for SE-EPI b0 series and for most DWI series, but not for a full
  reverse-PE DWI series ordered differently. :func:`b0_indices` picks b=0 volumes from the
  b-values, when there are any.
* **Shells left out of the protocol.** ``diffusion.exclude_bvalues`` drops whole shells from each
  series before denoising, so a shorter protocol (e.g. without its b=300 shell) can be
  emulated from the full acquisition, and the record says so.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

B0_THRESHOLD = 50.0

# BIDS PhaseEncodingDirection <-> the labels the TOPUP helpers accept
_BIDS_TO_LABEL = {'j-': 'AP', 'j': 'PA', 'i-': 'LR', 'i': 'RL'}
_OPPOSITE = {'j-': 'j', 'j': 'j-', 'i-': 'i', 'i': 'i-', 'k-': 'k', 'k': 'k-'}
_LABEL_TO_BIDS = {v: k for k, v in _BIDS_TO_LABEL.items()}


def _strip_nii(path: Path) -> Path:
    path = Path(path)
    name = path.name
    for ext in ('.nii.gz', '.nii'):
        if name.endswith(ext):
            return path.with_name(name[: -len(ext)])
    return path


def sidecar_for(nifti: Path) -> Optional[Path]:
    """The JSON sidecar next to a NIfTI file, or None."""
    js = _strip_nii(nifti).with_suffix('.json')
    return js if js.exists() else None


def bval_for(nifti: Path) -> Optional[Path]:
    """The .bval file next to a NIfTI file, or None."""
    bv = _strip_nii(nifti).with_suffix('.bval')
    return bv if bv.exists() else None


def _read_sidecar(nifti: Path) -> Dict[str, Any]:
    js = sidecar_for(nifti)
    if js is None:
        return {}
    try:
        return json.loads(js.read_text())
    except (OSError, ValueError) as exc:
        logger.warning(f"Could not read sidecar {js}: {exc}")
        return {}


def _to_bids_direction(value: str) -> str:
    """'AP'/'PA'/'LR'/'RL' or a BIDS direction -> BIDS direction ('j-', 'j', ...)."""
    value = str(value).strip()
    if value in _OPPOSITE:
        return value
    if value.upper() in _LABEL_TO_BIDS:
        return _LABEL_TO_BIDS[value.upper()]
    raise ValueError(f"Unknown phase-encoding direction: {value!r}")


def acquisition_from_sidecars(
    dwi_file: Path,
    rev_file: Optional[Path],
    config_pe: Optional[str] = None,
    config_readout: Optional[float] = None,
    use_sidecars: bool = True,
) -> Dict[str, Any]:
    """Phase-encoding direction and total readout time of the DWI and reverse-PE inputs.

    The sidecar wins where it has the value (``PhaseEncodingDirection``; ``TotalReadoutTime``,
    else ``EstimatedTotalReadoutTime``); the config fills what it lacks. The reverse-PE input's
    direction is taken from its own sidecar when present and must be opposite to the DWI's;
    otherwise it is the DWI's direction reversed.

    Returns a dict with ``pe_direction`` / ``rev_pe_direction`` (BIDS form, e.g. 'j-'),
    ``readout_time`` / ``rev_readout_time`` (s) and ``source`` (where each came from), for the
    record.
    """
    source: Dict[str, str] = {}
    dwi_meta = _read_sidecar(dwi_file) if use_sidecars else {}
    rev_meta = _read_sidecar(rev_file) if (use_sidecars and rev_file) else {}

    if dwi_meta.get('PhaseEncodingDirection'):
        pe = _to_bids_direction(dwi_meta['PhaseEncodingDirection'])
        source['pe_direction'] = f'sidecar:{sidecar_for(dwi_file).name}'
    else:
        pe = _to_bids_direction(config_pe or 'AP')
        source['pe_direction'] = 'config' if config_pe else 'default'

    def _readout(meta: Dict[str, Any], label: str) -> Optional[float]:
        for key in ('TotalReadoutTime', 'EstimatedTotalReadoutTime'):
            if meta.get(key):
                source[label] = f'sidecar:{key}'
                return float(meta[key])
        return None

    readout = _readout(dwi_meta, 'readout_time')
    if readout is None:
        readout = float(config_readout) if config_readout else 0.05
        source['readout_time'] = 'config' if config_readout else 'default'

    if rev_meta.get('PhaseEncodingDirection'):
        rev_pe = _to_bids_direction(rev_meta['PhaseEncodingDirection'])
        source['rev_pe_direction'] = f'sidecar:{sidecar_for(rev_file).name}'
        if rev_pe != _OPPOSITE[pe]:
            raise ValueError(
                f"Reverse phase-encoding input {rev_file} runs {rev_pe}, but the DWI runs {pe}; "
                f"TOPUP needs opposite directions."
            )
    else:
        rev_pe = _OPPOSITE[pe]
        source['rev_pe_direction'] = 'reversed from pe_direction'

    rev_readout = _readout(rev_meta, 'rev_readout_time') if rev_meta else None
    if rev_readout is None:
        rev_readout = readout
        source['rev_readout_time'] = 'same as readout_time'

    return {
        'pe_direction': pe,
        'rev_pe_direction': rev_pe,
        'readout_time': readout,
        'rev_readout_time': rev_readout,
        'source': source,
    }


def b0_indices(bvals: Optional[Sequence[float]], n_volumes: int, n: int = 1,
               threshold: float = B0_THRESHOLD) -> List[int]:
    """The first ``n`` b=0 volume indices; the first ``n`` volumes when b-values are unknown.

    Raises ValueError when b-values are given and fewer than ``n`` are b=0.
    """
    n = max(1, int(n))
    if bvals is None:
        return list(range(min(n, n_volumes)))
    bvals = np.asarray(bvals, dtype=float).ravel()
    if bvals.size != n_volumes:
        raise ValueError(f"{bvals.size} b-values for {n_volumes} volumes")
    idx = np.flatnonzero(bvals <= threshold)
    if idx.size < n:
        raise ValueError(f"Asked for {n} b=0 volume(s) but found {idx.size}")
    return [int(i) for i in idx[:n]]


def exclude_bvalue_volumes(
    dwi_files: Sequence[Path],
    bval_files: Sequence[Path],
    bvec_files: Sequence[Path],
    exclude: Iterable[float],
    out_dir: Path,
    tolerance: float = B0_THRESHOLD,
) -> Tuple[List[Path], List[Path], List[Path], Dict[str, Any]]:
    """Write each series without the volumes on the excluded shells.

    A volume is dropped when its b-value is within ``tolerance`` of any value in ``exclude``.
    b=0 cannot be excluded (TOPUP, eddy and every model need it). Series with nothing to drop
    are passed through unchanged. The JSON sidecar is copied next to each subset, so the
    acquisition parameters still travel with it.

    Returns the new (dwi, bval, bvec) lists and a record of what was dropped per series.
    """
    import nibabel as nib
    import shutil

    exclude = sorted({float(b) for b in exclude})
    if any(b <= tolerance for b in exclude):
        raise ValueError("diffusion.exclude_bvalues cannot include b=0")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_dwi, new_bval, new_bvec = [], [], []
    record: Dict[str, Any] = {'exclude_bvalues': exclude, 'tolerance': tolerance, 'series': []}

    for dwi, bval, bvec in zip(dwi_files, bval_files, bvec_files):
        bvals = np.loadtxt(bval, ndmin=1).ravel()
        bvecs = np.loadtxt(bvec, ndmin=2)
        if bvecs.shape[0] != 3 and bvecs.shape[1] == 3:
            bvecs = bvecs.T
        drop = np.zeros(bvals.size, dtype=bool)
        for b in exclude:
            drop |= np.abs(bvals - b) <= tolerance
        keep = np.flatnonzero(~drop)
        entry = {'input': str(dwi), 'n_volumes_in': int(bvals.size),
                 'dropped_indices': [int(i) for i in np.flatnonzero(drop)],
                 'n_volumes_out': int(keep.size)}
        record['series'].append(entry)

        if not drop.any():
            new_dwi.append(Path(dwi)); new_bval.append(Path(bval)); new_bvec.append(Path(bvec))
            entry['output'] = str(dwi)
            continue

        stem = _strip_nii(Path(dwi)).name + '_excl'
        out_nii = out_dir / f'{stem}.nii.gz'
        out_bval = out_dir / f'{stem}.bval'
        out_bvec = out_dir / f'{stem}.bvec'
        img = nib.load(str(dwi))
        if img.shape[-1] != bvals.size:
            raise ValueError(f"{dwi} has {img.shape[-1]} volumes but {bval} has {bvals.size}")
        data = np.asanyarray(img.dataobj)[..., keep]
        hdr = img.header.copy()
        nib.save(nib.Nifti1Image(data, img.affine, hdr), str(out_nii))
        np.savetxt(out_bval, bvals[keep][None, :], fmt='%g')
        np.savetxt(out_bvec, bvecs[:, keep], fmt='%.6f')
        js = sidecar_for(Path(dwi))
        if js is not None:
            shutil.copy2(js, out_dir / f'{stem}.json')
        logger.info(f"  {Path(dwi).name}: dropped {int(drop.sum())} volume(s) on "
                    f"b={exclude}; {keep.size} kept")
        entry['output'] = str(out_nii)
        new_dwi.append(out_nii); new_bval.append(out_bval); new_bvec.append(out_bvec)

    return new_dwi, new_bval, new_bvec, record


# Scanner-made maps that sit beside the DWI series (Philips dWIP/facWIP/isoWIP, ADC, GE/Siemens
# trace and FA images); never inputs
_DERIVED_MARKERS = ('__ADC', '_ADC', 'dWIP_DTI', 'facWIP_DTI', 'isoWIP_DTI', 'TRACEW', '_ColFA', '_FA.')


def _nvols(nii: Path) -> int:
    import nibabel as nib
    shape = nib.load(str(nii)).shape
    return shape[3] if len(shape) == 4 else 1


def discover_dwi_inputs(
    dwi_dir: Path,
    main_pe: Optional[str] = None,
    fmap_dir: Optional[Path] = None,
) -> Tuple[List[Path], List[Path], Dict[str, Any]]:
    """Find the DWI series to process and the reverse phase-encoding images for TOPUP.

    A DWI series is a NIfTI with a .bval beside it (scanner-made maps excluded); this does not
    depend on how the series is named, which varies by scanner (GE names its files from the
    exam's protocol, with no 'DTI' in them). Reverse-PE b=0 images are SE-EPI series without a
    .bval (``*SE_EPI*`` or BIDS ``*_epi`` in ``dwi_dir`` or ``fmap_dir``).

    When the DWI series run in more than one phase-encoding direction (sidecar
    ``PhaseEncodingDirection``, e.g. a full AP and a full PA acquisition), they are not merged:
    the series in ``main_pe`` (BIDS 'j-' or a label 'AP'/'PA'/...; by default the direction with
    the most volumes, AP on a tie) are processed, and those in the opposite direction become
    reverse-PE inputs, from which TOPUP takes only b=0 volumes. Series whose sidecar has no
    direction (Philips writes only the axis) are taken as one acquisition, as before.

    Returns (dwi_files, rev_files, record).
    """
    dwi_dir = Path(dwi_dir)
    niftis = sorted(dwi_dir.glob('*.nii.gz'))
    dwi = [f for f in niftis if bval_for(f) is not None
           and not any(m in f.name for m in _DERIVED_MARKERS)]
    rev = [f for f in niftis if bval_for(f) is None and ('SE_EPI' in f.name or f.name.endswith('_epi.nii.gz'))]
    if fmap_dir and Path(fmap_dir).exists():
        rev += sorted(Path(fmap_dir).glob('*_epi.nii.gz'))

    groups: Dict[Optional[str], List[Path]] = {}
    for f in dwi:
        pe = _read_sidecar(f).get('PhaseEncodingDirection')
        groups.setdefault(_to_bids_direction(pe) if pe else None, []).append(f)
    record: Dict[str, Any] = {'directions': {str(k): [p.name for p in v] for k, v in groups.items()}}

    directed = {k: v for k, v in groups.items() if k is not None}
    if len(directed) <= 1:
        record['split_by_direction'] = False
        return dwi, rev, record

    if main_pe:
        main = _to_bids_direction(main_pe)
        if main not in directed:
            raise ValueError(f"diffusion.main_pe_direction is {main_pe}, but the DWI series run "
                             f"{sorted(directed)}")
        record['main_from'] = 'config'
    else:
        vols = {k: sum(_nvols(f) for f in v) for k, v in directed.items()}
        top = max(vols.values())
        tied = sorted(k for k, n in vols.items() if n == top)
        main = 'j-' if 'j-' in tied else tied[0]
        record['main_from'] = 'most volumes' if len(tied) == 1 else 'tie: AP (j-) preferred'
    opposite = _OPPOSITE[main]
    record.update({'split_by_direction': True, 'main_pe_direction': main,
                   'reverse_from_dwi': [p.name for p in directed.get(opposite, [])]})
    others = [k for k in directed if k not in (main, opposite)]
    if others:
        logger.warning(f"DWI series in directions {others} are neither {main} nor its reverse; ignored")
    main_files = directed[main] + groups.get(None, [])
    return main_files, directed.get(opposite, []) + rev, record


def require_fsl(tools: Sequence[str] = ('fslmerge', 'topup', 'bet', 'dtifit')) -> None:
    """Raise before any work is done when FSL is not on PATH.

    A job started from a non-login shell (ssh host 'cmd', cron) often has no FSLDIR and no FSL
    on PATH; the DWI workflow then denoised for most of an hour and failed at its first FSL
    call. Checking first costs nothing.
    """
    import shutil
    missing = [t for t in tools if shutil.which(t) is None]
    if missing:
        import os
        raise RuntimeError(
            f"FSL not found on PATH (missing: {', '.join(missing)}; FSLDIR={os.environ.get('FSLDIR', 'unset')}). "
            "Start the job from a shell that has sourced $FSLDIR/etc/fslconf/fsl.sh, or set FSLDIR and "
            "put $FSLDIR/share/fsl/bin on PATH."
        )


def eddy_command(use_cuda: bool = True) -> str:
    """The eddy executable to call.

    nipype's Eddy runs ``eddy_cuda`` when use_cuda is set, but FSL 6.0.7 installs a versioned
    ``eddy_cuda11.0`` (and newer, others) and an ``eddy`` that dispatches to the GPU build when a
    GPU is usable, with no ``eddy_cuda``. With use_cuda: ``eddy_cuda`` if present, else the newest
    ``eddy_cuda<version>`` on PATH or in $FSLDIR/bin, else ``eddy``. Without: ``eddy_cpu``, else
    ``eddy_openmp``, else ``eddy``.
    """
    import os
    import re
    import shutil
    if use_cuda:
        if shutil.which('eddy_cuda'):
            return 'eddy_cuda'
        found = {}
        dirs = os.environ.get('PATH', '').split(os.pathsep)
        if os.environ.get('FSLDIR'):
            dirs += [os.path.join(os.environ['FSLDIR'], 'bin'), os.path.join(os.environ['FSLDIR'], 'share', 'fsl', 'bin')]
        for d in dirs:
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for n in names:
                m = re.fullmatch(r'eddy_cuda(\d+(?:\.\d+)*)', n)
                if m and os.access(os.path.join(d, n), os.X_OK):
                    found.setdefault(tuple(int(x) for x in m.group(1).split('.')), os.path.join(d, n))
        if found:
            return found[max(found)]
        logger.warning("No eddy_cuda build found; using 'eddy' (FSL >= 6.0.6 runs the GPU build when it can)")
        return 'eddy'
    for name in ('eddy_cpu', 'eddy_openmp'):
        if shutil.which(name):
            return name
    return 'eddy'
