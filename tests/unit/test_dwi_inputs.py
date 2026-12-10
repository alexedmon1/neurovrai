"""Tests for neurovrai.preprocess.utils.dwi_inputs (sidecar PE/readout, b0 choice, shell exclusion)."""
import json

import nibabel as nib
import numpy as np
import pytest

from neurovrai.preprocess.utils.dwi_inputs import (
    acquisition_from_sidecars, b0_indices, exclude_bvalue_volumes,
)


def _series(tmp_path, name, bvals, pe=None, readout=None):
    n = len(bvals)
    data = np.arange(4 * 4 * 2 * n, dtype=np.float32).reshape(4, 4, 2, n)
    nii = tmp_path / f'{name}.nii.gz'
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(nii))
    np.savetxt(tmp_path / f'{name}.bval', np.array(bvals)[None, :], fmt='%g')
    vecs = np.tile([[1.0], [0.0], [0.0]], (1, n))
    np.savetxt(tmp_path / f'{name}.bvec', vecs, fmt='%.6f')
    meta = {}
    if pe:
        meta['PhaseEncodingDirection'] = pe
    if readout:
        meta['TotalReadoutTime'] = readout
    if meta:
        (tmp_path / f'{name}.json').write_text(json.dumps(meta))
    return nii, tmp_path / f'{name}.bval', tmp_path / f'{name}.bvec'


def test_sidecars_override_config(tmp_path):
    ap, _, _ = _series(tmp_path, 'ap', [0, 700], pe='j-', readout=0.0378)
    pa, _, _ = _series(tmp_path, 'pa', [0, 700], pe='j', readout=0.0378)
    acq = acquisition_from_sidecars(ap, pa, config_pe='PA', config_readout=0.05)
    assert acq['pe_direction'] == 'j-' and acq['rev_pe_direction'] == 'j'
    assert acq['readout_time'] == pytest.approx(0.0378)
    assert acq['source']['pe_direction'].startswith('sidecar')


def test_config_fills_missing_sidecar(tmp_path):
    ap, _, _ = _series(tmp_path, 'ap', [0, 700])
    pa, _, _ = _series(tmp_path, 'pa', [0, 700])
    acq = acquisition_from_sidecars(ap, pa, config_pe='PA', config_readout=0.06)
    assert acq['pe_direction'] == 'j' and acq['rev_pe_direction'] == 'j-'
    assert acq['readout_time'] == pytest.approx(0.06)
    assert acq['source']['readout_time'] == 'config'


def test_same_direction_rejected(tmp_path):
    ap, _, _ = _series(tmp_path, 'ap', [0, 700], pe='j-')
    ap2, _, _ = _series(tmp_path, 'ap2', [0, 700], pe='j-')
    with pytest.raises(ValueError, match='opposite'):
        acquisition_from_sidecars(ap, ap2)


def test_b0_indices():
    assert b0_indices([700, 0, 2000, 5, 0], 5, 2) == [1, 3]
    assert b0_indices(None, 3, 2) == [0, 1]
    with pytest.raises(ValueError):
        b0_indices([700, 0], 2, 2)


def test_exclude_bvalues(tmp_path):
    nii, bval, bvec = _series(tmp_path, 'dwi', [0, 300, 700, 300, 2000, 0], pe='j-')
    out, ob, ov, rec = exclude_bvalue_volumes([nii], [bval], [bvec], [300], tmp_path / 'ex')
    assert np.loadtxt(ob[0]).tolist() == [0, 700, 2000, 0]
    assert nib.load(str(out[0])).shape[-1] == 4
    assert np.loadtxt(ov[0]).shape == (3, 4)
    assert rec['series'][0]['dropped_indices'] == [1, 3]
    assert (tmp_path / 'ex' / 'dwi_excl.json').exists()
    with pytest.raises(ValueError):
        exclude_bvalue_volumes([nii], [bval], [bvec], [0], tmp_path / 'ex2')


def test_exclude_nothing_passes_through(tmp_path):
    nii, bval, bvec = _series(tmp_path, 'dwi', [0, 700, 2000])
    out, _, _, _ = exclude_bvalue_volumes([nii], [bval], [bvec], [300], tmp_path / 'ex')
    assert out[0] == nii


def test_discover_splits_ap_pa_series(tmp_path):
    from neurovrai.preprocess.utils.dwi_inputs import discover_dwi_inputs
    ap, _, _ = _series(tmp_path, '8_mkm_neuro_wips_20261209_EPI2', [0, 700, 2000], pe='j-')
    pa, _, _ = _series(tmp_path, '7_mkm_neuro_wips_20261209_EPI2', [0, 700, 2000], pe='j')
    dwi, rev, rec = discover_dwi_inputs(tmp_path)
    assert dwi == [ap] and rev == [pa] and rec['main_pe_direction'] == 'j-'
    dwi, rev, rec = discover_dwi_inputs(tmp_path, main_pe='PA')
    assert dwi == [pa] and rev == [ap]


def test_discover_philips_unchanged(tmp_path):
    from neurovrai.preprocess.utils.dwi_inputs import discover_dwi_inputs
    a, _, _ = _series(tmp_path, '703_DTI_1shell_b3000', [0, 3000])
    b, _, _ = _series(tmp_path, '903_DTI_2shell_b1000_b2000', [0, 1000, 2000])
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), str(tmp_path / '601_SE_EPI_Posterior.nii.gz'))
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), str(tmp_path / '904_DTI__ADC.nii.gz'))
    dwi, rev, rec = discover_dwi_inputs(tmp_path)
    assert dwi == [a, b] and [p.name for p in rev] == ['601_SE_EPI_Posterior.nii.gz']
    assert rec['split_by_direction'] is False


def test_eddy_command_prefers_versioned_cuda(tmp_path, monkeypatch):
    import os
    from neurovrai.preprocess.utils.dwi_inputs import eddy_command, require_fsl
    for n in ('eddy', 'eddy_cpu', 'eddy_cuda10.2', 'eddy_cuda11.0'):
        f = tmp_path / n; f.write_text('#!/bin/sh\n'); f.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path)); monkeypatch.delenv('FSLDIR', raising=False)
    assert eddy_command(True).endswith('eddy_cuda11.0')
    assert eddy_command(False) == 'eddy_cpu'
    (tmp_path / 'eddy_cuda11.0').unlink(); (tmp_path / 'eddy_cuda10.2').unlink()
    assert eddy_command(True) == 'eddy'
    with pytest.raises(RuntimeError, match='FSL not found'):
        require_fsl(('topup',))


def test_eddy_node_uses_resolved_command(tmp_path, monkeypatch):
    import pickle
    from neurovrai.preprocess.workflows.dwi_preprocess import create_eddy_node
    f = tmp_path / 'eddy_cuda11.0'; f.write_text('#!/bin/sh\n'); f.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path))
    node = create_eddy_node({'diffusion': {'eddy': {'use_cuda': True}}})
    assert node.interface.cmd.endswith('eddy_cuda11.0')
    again = pickle.loads(pickle.dumps(node.interface))
    assert again.cmd.endswith('eddy_cuda11.0')
