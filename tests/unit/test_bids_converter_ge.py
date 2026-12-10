"""BIDS organisation of series whose filenames do not say what they are (GE: one protocol name
for the whole exam), and of an AP/PA pair."""
import json

from neurovrai.preprocess.dicom.bids_converter import BIDSConverter
from neurovrai.preprocess.utils.bids import build_bids_filename


def _converted(tmp_path, stem, desc, pe):
    nii = tmp_path / f'{stem}.nii.gz'
    nii.write_bytes(b'')
    (tmp_path / f'{stem}.json').write_text(json.dumps({'SeriesDescription': desc,
                                                       'PhaseEncodingDirection': pe}))
    for ext in ('bval', 'bvec'):
        (tmp_path / f'{stem}.{ext}').write_text('0\n')
    return nii


def test_dir_entity_in_filename():
    assert build_bids_filename('01', 'dwi', 'dwi', direction='AP') == 'sub-01_dir-AP_dwi.nii.gz'
    assert build_bids_filename('01', 'dwi', 'dwi', direction='PA', run=2) == 'sub-01_dir-PA_run-02_dwi.nii.gz'


def test_classifies_by_series_description_and_keeps_ap_pa(tmp_path):
    src = tmp_path / 'src'; src.mkdir()
    files = [_converted(src, 'dicom_mkm_neuro_wips_20261209_7', 'DTI 2 AS NODDI_PA', 'j'),
             _converted(src, 'dicom_mkm_neuro_wips_20261209_8', 'DTI 2 AS NODDI_AP', 'j-'),
             _converted(src, 'dicom_mkm_neuro_wips_20261209_2', '3D Ax T1 MP-RAGE', 'j')]
    cfg = {'sequence_mappings': {'dwi': ['DTI_2_AS_NODDI']}}
    conv = BIDSConverter(cfg, tmp_path / 'bids', 'pilot01')
    out = conv.organize_converted_files(files, src)
    names = sorted(p.name for p in out['dwi'])
    assert names == ['sub-pilot01_dir-AP_dwi.nii.gz', 'sub-pilot01_dir-PA_dwi.nii.gz']
    assert (tmp_path / 'bids' / 'sub-pilot01' / 'dwi' / 'sub-pilot01_dir-AP_dwi.bval').exists()


def test_same_name_becomes_runs_not_overwrite(tmp_path):
    src = tmp_path / 'src'; src.mkdir()
    files = [_converted(src, 'a_7', 'DTI NODDI', 'j-'), _converted(src, 'a_9', 'DTI NODDI', 'j-')]
    conv = BIDSConverter({'sequence_mappings': {'dwi': ['NODDI']}}, tmp_path / 'bids', 'p')
    out = conv.organize_converted_files(files, src)
    assert sorted(p.name for p in out['dwi']) == ['sub-p_dir-AP_dwi.nii.gz', 'sub-p_dir-AP_run-02_dwi.nii.gz']


def test_dataset_description_without_files(tmp_path):
    conv = BIDSConverter({'sequence_mappings': {}}, tmp_path / 'none_yet', 'p')
    conv.create_dataset_description()
    assert (tmp_path / 'none_yet' / 'dataset_description.json').exists()


def test_dcm2niix_command_uses_valid_compression_flags(tmp_path):
    from neurovrai.preprocess.dicom.converter import DCM2NIIXConverter
    conv = DCM2NIIXConverter.__new__(DCM2NIIXConverter)
    conv.dcm2niix_path = 'dcm2niix'; conv.compression_level = 6
    conv.merge_2d = True; conv.anonymize = False
    import logging; conv.logger = logging.getLogger('t')
    cmd = conv.build_command(tmp_path, tmp_path)
    i = cmd.index('-z')
    assert cmd[i + 1] == 'y' and '-6' in cmd


def test_modality_detection_ge_and_config():
    from neurovrai.preprocess.utils.dicom_converter import ModalityDetector as M
    assert M.detect_modality('DTI 2 AS NODDI_AP') == 'dwi'
    assert M.detect_modality('DTI_ADC map') is None
    assert M.detect_modality('3D Ax T1 MP-RAGE') is None
    assert M.detect_modality('3D Ax T1 MP-RAGE', {'t1w': ['MP-RAGE']}) == 'anat'
    assert M.detect_modality('Ax rsfMRI Run 1', {'rest': ['rsfMRI']}) == 'func'
    # IRC805's Philips names still resolve through the built-in list
    assert M.detect_modality('DelRec - DTI_2shell_b1000_b2000_MB4') == 'dwi'
