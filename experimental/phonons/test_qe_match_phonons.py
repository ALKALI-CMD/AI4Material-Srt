"""Coverage, matched k sampling and immutable SCF evidence checks."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
from pathlib import Path
import numpy as np
import pytest

import qe_matched_phonons as workflow
import qe_identity_reference as reference
import matched_phonon_core as core
from test_matched_phonon_core import perovskite


def test_registered_panel_preserves_size_displacement_and_cartesian_coverage():
    counts=workflow.registered_counts()
    assert counts['SCFs_per_material']==1443 and counts['displacements_per_case']==240
    assert counts['unique_baselines_per_material']==3
    required=[workflow.PAIRS[i] for i in workflow.REQUIRED_PAIRS]
    assert ('sc2_d005','sc3_d005','supercell') in required
    assert ('sc3_d0025','sc3_d00125','displacement') in required
    assert len({c['name'] for c in workflow.CASES})==len(workflow.CASES)


def test_supercell_kpoint_density_is_identical_in_all_directions():
    base=dict(name='cut2_k4',ecutwfc_Ry=95.,ecutrho_Ry=1140.,kmesh=[4]*3)
    for case in workflow.CASES:
        result=workflow.settings_for(base,case)
        np.testing.assert_array_equal(np.asarray(result['kmesh'])*case['repeats'],[6]*3)
        assert result['ecutwfc_Ry']==base['ecutwfc_Ry'] and result['ecutrho_Ry']==base['ecutrho_Ry']
    bad=copy.deepcopy(workflow.CASES[2]);bad['kmesh']=[3,2,3]
    with pytest.raises(ValueError):workflow.settings_for(base,bad)


def test_reused_scf_requires_all_raw_artifacts_exact_protocol_and_no_failure(tmp_path):
    required=['input.in','input_manifest.json','pw.out','scratch/reference.save/data-file-schema.xml']
    for name in required:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('registered output '+name)
    row=dict(passed=True,protocol_sha256='frozen-protocol',artifacts_sha256={n:workflow.sha(tmp_path/n) for n in required})
    workflow.verify_force_receipt(tmp_path,row,'frozen-protocol')
    missing=copy.deepcopy(row);missing['artifacts_sha256'].pop(required[-1])
    with pytest.raises(ValueError):workflow.verify_force_receipt(tmp_path,missing,'frozen-protocol')
    with pytest.raises(ValueError):workflow.verify_force_receipt(tmp_path,row,'different-protocol')
    failed=copy.deepcopy(row);failed['passed']=False
    with pytest.raises(ValueError):workflow.verify_force_receipt(tmp_path,failed,'frozen-protocol')
    (tmp_path/'pw.out').write_text('altered')
    with pytest.raises(ValueError):workflow.verify_force_receipt(tmp_path,row,'frozen-protocol')


@pytest.mark.parametrize('system',['SrMnO3','LaMnO3','CsPbI3_black'])
@pytest.mark.parametrize('repeat',[1,2,3])
def test_qe_writer_preserves_supercell_spin_identity_for_opposite_displacements(tmp_path,system,repeat):
    pytest.importorskip('phonopy')
    atoms=perovskite(system);ph,mapping=core.build(atoms,[repeat]*3,.005)
    profile=dict(functional='PBEsol' if system=='SrMnO3' else 'PBE',
        U_eV=3. if system=='SrMnO3' else 3.5 if system=='LaMnO3' else 0.,
        order='G-AFM' if system=='SrMnO3' else 'A-AFM-z' if system=='LaMnO3' else 'nonspin',
        initial_Mn_muB=3. if system=='SrMnO3' else 4. if system=='LaMnO3' else 0.)
    metadata={s:dict(filename=s+'.UPF') for s in set(atoms.get_chemical_symbols())}
    level=dict(ecutwfc_Ry=95.,ecutrho_Ry=1140.,kmesh=[6//repeat]*3)
    for cell in [ph.supercell,*ph.supercells_with_displacements[:2]]:
        sc=core.ase_supercell(cell)
        text,identity,data=workflow.make_force_input(sc,profile,level,tmp_path,metadata,tmp_path)
        assert identity['numbers']==sc.numbers.tolist()
        np.testing.assert_array_equal(identity['initial_magnetic_moments_muB'],mapping['supercell_initial_moments_muB'])
        assert data['control']['calculation']=='scf'
        assert data['control']['disk_io']=='minimal'
        if profile['order']!='nonspin':assert 'HUBBARD (ortho-atomic)' in text
