import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
from pathlib import Path
import pytest
from ase.io.espresso import read_fortran_namelist
import io
import qe_phonon_fftw_runtime_20261119 as m


def fixture(magnetic=True):
    text="""&CONTROL
 calculation = 'scf'
 disk_io = 'minimal'
/
&SYSTEM
 nspin = %d
 ibrav = 0
/
&ELECTRONS
 conv_thr = 1e-10
 electron_maxstep = 200
 mixing_beta = 0.2
/
K_POINTS automatic
6 6 6 0 0 0
HUBBARD (ortho-atomic)
U Mn-3d 3.5
"""%(2 if magnetic else 1)
    data,_=read_fortran_namelist(io.StringIO(text))
    return text,data


def gate():
    pairs=[dict(system=s,left='low',right=mode,available=True,passed=True) for s in m.SYSTEMS for mode in ['low_repeat','minimal']]
    branches=[dict(system=s,available=True,passed=True) for s in ['SrMnO3','LaMnO3']]
    keys={s+'__'+mode:{} for s in m.SYSTEMS for mode in ['low','low_repeat','minimal']+(['random_control'] if s!='CsPbI3_black' else [])}
    p=dict(passed=True,cases=11,decoded_cases=11,comparisons=pairs,initializer_branch_checks=branches)
    a=dict(audit_completed=True,passed=True,all_outputs_independently_decoded=True,expected_outputs=11,independently_decoded_outputs=11,
           failures={},original_decisions_independently_reproduced=True,original_collector_passed=True,audits=keys,source_receipts=keys,
           comparisons=copy.deepcopy(pairs),initializer_branch_checks=copy.deepcopy(branches))
    return p,a


def test_magnetic_precision_changes_keep_all_other_fields_and_cards():
    text,data=fixture();original=copy.deepcopy(data);new,d=m.adapt_input(text,data,True)
    before,cards=read_fortran_namelist(io.StringIO(text));after,cards2=read_fortran_namelist(io.StringIO(new))
    assert cards==cards2 and data==original
    after['electrons'].pop('startingwfc');after['electrons'].update(conv_thr=1e-10,electron_maxstep=200)
    assert before==after and d['electrons']['mixing_beta']==.2


def test_nonspin_input_is_byte_identical():
    text,data=fixture(False);new,d=m.adapt_input(text,data,False)
    assert new==text and d==data


def test_mismatched_spin_and_ambiguous_initializer_rejected():
    text,data=fixture()
    with pytest.raises(ValueError):m.adapt_input(text,data,False)
    with pytest.raises(ValueError):m.adapt_input(text.replace('&ELECTRONS\n',"&ELECTRONS\n startingwfc='random'\n"),data,True)


def test_environment_is_scoped_cpu_single_thread_and_clears_floor(tmp_path):
    parent=dict(CUDA_VISIBLE_DEVICES='0,1',OMP_NUM_THREADS='8',ATOMLENS_QE_EIGEN_FLOOR='1e-15')
    env=m.runtime_environment(tmp_path,tmp_path/'run',parent)
    assert env['CUDA_VISIBLE_DEVICES']=='' and env['OMP_NUM_THREADS']=='1' and 'ATOMLENS_QE_EIGEN_FLOOR' not in env
    assert env['ATOMLENS_FFTW_MODE']=='estimate' and parent['OMP_NUM_THREADS']=='8'
    with pytest.raises(ValueError):m.runtime_environment(tmp_path,tmp_path.parent/'outside',parent)


def test_only_full_gate_passes():
    p,a=gate();assert m.require_complete_io_gate(p,a)
    a['audits']=dict(a['audits']);a['audits'].pop('LaMnO3__random_control')
    with pytest.raises(ValueError):m.require_complete_io_gate(p,a)


@pytest.mark.parametrize('kind',['failed','unavailable','missing','duplicate','audit_disagrees'])
def test_no_failed_or_missing_comparison_opens_gate(kind):
    p,a=gate()
    if kind=='failed':p['comparisons'][0]['passed']=False
    elif kind=='unavailable':p['comparisons'][0]['available']=False
    elif kind=='missing':p['initializer_branch_checks'].pop()
    elif kind=='duplicate':p['comparisons'][0]=dict(p['comparisons'][1])
    else:a['comparisons'][0]['passed']=False
    with pytest.raises(ValueError):m.require_complete_io_gate(p,a)
