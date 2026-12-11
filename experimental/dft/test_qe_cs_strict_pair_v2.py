import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import numpy as np
import pytest
import diagnose_qe_cs_strict_pair_20261119_v2 as a


def values():
    return {k:dict(energy_total_eV=-1.,forces_eV_per_A=np.zeros((5,3)).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist()) for k in a.KEYS}


def test_input_change_is_bounded_to_registered_controls():
    text="outdir = '/old/scratch'\n&ELECTRONS\nelectron_maxstep = 200\nconv_thr = 1e-10\nmixing_beta = 0.2\n/\nnspin = 1\necutwfc = 40\n"
    new=a.make_input(text,Path('/new'))
    assert a.invariant_input(new)==a.invariant_input(text)
    assert "startingwfc      = 'atomic'" in new and 'conv_thr = 1e-18' in new and 'electron_maxstep = 600' in new
    with pytest.raises(ValueError):a.make_input(text.replace('1e-10','1e-12'),Path('/new'))


def test_all_six_pairs_and_stress_failure_propagation():
    v=values();v['GPU_1']['stress_tension_positive_GPa'][1][1]=2e-7
    rows=a.comparisons(v);assert len(rows)==6
    bad=[x for x in rows if not x['passed']]
    assert len(bad)==3 and all(x['failed_components']==['stress_tension_positive_GPa'] for x in bad)


def test_missing_case_remains_unavailable():
    v=values();del v['CPU_1'];rows=a.comparisons(v)
    unavailable=[x for x in rows if not x['available']]
    assert len(unavailable)==3 and all(not x['passed'] and 'differences' not in x for x in unavailable)


@pytest.mark.parametrize('fault',['shape','nan'])
def test_invalid_arrays_are_not_accepted(fault):
    v=values()
    if fault=='shape':v['GPU_0']['forces_eV_per_A'].pop()
    else:v['GPU_0']['energy_total_eV']=float('nan')
    with pytest.raises(ValueError):a.comparisons(v)


def test_live_predecessor_is_not_replaced(monkeypatch):
    monkeypatch.setattr(a,'actual',lambda h:dict(live=True,state='R'))
    ready,state=a.dependency_ready(dict(handle={},completion='absent',protocol_sha256='none'))
    assert not ready and state['live']


def test_missing_predecessor_completion_halts(monkeypatch,tmp_path):
    monkeypatch.setattr(a,'ROOT',tmp_path);monkeypatch.setattr(a,'actual',lambda h:dict(live=False))
    with pytest.raises(RuntimeError):a.dependency_ready(dict(handle={},completion='absent',protocol_sha256='none'))


def test_pseudopotentials_use_declared_functional_subdirectory(tmp_path):
    root=tmp_path/'sssp';base=root/'PBE';base.mkdir(parents=True)
    for name in ['Cs.UPF','Pb.UPF','I.UPF']:(base/name).write_text('fixture')
    text="pseudo_dir = '"+str(base)+"'\nATOMIC_SPECIES\nCs 1 Cs.UPF\nPb 1 Pb.UPF\nI 1 I.UPF\n\n"
    paths=a.pseudopotentials(text,root)
    assert all(p.parent==base.resolve() for p in paths) and len(paths)==3
    with pytest.raises(ValueError):a.pseudopotentials(text,root/'different')
    with pytest.raises(FileNotFoundError):a.pseudopotentials(text.replace('Cs.UPF','absent.UPF'),root)
