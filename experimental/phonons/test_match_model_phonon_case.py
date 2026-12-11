import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.lj import LennardJones
import matched_model_phonon_case as worker


class InterruptedLJ(LennardJones):
    def __init__(self,fail_after=None):
        super().__init__(epsilon=.01,sigma=3.4,rc=4.5);self.calls=0;self.fail_after=fail_after

    def calculate(self,*args,**kwargs):
        if self.calls==self.fail_after:raise RuntimeError('fixture interruption')
        self.calls+=1;super().calculate(*args,**kwargs)


def inputs():
    a=bulk('Ar','fcc',a=2**(1/6)*3.4*2**.5);a.set_initial_magnetic_moments([0.])
    return a,dict(name='fixture',repeats=[3]*3,distance_A=.001,kmesh=[2]*3)


def run(calc,tmp_path,atoms=None,checkpoint='fixed'):
    a,case=inputs()
    return worker.calculate_case(calc,a if atoms is None else atoms,case,tmp_path,
        dict(sha256=checkpoint),dict(selected_reference_sha256='reference'))


def test_interrupted_panel_resumes_remaining_samples_and_matches_clean_physics(tmp_path):
    pytest.importorskip('phonopy')
    with pytest.raises(RuntimeError):run(InterruptedLJ(fail_after=3),tmp_path/'resume')
    assert len(worker.read(tmp_path/'resume/progress.json')['force_sha256'])==3
    calc=InterruptedLJ();resumed,_=run(calc,tmp_path/'resume');assert calc.calls==4
    clean,_=run(InterruptedLJ(),tmp_path/'clean')
    for key in ['qpoints','displacements_atom_index','displacements_A']:
        np.testing.assert_array_equal(resumed[key],clean[key])
    for key in ['undisplaced_forces','displaced_forces','raw_compact_force_constants','asr_compact_force_constants']:
        np.testing.assert_allclose(resumed[key],clean[key],rtol=0,atol=1e-14)
    np.testing.assert_allclose(resumed['frequencies_THz'],clean['frequencies_THz'],rtol=0,atol=1e-8)
    modes=worker.harmonic.mode_comparison(resumed['frequencies_THz'],resumed['eigenvectors'],clean['frequencies_THz'],clean['eigenvectors'])
    # Degenerate eigenvectors can rotate; compare their subspaces, not entries.
    for q in modes['per_q']:
        for group in q['subspaces']:
            np.testing.assert_allclose(group['principal_squared_overlaps'],1.,rtol=0,atol=1e-10)
    never=InterruptedLJ(fail_after=0);run(never,tmp_path/'resume');assert never.calls==0


def test_checkpoint_geometry_and_force_tampering_are_rejected(tmp_path):
    pytest.importorskip('phonopy');run(InterruptedLJ(),tmp_path)
    with pytest.raises(ValueError):run(InterruptedLJ(),tmp_path,checkpoint='different')
    a,_=inputs();a.set_masses([a.get_masses()[0]*1.01])
    with pytest.raises(ValueError):run(InterruptedLJ(),tmp_path,atoms=a)
    (tmp_path/'displaced_0000.npy').write_bytes(b'altered')
    with pytest.raises(ValueError):run(InterruptedLJ(),tmp_path)


def test_comparison_accepts_identical_modes_but_rejects_mass_or_reference_change(tmp_path):
    pytest.importorskip('phonopy');run(InterruptedLJ(),tmp_path/'model')
    import shutil
    dft=tmp_path/'dft';shutil.copytree(tmp_path/'model',dft)
    geometry=worker.read(dft/'progress.json')['identity']['geometry'];worker.dump(dft/'geometry.json',geometry)
    receipt=worker.read(dft/'completed.json');receipt['geometry_sha256']=worker.sha(dft/'geometry.json');worker.dump(dft/'completed.json',receipt)
    result=worker.compare_matched(tmp_path/'model',dft,'reference')['comparison']
    assert result['sorted_frequency_max_error_THz']==0
    assert abs(result['mean_degenerate_subspace_squared_overlap']-1)<1e-12
    with pytest.raises(ValueError):worker.compare_matched(tmp_path/'model',dft,'changed-reference')
    geometry['mapping']['unit_masses_amu'][0]*=1.01;worker.dump(dft/'geometry.json',geometry)
    receipt['geometry_sha256']=worker.sha(dft/'geometry.json');worker.dump(dft/'completed.json',receipt)
    with pytest.raises(ValueError):worker.compare_matched(tmp_path/'model',dft,'reference')
