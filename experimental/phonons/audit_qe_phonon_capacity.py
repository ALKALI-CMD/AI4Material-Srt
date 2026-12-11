"""Estimate one-rank WFC allocations for the full matrix, without running QE.

These are partial-array estimates on the registered cubic input fixtures.
They are not peak-RAM measurements or final relaxed-geometry estimates.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import math
import os
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_phonon_capacity_20261119'
SOURCE=ROOT/'.physics-packages/qe_gpu_build_20261118_v2/source/q-e-qe-7.5'
PREFLIGHT=ROOT/'results/qe_phonon_fftw_input_preflight_20261119'
BOHR=.529177210903
MIB=1024**2
GIB=1024**3
NINT=lambda x:math.floor(x+.5)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())


def wfc_estimate(volume_bohr3,cutoff_Ry,bands,kspin_points):
    npw=NINT((4*math.pi/3)*cutoff_Ry**1.5/((2*math.pi)**3/volume_bohr3))
    one=16*bands*npw
    return dict(estimated_plane_waves=npw,single_wfc_bytes=one,
                buffered_wfc_bytes=one*(1 if kspin_points==1 else kspin_points+1))


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    import numpy as np
    import qe_matched_phonons as old
    import matched_phonon_core as harmonic
    import qe_identity_reference as identity
    import qe_phonon_fftw_runtime_20261119 as runtime
    from run_qe_matched_phonons_fftw_20261119 import dump,now
    proof=read(PREFLIGHT/'completed.json')
    if not proof['passed'] or proof['inputs_checked']!=4329:raise ValueError('Full original input preflight is required')
    for name,digest in proof['source_sha256'].items():
        if sha(ROOT/'experimental/.original'/name)!=digest:raise ValueError('Original source changed')
    if sha(PREFLIGHT/'fixtures.json')!=proof['fixtures_sha256']:raise ValueError('Input fixtures changed')
    fixtures=read(PREFLIGHT/'fixtures.json');parent=read(ROOT/'results/qe_relaxed_references_20261117/protocol.json')
    OUT.mkdir(exist_ok=False);(OUT/'sources').mkdir();(OUT/'calibration').mkdir()
    source_hashes={}
    for rel in ['PW/src/memory_report.f90','PW/src/input.f90','PW/src/setup.f90','PW/src/set_kup_and_kdw.f90','License']:
        source=SOURCE/rel;target=OUT/'sources'/source.name;target.write_bytes(source.read_bytes());source_hashes[rel]=sha(source)
    if source_hashes['PW/src/memory_report.f90']!='4ae04cebad5c4eb285a068dc6abf8f032ce75c4d483ad420d32051f264dd0051':
        raise ValueError('Different QE memory estimator source')
    mem={line.split(':')[0]:int(line.split(':')[1].split()[0])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
    machine=dict(at_utc=now(),visible_host_memory_bytes=mem['MemTotal'],visible_available_memory_bytes=mem['MemAvailable'],
        visible_CPU_affinity_count=len(os.sched_getaffinity(0)),cgroup_controllers_mounted=any(' - cgroup' in x for x in Path('/proc/self/mountinfo').read_text().splitlines()),
        container_CPU_quota_verified=False,container_memory_limit_verified=False,
        scope='Visible host capacity; no claim that the container has this full allocation.')
    calibration={}
    locations={
        'CsPbI3_black':('qe_Cs_convergence_restart_20261119','cut2_k4__coupled6'),
        'SrMnO3':('qe_distortion_convergence_continuation_20261117','cut2_k4__coupled6'),
        'LaMnO3':('qe_distortion_convergence_continuation_20261117','cut2_k2__cubic'),
    }
    for system,(folder,key) in locations.items():
        source=ROOT/'results'/folder/system/key/'pw.out';text=source.read_text()
        # Freeze only the completed header of a still-running SCF, not its live tail.
        header=text.split('Self-consistent Calculation',1)[0]
        dest=OUT/'calibration'/(system+'_header.txt');dest.write_text(header)
        get=lambda pattern:float(re.search(pattern,header).group(1))
        volume=get(r'unit-cell volume\s*=\s*([\d.]+)');cutoff=get(r'kinetic-energy cutoff\s*=\s*([\d.]+)')
        bands=int(get(r'number of Kohn-Sham states\s*=\s*(\d+)'));electrons=get(r'number of electrons\s*=\s*([\d.]+)')
        kpoints=int(get(r'number of k points\s*=\s*(\d+)'))*(2 if system!='CsPbI3_black' else 1)
        measured=dict(single_wfc_bytes=get(r'Dynamical RAM for\s+wfc:\s*([\d.]+) MB')*MIB,
                      buffered_wfc_bytes=get(r'Dynamical RAM for\s+wfc \(w\. buffer\):\s*([\d.]+) MB')*MIB)
        estimate=wfc_estimate(volume,cutoff,bands,kpoints)
        errors={k:abs(estimate[k]-v)/MIB for k,v in measured.items()}
        if not all(v<=.005001 for v in errors.values()):raise ValueError('Formula does not reproduce printed QE header')
        calibration[system]=dict(source_live_output=str(source.relative_to(ROOT)),header_sha256=sha(dest),atoms=40,
            volume_bohr3=volume,cutoff_Ry=cutoff,electrons=electrons,bands=bands,kspin_points=kpoints,
            reported_QE_estimates_bytes=measured,recomputed_estimates=estimate,rounding_error_MiB=errors,
            scope='Reproduces the program-reported estimate; not a measured allocation or completed SCF claim.')
    rows=[]
    for system in runtime.SYSTEMS:
        atoms=identity.from_record(fixtures[system]['record']);profile=parent['profiles'][system]
        magnetic=profile['order']!='nonspin';meta=ROOT/'data/external/sssp_1_3_0'/('SSSP_1.3.0_'+profile['functional']+'_efficiency.json')
        for case in old.CASES:
            ph,mapping=harmonic.build(atoms,case['repeats'],case['distance_A'])
            supercell=harmonic.ase_supercell(ph.supercell);level=old.settings_for(parent['levels'][system]['base'],case)
            text,ident,data=old.make_force_input(supercell,profile,level,OUT/'virtual_inputs'/system/case['name'],read(meta),meta.parent)
            _,data=runtime.adapt_input(text,data,magnetic)
            ss=data['system']
            if not ss['nosym'] or not ss['noinv'] or ss.get('noncolin',False) or ss.get('lspinorb',False) or 'nbnd' in ss:
                raise ValueError('Unexpected basis, symmetry, or band-count configuration')
            if data['control']['disk_io']!='minimal' or ss['nspin']!=(2 if magnetic else 1):raise ValueError('Different I/O/spin runtime')
            if magnetic and abs(sum(supercell.get_initial_magnetic_moments()))>1e-8:raise ValueError('Expected compensated AFM fixture')
            if (ss['occupations']=='smearing')!=magnetic:raise ValueError('Unexpected band occupation setting')
            volume=abs(float(np.linalg.det(supercell.cell.array)))/BOHR**3
            electrons=calibration[system]['electrons']*len(supercell)/40
            bands=NINT(electrons/2)
            if magnetic:bands=max(bands+4,NINT(1.2*electrons/2))
            nk=int(np.prod(case['kmesh']))*(2 if magnetic else 1)
            estimate=wfc_estimate(volume,level['ecutwfc_Ry'],bands,nk)
            rows.append(dict(system=system,case=case['name'],atoms=len(supercell),kmesh=case['kmesh'],
                kspin_points=nk,volume_bohr3=volume,cutoff_Ry=level['ecutwfc_Ry'],bands=bands,
                mapping_sha256=mapping['sha256'],**estimate,
                component_estimate_exceeds_visible_host_memory=estimate['buffered_wfc_bytes']>mem['MemTotal']))
    if len(rows)!=18:raise ValueError('Missing full matrix case')
    result=dict(at_utc=now(),scope='Capacity planning from the unchanged cubic input fixtures and QE 7.5 source formula; all eighteen panels retained. These are partial WFC-array estimates, not peak RAM measurements, a rigorous plane-wave-count bound, or final relaxed-reference estimates.',
        sources_sha256=source_hashes,script_sha256=sha(__file__),fixture_sha256=sha(PREFLIGHT/'fixtures.json'),
        machine=machine,calibration=calibration,rows=rows,SCFs_launched=0,physical_matrix_changed=False,
        excluded_arrays=['Hubbard projectors','nonlocal projectors','Davidson work arrays','augmentation charge/force/stress work arrays','density and mixing arrays','runtime overhead'],
        conclusion='All 320- and 1080-atom buffered-WFC component estimates exceed the visible host RAM. A validated resource/parallelization plan is needed before formal registration. All required materials and supercell comparisons remain pending, not waived.')
    dump(OUT/'completed.json',result)
    print(json.dumps(dict(completed_sha256=sha(OUT/'completed.json'),panels=18,calibrated_headers=3,
        visible_memory_GiB=mem['MemTotal']/GIB,largest_buffered_wfc_GiB=max(x['buffered_wfc_bytes']/GIB for x in rows),SCFs_launched=0)),flush=True)


if __name__=='__main__':main()
