"""Read-only replay of the four original Cs outputs and all six comparisons."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import io
import itertools
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from ase.io import read as ase_read
from ase.units import create_units

ROOT=Path(__file__).resolve().parents[2]
BASE='results/qe_cs_strict_pair_20261119_v2'
SHA='cd2d291dd9be5f28609afe0726272e2c68cf12c5f25c095746a74d9fb63a600c'


def main():
    archive=ROOT/'artifacts/physical-study-20261117/qe_cs_strict_pair_completed_20261119_v2.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(archive) as z:
        m=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist()))==30
        assert set(z.namelist())==set(m)|{'manifest.json'} and z.testzip() is None
        blobs={n:z.read(n) for n in m}
        for n,h in m.items():assert hashlib.sha256(blobs[n]).hexdigest()==h,n
    read=lambda n:json.loads(blobs[n])
    p=read(BASE+'/protocol.json');end=read(BASE+'/completed.json');u=create_units('2006')
    assert hashlib.sha256(blobs[BASE+'/protocol.json']).hexdigest()==end['protocol_sha256']
    assert p['absolute_limit']==1e-7 and end['validated_cases']==4 and not end['failures'] and end['panel_completed']
    assert [r['name'] for r in p['cases']]==['CPU_0','CPU_1','GPU_0','GPU_1']
    values={};details={};inputs=[]
    for c in p['cases']:
        folder=c['folder'];r=read(folder+'/completed.json')
        assert r['case']==c and r['passed_decode'] and r['exit_code']==0
        for n,h in r['artifacts_sha256'].items():assert hashlib.sha256(blobs[folder+'/'+n]).hexdigest()==h
        assert hashlib.sha256(blobs[folder+'/input.in']).hexdigest()==c['input_sha256']
        inp=blobs[folder+'/input.in'].decode();raw=blobs[folder+'/pw.out'].decode()
        inputs.append(re.sub(r"(?m)^(\s*outdir\s*=\s*)'[^']+'",r"\1'OUTDIR'",inp))
        assert 'JOB DONE.' in raw and 'Error in routine' not in raw
        assert ('GPU acceleration is ACTIVE.' in raw)==(c['device']=='GPU')
        assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw)==[('34','atomic wfcs')]
        tree=ET.fromstring(blobs[folder+'/scratch/reference.save/data-file-schema.xml'])
        assert tree.attrib['Units']=='Hartree atomic units'
        out=tree.find('output');conv=out.find('convergence_info/scf_conv')
        assert conv.findtext('convergence_achieved').strip()=='true'
        residual=2*float(conv.findtext('scf_error'));assert 0<=residual<=1e-18
        pred=dict(energy_total_eV=float(out.findtext('total_energy/etot'))*u.Hartree,
                  forces_eV_per_A=(np.fromstring(out.findtext('forces'),sep=' ').reshape(5,3)*u.Hartree/u.Bohr).tolist(),
                  stress_tension_positive_GPa=(-np.fromstring(out.findtext('stress'),sep=' ').reshape(3,3)*u.Hartree/u.Bohr**3/u.GPa).tolist())
        for k,v in pred.items():np.testing.assert_array_equal(v,r['decoded']['prediction'][k]);assert np.isfinite(v).all()
        a=ase_read(io.StringIO(inp),format='espresso-in');s=out.find('atomic_structure')
        atoms=list(s.find('atomic_positions'));bohr=0.529177210903
        assert [atom.attrib['name'] for atom in atoms]==a.get_chemical_symbols()
        positions=np.array([np.fromstring(atom.text,sep=' ') for atom in atoms])*bohr
        cell=np.array([np.fromstring(v.text,sep=' ') for v in s.find('cell')])*bohr
        np.testing.assert_allclose(positions,a.positions,rtol=0,atol=1e-8)
        np.testing.assert_allclose(cell,a.cell.array,rtol=0,atol=1e-8)
        values[c['name']]=pred
        details[c['name']]=dict(iterations=int(conv.findtext('n_scf_steps')),scf_error_Ry=residual,
                               max_input_geometry_error_A=float(max(abs(positions-a.positions).max(),abs(cell-a.cell.array).max())),
                               eigenvalue_warning_messages=raw.count('eigenvalues not converged'))
        if c['device']=='CPU':
            plans=[json.loads(line) for line in blobs[folder+'/plans.jsonl'].decode().splitlines()]
            assert plans and all(v['original_flags']==0 and v['used_flags']==64 for v in plans)
            details[c['name']]['fftw_outer_plans_checked']=len(plans)
    assert len(set(inputs))==1
    comparisons=[]
    for left,right in itertools.combinations(values,2):
        diff={k:float(np.max(abs(np.asarray(v)-values[right][k]))) for k,v in values[left].items()}
        failures=[k for k,v in diff.items() if v>1e-7]
        comparisons.append(dict(left=left,right=right,available=True,differences=diff,passed=not failures,failed_components=failures))
    assert comparisons==end['comparisons']
    assert [(r['left'],r['right']) for r in comparisons]==[(r['left'],r['right']) for r in p['comparisons']]
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=SHA,archive_members=30,
                protocol_sha256=end['protocol_sha256'],verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                all_four_XML_outputs_independently_replayed=True,normalized_inputs_identical=True,solver=details,comparisons=comparisons,
                scope='Four numerical repeats of one five-atom Cs fixture. All six original comparisons retained. No cutoff/kmesh/size convergence, independent physical validation or production approval.')
    dest=ROOT/'releases/numerical_runtime_20261118'
    (dest/'cs_strict_pair_completed_v2.json').write_bytes(blobs[BASE+'/completed.json'])
    (dest/'cs_strict_pair_completed_verified_v2.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(solver=details,passed=sum(r['passed'] for r in comparisons),failed=sum(not r['passed'] for r in comparisons))))


if __name__=='__main__':main()
