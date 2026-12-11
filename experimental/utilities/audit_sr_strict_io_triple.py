"""Independent XML/text replay of the completed native Sr triple and first FFTW case."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from ase import units

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
OUT = ROOT/'results/qe_sr_strict_io_triple_audit_20261119'
BASES = {'native':ROOT/'results/qe_io_strict_atomic_20261118',
         'estimate':ROOT/'results/qe_io_fftw_estimate_20261118'}
U = units.create_units('2006')
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p:json.loads(p.read_text())


def independent_decode(folder):
    text = (folder/'input.in').read_text()
    nat = int(re.search(r'(?m)^\s*nat\s*=\s*(\d+)', text).group(1))
    assert nat == 10
    atomic = text.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:nat]
    labels = [line.split()[0] for line in atomic]
    positions = np.array([[float(v) for v in line.split()[1:4]] for line in atomic])
    cell = np.array([[float(v) for v in line.split()] for line in text.split('CELL_PARAMETERS angstrom\n')[1].splitlines()[:3]])
    root = ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
    assert root.attrib['Units'] == 'Hartree atomic units'
    output = root.find('output'); conv = output.find('convergence_info/scf_conv')
    assert conv.find('convergence_achieved').text.strip() == 'true'
    residual = 2*float(conv.find('scf_error').text)
    assert residual <= 1e-18
    a = output.find('atomic_structure');assert int(a.attrib['nat']) == nat
    nodes = a.findall('atomic_positions/atom')
    assert [n.attrib['name'] for n in nodes] == labels
    assert [int(n.attrib['index']) for n in nodes] == list(range(1,nat+1))
    actual_p = np.array([np.fromstring(n.text,sep=' ') for n in nodes])*.529177210903
    actual_h = np.array([np.fromstring(n.text,sep=' ') for n in a.findall('cell/*')])*.529177210903
    np.testing.assert_allclose(actual_p,positions,atol=1e-9,rtol=0)
    np.testing.assert_allclose(actual_h,cell,atol=1e-9,rtol=0)
    pred = dict(energy_total_eV=float(output.find('total_energy/etot').text)*U.Hartree,
        forces_eV_per_A=(np.fromstring(output.find('forces').text,sep=' ').reshape(nat,3)*U.Hartree/U.Bohr).tolist(),
        stress_tension_positive_GPa=(-np.fromstring(output.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
    assert all(np.isfinite(np.asarray(v)).all() for v in pred.values())
    raw = (folder/'pw.out').read_text()
    assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
    assert 'GPU acceleration is ACTIVE.' not in raw
    assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw) == [('76','atomic wfcs')]
    te = float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
    assert abs(te-pred['energy_total_eV']) <= .5e-8*U.Ry+2e-10
    rows = re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',raw[raw.rfind('Forces acting on atoms'):],re.M)[:nat]
    assert [int(r[0]) for r in rows] == list(range(1,nat+1))
    tf = np.array([[float(v) for v in row[1:]] for row in rows])*U.Ry/U.Bohr
    ts = -np.array([[float(v) for v in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]])*U.Ry/U.Bohr**3/U.GPa
    assert np.max(abs(tf-pred['forces_eV_per_A'])) <= .5e-8*U.Ry/U.Bohr+1e-12
    assert np.max(abs(ts-pred['stress_tension_positive_GPa'])) <= .5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10
    moments = {}
    for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
        if 'Tr[ns(' in line:
            atom = int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
            up,down,total = map(float,line.split('=')[1].split())
            assert abs(up+down-total)<=3e-5
            moments[atom] = up-down
    assert set(moments)=={1,6} and moments[1]*moments[6]<0 and min(abs(x) for x in moments.values())>.1
    pred['hubbard_3d_moment_muB'] = [moments[i] for i in [1,6]]
    pred['total_magnetization_muB'] = float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)',raw,re.M)[-1])
    return dict(prediction=pred,scf_error_Ry=residual,iterations=int(conv.find('n_scf_steps').text),
                signed_moment_atom_indices=[1,6],geometry_NIST2018_EFS_ASE2006=True)


def main():
    assert not OUT.exists()
    predictions = {};files=[Path(__file__)];source_receipts={};plans={}
    for panel, modes in [('native',['low','low_repeat','minimal']),('estimate',['low'])]:
        base=BASES[panel];p=read(base/'protocol.json')
        assert p['absolute_IO_parity_limit']==1e-7
        assert sha(Path(p['executable']))==p['executable_sha256']
        for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
        for n,h in p['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h,n
        files.append(base/'protocol.json')
        for mode in modes:
            c=next(c for c in p['cases'] if c['system']=='SrMnO3' and c['mode']==mode)
            f=ROOT/c['folder'];rpath=base/f'SrMnO3__{mode}_decoded.json';r=read(rpath)
            assert r['passed_decode'] and r['exit_code']==0 and r['case']==c
            assert sha(f/'input.in')==c['input_sha256']
            for n,h in r['artifacts_sha256'].items():assert sha(f/n)==h;files.append(f/n)
            decoded=independent_decode(f);key=panel+'__'+mode;predictions[key]=decoded
            for k,v in decoded['prediction'].items():
                old=r['decoded']['prediction'].get(k,r['decoded']['magnetic_audit'].get(k))
                np.testing.assert_allclose(v,old,atol=1e-12,rtol=0)
            if mode=='minimal':assert not list((f/'scratch').rglob('wfc*'))
            if panel=='estimate':
                pr=[json.loads(line) for line in (f/'plans.jsonl').read_text().splitlines()]
                assert len(pr)==10 and all(x['original_flags']==0 and x['used_flags']==64 for x in pr)
                assert sha(f/'plans.jsonl')==r['decoded']['FFTW_audit']['trace_sha256']
                plans[key]=dict(outer_plans=len(pr),sha256=sha(f/'plans.jsonl'));files.append(f/'plans.jsonl')
            normalized=re.sub(r'(?m)^\s*(?:outdir|disk_io)\s*=.*$', '',(f/'input.in').read_text())
            if 'physical_input' not in locals():physical_input=normalized
            assert normalized==physical_input
            source_receipts[key]=dict(path=str(rpath.relative_to(ROOT)),sha256=sha(rpath));files.append(rpath)
    comparisons=[]
    pairs=[('native__low','native__low_repeat','registered_native_IO'),
           ('native__low','native__minimal','registered_native_IO'),
           ('native__low_repeat','native__minimal','posthoc_native_pair')]
    pairs += [(n,'estimate__low','posthoc_native_to_first_ESTIMATE') for n in ['native__low','native__low_repeat','native__minimal']]
    for left,right,kind in pairs:
        a,b=predictions[left]['prediction'],predictions[right]['prediction']
        delta={k:float(np.max(abs(np.asarray(v)-np.asarray(b[k])))) for k,v in a.items()}
        comparisons.append(dict(left=left,right=right,kind=kind,differences=delta,passed=all(v<=1e-7 for v in delta.values()),failed_components=[k for k,v in delta.items() if v>1e-7]))
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),XML_outputs_decoded=4,
        original_absolute_EFS_and_moment_limit=1e-7,predictions=predictions,comparisons=comparisons,
        source_receipts=source_receipts,FFTW_plans=plans,
        scope='Native Sr ten-atom low/repeat/minimal triple plus the first ESTIMATE low case. E/F/S independently decoded from raw XML with printed-rounding checks, magnetic identities and geometry checked. Only two native comparisons are registered IO decisions; the other four are descriptive. ESTIMATE repeat/minimal/random controls and La results are incomplete, so no repeatability or production-approval claim for the new FFTW setting. Printed moment precision is retained. This is not physical cutoff/k-point or phonon validation.')
    OUT.mkdir();(OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest))
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(receipt=receipt,comparisons=comparisons)))


if __name__=='__main__':main()
