"""Audit the completed Cs I/O subset; the magnetic FFTW tests remain pending."""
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

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/qe_io_fftw_estimate_20261118'
OUT=ROOT/'results/qe_cs_fftw_io_audit_20261118'
NATIVE=ROOT/'results/qe_phonon_io_preflight_v3_20261117/CsPbI3_black'
U=units.create_units('2006')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())


def prediction(folder):
    t=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
    assert t.attrib['Units']=='Hartree atomic units'
    out=t.find('output');conv=out.find('convergence_info/scf_conv')
    assert conv.find('convergence_achieved').text.strip()=='true'
    assert int(out.find('atomic_structure').attrib['nat'])==5
    raw=(folder/'pw.out').read_text();assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
    e=float(out.find('total_energy/etot').text)*U.Hartree
    f=np.fromstring(out.find('forces').text,sep=' ').reshape(5,3)*U.Hartree/U.Bohr
    s=-np.fromstring(out.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa
    te=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
    assert abs(te-e)<=.5e-8*U.Ry+2e-10
    rows=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',raw[raw.rfind('Forces acting on atoms'):],re.M)[:5]
    assert [int(x[0]) for x in rows]==list(range(1,6))
    tf=np.array([[float(v) for v in row[1:]] for row in rows])*U.Ry/U.Bohr
    ts=-np.array([[float(v) for v in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]])*U.Ry/U.Bohr**3/U.GPa
    assert np.max(abs(tf-f))<=.5e-8*U.Ry/U.Bohr+1e-12
    assert np.max(abs(ts-s))<=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10
    return dict(energy_total_eV=e,forces_eV_per_A=f.tolist(),stress_tension_positive_GPa=s.tolist())


def difference(a,b):
    return {key:max(abs(float(x)-float(y)) for x,y in zip(np.asarray(value).ravel(),np.asarray(b[key]).ravel())) for key,value in a.items()}


def main():
    assert not OUT.exists()
    p=read(BASE/'protocol.json');done=read(BASE/'CsPbI3_black_completed.json')
    assert done['protocol_sha256']==sha(BASE/'protocol.json')
    for name,h in p['dependencies_sha256'].items():assert sha(ROOT/name)==h
    for name,h in p['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==h
    assert sha(Path(p['executable']))==p['executable_sha256']
    cases=[c for c in p['cases'] if c['system']=='CsPbI3_black'];assert len(cases)==3
    predictions={};native={};plans={};files=[Path(__file__),BASE/'protocol.json',BASE/'CsPbI3_black_completed.json']
    for case in cases:
        mode=case['mode'];folder=ROOT/case['folder'];receipt=BASE/f'CsPbI3_black__{mode}_decoded.json'
        assert sha(receipt)==done['case_receipts_sha256'][receipt.name]
        value=read(receipt);assert value['passed_decode'] and value['exit_code']==0
        for name,h in value['artifacts_sha256'].items():assert sha(folder/name)==h
        predictions[mode]=prediction(folder);native[mode]=prediction(NATIVE/mode)
        for key,v in predictions[mode].items():np.testing.assert_allclose(v,value['decoded']['prediction'][key],atol=1e-12,rtol=0)
        assert value['decoded']['magnetic_audit']['applicable'] is False
        assert sha(folder/'plans.jsonl')==value['decoded']['FFTW_audit']['trace_sha256']
        rows=[json.loads(line) for line in (folder/'plans.jsonl').read_text().splitlines()]
        assert rows and all(row['original_flags']==0 and row['used_flags']==64 for row in rows)
        plans[mode]=hashlib.sha256(json.dumps([{k:v for k,v in row.items() if k not in ['in_alignment_mod64','out_alignment_mod64']} for row in rows],sort_keys=True).encode()).hexdigest()
        if mode=='minimal':assert not list((folder/'scratch').rglob('wfc*'))
        normalize=lambda text:re.sub(r'(?im)^\s*outdir\s*=.*$', '',text)
        assert normalize((folder/'input.in').read_text())==normalize((NATIVE/mode/'input.in').read_text())
        files += [receipt,folder/'plans.jsonl']
        for source in [folder,NATIVE/mode]:files += [source/n for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml']]
    comparisons=[]
    for mode in ['low_repeat','minimal']:
        delta=difference(predictions['low'],predictions[mode])
        comparisons.append(dict(kind='within_ESTIMATE_IO',left='low',right=mode,differences=delta,passed=all(x<=p['absolute_IO_parity_limit'] for x in delta.values())))
    for mode in ['low','low_repeat','minimal']:
        delta=difference(native[mode],predictions[mode])
        comparisons.append(dict(kind='native_to_ESTIMATE',mode=mode,differences=delta,passed=all(x<=p['absolute_IO_parity_limit'] for x in delta.values())))
    OUT.mkdir();result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),new_SCFs=3,XML_outputs_decoded=6,
        original_absolute_EFS_limit=p['absolute_IO_parity_limit'],comparisons=comparisons,plan_sequence_sha256=plans,
        all_five_comparisons_passed=all(c['passed'] for c in comparisons),
        scope='Completed nonmagnetic five-atom Cs fixture only. Independent XML E/F/S decode, printed-output rounding checks, same-setting repeats and native-vs-ESTIMATE comparisons. Original native Cs controls already passed; this is not an improvement over a failed Cs baseline. Magnetic fixtures, larger-cell convergence and independent phonon accuracy are pending.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):name=str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest));(OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(comparisons=comparisons,receipt=receipt)))


if __name__=='__main__':main()
