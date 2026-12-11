"""Replay the six finished GPU cases, retaining fatal runs as unavailable data.

This is a completed-device analysis of the registered twelve-case panel. It
neither interrupts the CPU worker nor approves a production runtime.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import re
import zipfile
import numpy as np
import diagnose_qe_eigenfloor_panel_20261119 as panel

ROOT=panel.ROOT
BASE=panel.OUT
OUT=BASE/'GPU_analysis'


def raw_diagnostics(raw):
    iteration=None;warnings=[]
    for line in raw.splitlines():
        m=re.search(r'iteration #\s*(\d+)',line)
        if m:iteration=int(m.group(1))
        if 'eigenvalues not converged' in line:
            warnings.append(dict(SCF_iteration=iteration,message=line.strip()))
    errors=re.findall(r'Error in routine\s+([^\n]+)\n\s*([^\n]+)',raw)
    residuals=re.findall(r'estimated scf accuracy\s*<\s*([0-9.Ee+\-]+)\s+Ry',raw)
    floors=re.findall(r'ATOMLENS EXPERIMENTAL eigenvalue floor:\s*([0-9.Ee+\-]+)\s+Ry',raw)
    assert len(floors)==1
    return dict(printed_floor_Ry=float(floors[0]),last_started_SCF_iteration=iteration,
        last_printed_estimated_residual_Ry=float(residuals[-1]) if residuals else None,
        eigenvalue_warning_messages=len(warnings),warnings_by_iteration=warnings,
        fatal_errors=[dict(routine=r.strip(),message=m.strip()) for r,m in errors],
        JOB_DONE='JOB DONE.' in raw,
        residual_note='Last printed estimate is diagnostic only; an aborted calculation has no accepted final energy, forces or stress.')


def main():
    assert not OUT.exists()
    p=panel.read(BASE/'protocol.json');panel.verify(p)
    assert len(p['cases'])==12 and len(p['comparison_pairs'])==24
    finish=panel.read(BASE/'GPU_completed.json')
    assert finish['protocol_sha256']==panel.sha(BASE/'protocol.json')
    handles=panel.read(BASE/'launch.json')['workers']
    assert not panel.actual(handles['GPU'])['live']
    specs=[c for c in p['cases'] if c['device']=='GPU'];assert len(specs)==6
    assert set(finish['cases'])=={c['name'] for c in specs}
    files=[BASE/n for n in ['protocol.json','GPU_completed.json','launch.json']]
    files += [Path(__file__),ROOT/'experimental/phonons/diag_qe_eigenfloor_panel.py',ROOT/'experimental/phonons/audit_qe_force_column_panel.py']
    rows=[];values={};inputs=[]
    for c in specs:
        f=ROOT/c['folder'];rp=f/'completed.json';e=panel.read(rp)
        assert panel.sha(rp)==finish['cases'][c['name']] and e['case']==c
        for n,h in e['artifacts_sha256'].items():assert panel.sha(f/n)==h;files.append(f/n)
        files.append(rp)
        diag=raw_diagnostics((f/'pw.out').read_text());assert diag['printed_floor_Ry']==c['floor_Ry']
        inputs.append(panel.normalized((f/'input.in').read_text()))
        row=dict(case=c['name'],floor_Ry=c['floor_Ry'],repeat=c['repeat'],exit_code=e['exit_code'],
            passed_decode=e['passed_decode'],elapsed_seconds=e['elapsed_seconds'],
            receipt_path=str(rp.relative_to(ROOT)),receipt_sha256=panel.sha(rp),diagnostics=diag,
            final_XML_present=(f/'scratch/reference.save/data-file-schema.xml').exists())
        if e['passed_decode']:
            assert e['exit_code']==0 and diag['JOB_DONE'] and not diag['fatal_errors']
            decoded=panel.independent.decode(f,'GPU');np.testing.assert_equal(decoded,e['decoded'])
            assert e['unconverged_band_warnings']==diag['eigenvalue_warning_messages']
            values[c['name']]=decoded['prediction'];row['independent_decode']=decoded
        else:
            row['stored_error']=e['error']
            row['prediction_available']=False
        rows.append(row)
    assert all(v==inputs[0] for v in inputs)
    ref=ROOT/p['references']['GPU'];ref_decode=panel.independent.decode(ref,'GPU')
    values['legacy_GPU']=ref_decode['prediction']
    files += [ref/n for n in ['input.in','pw.out','process.json','completed.json','scratch/reference.save/data-file-schema.xml']]
    comparisons=[v for v in panel.reductions(values) if v['left'].startswith(('GPU_','legacy_GPU')) and v['right'].startswith('GPU_')]
    assert len(comparisons)==9
    registered=[v for v in p['comparison_pairs'] if v['left'].startswith(('GPU_','legacy_GPU')) and v['right'].startswith('GPU_')]
    assert [(v['kind'],v['left'],v['right']) for v in comparisons]==[(v['kind'],v['left'],v['right']) for v in registered]
    panel.verify(p)
    result=dict(at_utc=panel.now(),device_analysis_complete=True,whole_panel_complete=False,
        expected_GPU_cases=6,validated_GPU_cases=len(values)-1,
        protocol_sha256=panel.sha(BASE/'protocol.json'),GPU_completion_sha256=panel.sha(BASE/'GPU_completed.json'),
        cases=rows,comparisons=comparisons,original_comparison_limit=1e-7,
        comparison_counts=dict(available=sum(v['available'] for v in comparisons),
            passed=sum(v['available'] and v['passed'] for v in comparisons),
            failed=sum(v['available'] and not v['passed'] for v in comparisons),
            unavailable=sum(not v['available'] for v in comparisons)),
        CPU_worker_at_analysis=panel.actual(handles['CPU']),
        interpretation='All six pre-registered GPU runs are represented, including failed ones. Unavailable comparisons cannot pass. A repeatability pass is not accuracy against exact DFT. The GPU subset cannot establish cross-device parity or qualify a production runtime. CPU cases and other physical validation remain independent ongoing work.')
    OUT.mkdir();panel.dump(OUT/'summary.json',result);files.append(OUT/'summary.json')
    archive=OUT/'evidence.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):
            n=str(f.relative_to(ROOT));manifest[n]=panel.sha(f);z.write(f,n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(sha256=panel.sha(archive),files=len(manifest)+1,bytes=archive.stat().st_size,
        summary_sha256=panel.sha(OUT/'summary.json'))
    panel.dump(OUT/'archive_receipt.json',receipt)
    print(json.dumps(dict(at_utc=result['at_utc'],validated_GPU_cases=result['validated_GPU_cases'],
        comparison_counts=result['comparison_counts'],archive=receipt),indent=2))


if __name__=='__main__':main()
