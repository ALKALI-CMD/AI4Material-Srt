"""Audit and archive all 32 completed CHGNet precision cases without rerunning."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from chgnet_large_cell_float64 import verify_native_controls

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/chgnet_phonon_precision_diagnostic_20261117'
OUT=ROOT/'results/chgnet_precision_full_snapshot_20261117'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def main():
    if OUT.exists():raise FileExistsError('Full precision snapshot already exists')
    launch=read(SOURCE/'launch.json');proc=Path('/proc')/str(launch['pid'])
    if (proc/'cmdline').exists():
        command=(proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        state=(proc/'stat').read_text().split(') ',1)[1].split()[0]
        if command==launch['command'] and state!='Z':raise RuntimeError('Precision worker is still live')
    protocol=read(SOURCE/'protocol.json');end=read(SOURCE/'completed.json');summary=read(SOURCE/'summary.json')
    if end['cases']!=32 or end['protocol_sha256']!=sha(SOURCE/'protocol.json') or end['summary_sha256']!=sha(SOURCE/'summary.json'):
        raise ValueError('Incomplete or changed precision panel')
    for name,digest in protocol['scripts_sha256'].items():
        if sha(ROOT/'experimental/.original'/name)!=digest:raise ValueError('Registered precision source changed')
    hashes={row['path']:row['sha256'] for row in end['results']}
    if len(end['results'])!=32 or len(hashes)!=32:raise ValueError('Duplicate or missing completed case')
    files=[];receipts=[];spectra={}
    for job in protocol['jobs']:
        system=job['source']['system'];base=SOURCE/(system+'__'+job['mode'])
        files.append((base/'baseline_repeatability.json',Path('raw')/base.name/'baseline_repeatability.json'))
        for case in job['cases']:
            folder=base/case['name'];completion=folder/'completed.json';row=read(completion)
            if sha(completion)!=hashes[str(completion.relative_to(ROOT))] or row['identity']['system']!=system or row['case']!=case:
                raise ValueError('Precision case identity or receipt differs')
            if sha(folder/'phonons.npz')!=row['arrays_sha256'] or sha(folder/'progress.json')!=row['progress_sha256']:
                raise ValueError('Spectral or force manifest changed')
            progress=read(folder/'progress.json')
            if len(progress['force_files'])!=241 or 'baseline' not in progress['force_files']:
                raise ValueError('Incomplete 240-displacement plus baseline panel')
            for key,digest in progress['force_files'].items():
                force_file=folder/(key+'.npy')
                if sha(force_file)!=digest:raise ValueError('Raw force changed')
                force=np.load(force_file,allow_pickle=False)
                if force.shape!=(320,3) or not np.isfinite(force).all():raise ValueError('Invalid raw forces')
            with np.load(folder/'phonons.npz',allow_pickle=False) as arrays:
                spectra[(system,job['mode'],case['distance_A'])]={k:arrays[k].copy() for k in ['frequencies_THz','raw_compact_force_constants']}
            files += [(p,Path('raw')/base.name/case['name']/p.name) for p in sorted(folder.iterdir()) if p.is_file()]
            receipts.append(dict(system=system,mode=job['mode'],case=case['name'],completion_sha256=sha(completion),force_arrays=241))
    if len(receipts)!=32 or len(summary['displacement_comparisons'])!=24:raise ValueError('Expected both full material panels')
    for row in summary['displacement_comparisons']:
        a=spectra[(row['system'],row['mode'],row['left_A'])];b=spectra[(row['system'],row['mode'],row['right_A'])]
        diff=a['frequencies_THz']-b['frequencies_THz'];raw=a['raw_compact_force_constants']-b['raw_compact_force_constants']
        values=[float(abs(diff).max()),float(np.sqrt(np.mean(diff**2))),float(abs(raw).max())]
        np.testing.assert_allclose(values,[row['max_frequency_difference_THz'],row['RMS_frequency_difference_THz'],row['max_raw_FC_difference_eV_per_A2']],rtol=0,atol=1e-12)
    native=verify_native_controls(['SrMnO3','LaMnO3'])
    OUT.mkdir()
    result=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=receipts,
        checked_force_arrays=32*241,displacement_comparisons=summary['displacement_comparisons'],
        native_double_controls=summary['native_double_controls'],full_native_force_array_parity=native,
        parent_protocol_sha256=sha(SOURCE/'protocol.json'),parent_completion_sha256=sha(SOURCE/'completed.json'),
        scope='Complete two-material 32-case 320-atom numerical precision diagnostic. Sr passes only the final float64 displacement pair; La still fails. Larger-supercell and independent matched-DFT convergence remain separate requirements.')
    write(OUT/'summary.json',result)
    for name in ['protocol.json','completed.json','summary.json']:
        shutil.copy2(SOURCE/name,OUT/('parent_'+name))
    fig,axes=plt.subplots(2,2,figsize=(11.7,8.0))
    styles=[('native32_default','Native float32','#406c91','o'),('native32_deterministic','Deterministic float32','#b66d34','s'),('first_derivative64_deterministic','Deterministic float64','#27836d','^')]
    for i,system in enumerate(['SrMnO3','LaMnO3']):
        for mode,label,color,marker in styles:
            rows=sorted([r for r in summary['displacement_comparisons'] if r['system']==system and r['mode']==mode],key=lambda r:-r['right_A'])
            for ax,field in zip(axes[i],['max_frequency_difference_THz','RMS_frequency_difference_THz']):
                ax.plot([r['right_A'] for r in rows],[r[field] for r in rows],color=color,marker=marker,label=label,lw=1.6,ms=4.5)
        for ax,limit,metric in zip(axes[i],[.02,.005],['Maximum','RMS']):
            ax.axhline(limit,color='#555555',ls='--',lw=1,label=f'Threshold {limit:g} THz')
            ax.set_xscale('log',base=2);ax.set_yscale('log');ax.invert_xaxis()
            ax.set_xticks([.0025,.00125,.000625,.0003125],['0.0025','0.00125','0.000625','0.0003125'])
            ax.set_title(system+' | '+metric+' frequency difference');ax.set_xlabel('Smaller displacement of each halving pair (angstrom)')
            ax.set_ylabel('Frequency difference (THz)');ax.grid(alpha=.18,which='both');ax.spines[['top','right']].set_visible(False)
            ax.legend(fontsize=8)
    fig.suptitle('CHGNet precision diagnosis | Same weights and fixed geometry | 320 atoms',fontsize=13)
    fig.text(.5,.012,'Float64 reduces the finest-step differences; LaMnO3 still fails both registered thresholds. No material-stability claim.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96));fig.savefig(OUT/'precision_convergence.png',dpi=180);plt.close(fig)
    sources=set(protocol['scripts_sha256'])|{'chgnet_large_cell_float64.py',Path(__file__).name}
    (OUT/'experimental/.original').mkdir()
    for name in sorted(sources):shutil.copy2(ROOT/'experimental/.original'/name,OUT/'experimental/.original'/name)
    files += [(p,p.relative_to(OUT)) for p in sorted(OUT.rglob('*')) if p.is_file()]
    write(OUT/'manifest.json',dict(files=[dict(path=rel.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p,rel in files],
        note='All 32 cases, all 7712 raw force arrays, spectra, progress and completed receipts. Archive does not include model weights; original frozen model hash is in the registered protocol.'))
    archive=OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,rel in files:z.write(p,arcname=(Path(OUT.name)/rel).as_posix())
        z.write(OUT/'manifest.json',arcname=OUT.name+'/manifest.json')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),manifest_files=len(files),force_arrays=7712)))


if __name__=='__main__':main()
