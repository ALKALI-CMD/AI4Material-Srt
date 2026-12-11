"""Recompute all capacity rows locally and plot the partial WFC estimates."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'releases/qe_capacity_20261119'
DEST=ROOT/'report/output/figures/qe_capacity_20261119'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
GIB=1024**3


def main():
    assert sha(DATA/'manifest.json')=='dcb8c7c6d8e76f7062ad67f27d0cb2f8cbf782dd7deb5ef57e065e331d0df733'
    manifest=read(DATA/'manifest.json');assert len(manifest)==12
    for name,digest in manifest.items():assert sha(DATA/name)==digest
    result=read(DATA/'completed.json');fixtures=read(DATA/'fixtures.json');parent=read(DATA/'reference_protocol.json');pre=read(DATA/'input_preflight_completed.json')
    assert sha(DATA/'completed.json')=='7a71e085700c21772ab99f65b49c37a5b160d6c65bec1996cdebaed0e95fa151'
    assert sha(ROOT/'experimental/phonons/audit_qe_phonon_capacity.py')==result['script_sha256']
    assert sha(DATA/'fixtures.json')==result['fixture_sha256']==pre['fixtures_sha256']
    assert result['SCFs_launched']==0 and not result['physical_matrix_changed']
    for name,digest in result['sources_sha256'].items():assert sha(DATA/'sources'/Path(name).name)==digest
    nint=lambda x:int(math.floor(x+.5))
    def memory(volume,cut,bands,nk):
        waves=nint(volume*cut**1.5/(6*math.pi**2));one=16*bands*waves
        return waves,one,one*(1 if nk==1 else nk+1)
    for system,c in result['calibration'].items():
        path=DATA/'calibration'/(system+'_header.txt');assert sha(path)==c['header_sha256']
        raw=path.read_text();get=lambda p:float(re.search(p,raw).group(1))
        volume=get(r'unit-cell volume\s*=\s*([\d.]+)');cut=get(r'kinetic-energy cutoff\s*=\s*([\d.]+)')
        bands=int(get(r'number of Kohn-Sham states\s*=\s*(\d+)'));nk=int(get(r'number of k points\s*=\s*(\d+)'))*(1 if system=='CsPbI3_black' else 2)
        waves,one,buf=memory(volume,cut,bands,nk)
        for key,value in [('estimated_plane_waves',waves),('single_wfc_bytes',one),('buffered_wfc_bytes',buf)]:assert value==c['recomputed_estimates'][key]
        assert abs(one/1024**2-get(r'Dynamical RAM for\s+wfc:\s*([\d.]+) MB'))<=.005001
        assert abs(buf/1024**2-get(r'Dynamical RAM for\s+wfc \(w\. buffer\):\s*([\d.]+) MB'))<=.005001
    rows=result['rows'];assert len(rows)==18
    expected={(x['system'],x['case']):x for x in pre['panels']}
    assert {(x['system'],x['case']) for x in rows}==set(expected)
    total=result['machine']['visible_host_memory_bytes']
    table={}
    for row in rows:
        s=row['system'];assert row['atoms']==expected[(s,row['case'])]['atoms']
        size=row['atoms']//40;n=round(size**(1/3));assert n**3==size
        assert row['kmesh']==[6//n]*3
        volume=abs(float(np.linalg.det(fixtures[s]['record']['cell_A'])))*size/(.529177210903**3)
        assert abs(volume-row['volume_bohr3'])<=1e-7
        electrons=result['calibration'][s]['electrons']*size;bands=nint(electrons/2)
        if s!='CsPbI3_black':bands=max(bands+4,nint(1.2*electrons/2))
        nk=(6//n)**3*(1 if s=='CsPbI3_black' else 2)
        cut=parent['levels'][s]['base']['ecutwfc_Ry'];assert row['bands']==bands and row['kspin_points']==nk and row['cutoff_Ry']==cut
        waves,one,buf=memory(volume,cut,bands,nk)
        assert (waves,one,buf)==(row['estimated_plane_waves'],row['single_wfc_bytes'],row['buffered_wfc_bytes'])
        assert row['component_estimate_exceeds_visible_host_memory']==(buf>total)
        key=(s,row['atoms']);value=dict(system=s,atoms=row['atoms'],single_wfc_GiB=one/GIB,buffered_wfc_GiB=buf/GIB)
        if key in table:assert table[key]==value
        table[key]=value
    assert len(table)==9 and sum(x['component_estimate_exceeds_visible_host_memory'] for x in rows)==12
    DEST.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(10.6,5.8));colors=['#2b718a','#bd7149','#6a5e9e']
    labels=[r'SrMnO$_3$',r'LaMnO$_3$',r'CsPbI$_3$'];systems=['SrMnO3','LaMnO3','CsPbI3_black']
    for system,label,color in zip(systems,labels,colors):
        y=[table[(system,n)]['buffered_wfc_GiB'] for n in [40,320,1080]]
        ax.plot([0,1,2],y,'o-',color=color,linewidth=2,label=label,markersize=6)
        ax.text(2.04,y[-1],f'{y[-1]:,.0f} GiB',color=color,va='center',fontsize=10)
    ax.axhline(total/GIB,color='#555',linestyle='--',linewidth=1.2)
    ax.text(1.15,total/GIB*1.08,f'Visible host RAM: {total/GIB:.1f} GiB',fontsize=10,color='#444')
    ax.set_xticks([0,1,2],['40 atoms\n1 × 1 × 1','320 atoms\n2 × 2 × 2','1080 atoms\n3 × 3 × 3'])
    ax.set_yscale('log');ax.set_ylim(40,4500);ax.set_xlim(-.08,2.4)
    ax.set_yticks([50,100,200,500,1000,2000,4000],[str(v) for v in [50,100,200,500,1000,2000,4000]])
    ax.set_ylabel('Buffered wavefunction component estimate (GiB)')
    ax.grid(axis='y',alpha=.15);ax.legend(loc='upper left',frameon=False)
    fig.suptitle('The full DFT supercell plan needs a different resource configuration',x=.04,ha='left',fontsize=14,fontweight='bold')
    fig.text(.04,.885,'QE 7.5 source estimator; one MPI rank; minimal I/O; original cubic input fixtures.',fontsize=11)
    fig.text(.04,.08,'Partial arrays only: projector, diagonalization, density and force/stress workspaces are excluded.',fontsize=10)
    fig.text(.04,.04,'All 18 panels were checked. Final relaxed cells and container limits remain unverified; no SCF was launched.',fontsize=10)
    fig.subplots_adjust(left=.11,right=.97,top=.83,bottom=.24)
    for ext in ['png','pdf']:fig.savefig(DEST/('wavefunction_capacity.'+ext),dpi=180)
    plt.close(fig)
    report=dict(source_completed_sha256=sha(DATA/'completed.json'),all_12_manifest_members_verified=True,
        all_18_capacity_rows_recomputed=True,all_3_header_estimates_reproduced=True,unique_sizes=9,
        component_exceeds_visible_memory_panels=12,visible_memory_GiB=total/GIB,table=list(table.values()),
        interpretation='Partial-array estimates on cubic fixtures; larger resources or a revalidated distributed runtime are required. No physical scope reduction or full peak-RAM guarantee.')
    (DATA/'local_verified.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
