"""Compare completed native/fixed FFTW panels without changing any decision."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import re
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'report/output/figures/fftw_full_comparison_20261119'
RESULTS=ROOT/'releases/numerical_runtime_20261118'


def main():
    native=json.loads((RESULTS/'native_strict_full_verified.json').read_text())
    fixed=json.loads((RESULTS/'FFTW_full_verified.json').read_text())
    a=ROOT/'artifacts/physical-study-20261117/qe_io_strict_atomic_completed_20261119.zip'
    b=ROOT/'artifacts/physical-study-20261117/qe_io_fftw_estimate_completed_20261119.zip'
    assert hashlib.sha256(a.read_bytes()).hexdigest()==native['archive_sha256']
    assert hashlib.sha256(b.read_bytes()).hexdigest()==fixed['archives'][0]['sha256']
    with zipfile.ZipFile(a) as za,zipfile.ZipFile(b) as zb:
        pa=json.loads(za.read('results/qe_io_strict_atomic_20261118/protocol.json'))
        pb=json.loads(zb.read('results/qe_io_fftw_estimate_20261118/protocol.json'))
        da={(c['system'],c['mode']):c for c in pa['cases']}
        db={(c['system'],c['mode']):c for c in pb['cases']}
        assert da.keys()==db.keys() and len(da)==11
        for k in da:
            x=za.read(da[k]['folder']+'/input.in').decode();y=zb.read(db[k]['folder']+'/input.in').decode()
            norm=lambda text:re.sub(r'(?m)^\s*outdir\s*=.*$','',text)
            assert norm(x)==norm(y)
    rows=[]
    for a,b in zip(native['comparisons'],fixed['comparisons']):
        assert [a[k] for k in ['system','left','right']]==[b[k] for k in ['system','left','right']]
        rows.append(dict(system=a['system'],pair=a['left']+' / '+a['right'],
            native_stress_difference_Pa=a['differences']['stress_tension_positive_GPa']*1e9,
            fixed_stress_difference_Pa=b['differences']['stress_tension_positive_GPa']*1e9,
            native_passed=a['passed'],fixed_passed=b['passed']))
    assert all(r['fixed_stress_difference_Pa']==0 for r in rows)
    DEST.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'figure.dpi':180})
    fig,ax=plt.subplots(figsize=(10.8,5.8));y=np.arange(6)
    bars=ax.barh(y,[r['native_stress_difference_Pa'] for r in rows],height=.55,color='#b96747',label='Native FFTW planning')
    ax.scatter([0]*6,y,s=55,color='#22788a',zorder=5,clip_on=False,label='Fixed ESTIMATE: all six = 0')
    for bar,row in zip(bars,rows):
        value=row['native_stress_difference_Pa'];ax.text(value+6,bar.get_y()+bar.get_height()/2,
            f'{value:.3g} Pa',va='center',fontsize=10,color='#693c2b')
    ax.axvline(100,color='#505760',linestyle='--',linewidth=1.2,label='Original I/O limit: 100 Pa')
    labels=[]
    for r in rows:
        name={'CsPbI3_black':r'CsPbI$_3$','SrMnO3':r'SrMnO$_3$','LaMnO3':r'LaMnO$_3$'}[r['system']]
        mode='low vs repeat' if r['pair'].endswith('low_repeat') else 'low vs minimal'
        labels.append(name+'   '+mode)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(-8,330)
    ax.set_xlabel('Maximum absolute stress-component difference (Pa)')
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.legend(loc='lower right',frameon=False,fontsize=9)
    fig.suptitle('I/O repeatability across all three completed material fixtures',x=.04,ha='left',fontsize=15,fontweight='bold')
    fig.text(.04,.885,'11 SCFs per panel; six I/O pairs. Native: 2/6 pass. Fixed FFTW: 6/6 pass.',fontsize=11)
    fig.text(.04,.08,'Same physical input text after removing outdir. One CPU thread; Cs: 5 atoms, Sr/La: 10 atoms.',fontsize=10)
    fig.text(.04,.04,'Zero means exact equality of stored output arrays. It is not a bound on physical error or phonon accuracy.',fontsize=10)
    fig.subplots_adjust(left=.26,right=.97,top=.83,bottom=.20)
    for ext in ['png','pdf']:fig.savefig(DEST/('stress_repeatability.'+ext))
    plt.close(fig)
    record=dict(rows=rows,all_11_pairwise_physical_inputs_match=True,native_IO_passed=2,fixed_IO_passed=6,
        threshold_Pa=100,interpretation='Fixed planning passed the full fixture repeatability gate. No physical or large-cell convergence claim.',
        source_sha256={n:hashlib.sha256((RESULTS/n).read_bytes()).hexdigest() for n in ['native_strict_full_verified.json','FFTW_full_verified.json']})
    (DEST/'source_data.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))


if __name__=='__main__':main()
