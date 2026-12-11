"""Candidate CPU runtime helpers. This module cannot launch a calculation.

Keep the legacy 4329-case physical contract. Magnetic inputs tighten SCF and
use atomic initialization; nonspin inputs remain unchanged. Any future runner
must first require the complete independently replayed 11-case I/O gate and
must still validate actual relaxed references and every physical output.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import io
import json
import os
import re
import xml.etree.ElementTree as ET
from ase.io.espresso import read_fortran_namelist

SYSTEMS=('SrMnO3','LaMnO3','CsPbI3_black')
INTERPOSER='results/qe_fftw_plan_diagnostic_20261118_v2/trace.so'


def adapt_input(text,data,magnetic):
    """Return changed text/data after comparing every namelist and every card."""
    before,cards=read_fortran_namelist(io.StringIO(text))
    if before['control']['calculation']!='scf' or before['control']['disk_io']!='minimal':
        raise ValueError('Only the existing minimal-I/O phonon SCF input is accepted')
    if (before['system'].get('nspin',1)==2)!=magnetic:
        raise ValueError('Declared magnetic runtime and actual input differ')
    expected=copy.deepcopy(before);changed=copy.deepcopy(data)
    updated=text
    if magnetic:
        if before['electrons'].get('conv_thr')!=1e-10 or before['electrons'].get('electron_maxstep')!=200:
            raise ValueError('Unexpected legacy SCF precision/budget')
        if 'startingwfc' in before['electrons']:
            raise ValueError('Unexpected initializer in original physical writer')
        for name,value in [('conv_thr','1e-18'),('electron_maxstep','600')]:
            pattern=r'(?m)^(\s*'+name+r'\s*=\s*)[^\n]+'
            updated,count=re.subn(pattern,lambda m:m.group(1)+value,updated)
            if count!=1:raise ValueError('Ambiguous SCF field '+name)
        if updated.count('&ELECTRONS\n')!=1:raise ValueError('Unexpected ELECTRONS section')
        updated=updated.replace('&ELECTRONS\n',"&ELECTRONS\n   startingwfc      = 'atomic'\n")
        for target in [expected['electrons'],changed['electrons']]:
            target.update(conv_thr=1e-18,electron_maxstep=600,startingwfc='atomic')
    after,after_cards=read_fortran_namelist(io.StringIO(updated))
    if after!=expected or cards!=after_cards:
        raise ValueError('Input adaptation changed an undeclared field or physical card')
    return updated,changed


def runtime_environment(project_root,folder,parent_environment=None):
    root=Path(project_root).resolve();folder=Path(folder).resolve()
    if not folder.is_relative_to(root):raise ValueError('Runtime storage must stay inside project')
    env=dict(os.environ if parent_environment is None else parent_environment)
    env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               LD_PRELOAD=str(root/INTERPOSER),ATOMLENS_FFTW_MODE='estimate',ATOMLENS_FFTW_LOG=str(folder/'plans.jsonl'),
               TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'))
    env.pop('ATOMLENS_QE_EIGEN_FLOOR',None)
    return env


def require_complete_io_gate(panel,audit):
    """A passing subset or successful decode alone must never open the gate."""
    keys={s+'__'+mode for s in SYSTEMS for mode in ['low','low_repeat','minimal']+(['random_control'] if s!='CsPbI3_black' else [])}
    expected_pairs={(s,'low',mode) for s in SYSTEMS for mode in ['low_repeat','minimal']}
    if not (panel.get('passed') and panel.get('cases')==panel.get('decoded_cases')==11):
        raise ValueError('Complete original 11-case gate has not passed')
    if not (audit.get('audit_completed') and audit.get('passed') and audit.get('all_outputs_independently_decoded')
            and audit.get('expected_outputs')==audit.get('independently_decoded_outputs')==11
            and not audit.get('failures') and audit.get('original_decisions_independently_reproduced')
            and audit.get('original_collector_passed')):
        raise ValueError('Complete independent I/O audit has not passed')
    if set(audit.get('audits',{}))!=keys or set(audit.get('source_receipts',{}))!=keys:
        raise ValueError('Independent gate is missing an original case')
    pairs=panel.get('comparisons',[]);branches=panel.get('initializer_branch_checks',[])
    if len(pairs)!=6 or {(v.get('system'),v.get('left'),v.get('right')) for v in pairs}!=expected_pairs:
        raise ValueError('Missing or duplicated I/O comparison')
    if len(branches)!=2 or {v.get('system') for v in branches}!={'SrMnO3','LaMnO3'}:
        raise ValueError('Missing magnetic initializer control')
    if not all(v.get('available') and v.get('passed') for v in pairs+branches):
        raise ValueError('A registered comparison is unavailable or failed')
    if pairs!=audit.get('comparisons') or branches!=audit.get('initializer_branch_checks'):
        raise ValueError('Independent audit and original decisions disagree')
    return True


def validate_runtime_output(folder,magnetic):
    """Extra numerical checks; does not replace legacy physical/XML checks."""
    folder=Path(folder);raw=(folder/'pw.out').read_text()
    if 'JOB DONE.' not in raw or re.search(r'Error in routine|convergence NOT achieved|Maximum CPU time exceeded',raw,re.I):
        raise ValueError('Incomplete numerical run')
    tree=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
    if tree.attrib.get('Units')!='Hartree atomic units':raise ValueError('Unexpected QE XML units')
    conv=tree.find('output/convergence_info/scf_conv')
    if conv is None or conv.findtext('convergence_achieved').strip()!='true':raise ValueError('SCF not converged')
    residual=2*float(conv.findtext('scf_error'));limit=1e-18 if magnetic else 1e-10
    if not 0<=residual<=limit:raise ValueError('SCF residual exceeds declared runtime threshold')
    if magnetic:
        starts=re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$',raw,re.M)
        bands=re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',raw)
        if len(starts)!=1 or len(bands)!=1 or starts[0][1].strip()!='atomic wfcs' or int(starts[0][0])<int(bands[0]):
            raise ValueError('Atomic initializer/band coverage differs from declared runtime')
    plans=[json.loads(line) for line in (folder/'plans.jsonl').read_text().splitlines()]
    if not plans or not all(v.get('original_flags')==0 and v.get('used_flags')==64 for v in plans):
        raise ValueError('Missing or incorrect fixed FFTW planning trace')
    return dict(scf_error_Ry=residual,scf_threshold_Ry=limit,iterations=int(conv.findtext('n_scf_steps')),
                outer_FFTW_plans=len(plans),mode='ESTIMATE',magnetic_atomic_initializer_checked=magnetic)
