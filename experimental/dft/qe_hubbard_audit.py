"""Decode final Hubbard-projected Mn spin moments from actual QE 7.5 output.

These are occupation-trace differences, not atomic-sphere or VASP projections.
Never accept the initial atomic occupations as the converged magnetic state.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import json
from pathlib import Path
import re
import numpy as np
from qe_distortion_convergence import PROFILES,atoms_from_record,starting_spins

NUMBER=r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?'


def audit_hubbard_spin(text,atoms,profile):
    if profile['order']=='nonspin':return dict(applicable=False,passed=True)
    if 'JOB DONE.' not in text or 'convergence has been achieved' not in text:
        raise ValueError('Do not identify a converged magnetic state from unfinished SCF')
    blocks=list(re.finditer(r'^.*HUBBARD OCCUPATIONS.*$',text,re.MULTILINE))
    iterations=list(re.finditer(r'iteration #\s+\d+',text))
    if not blocks or not iterations or blocks[-1].start()<iterations[-1].start():
        raise ValueError('No Hubbard occupations from the final SCF iteration')
    block=text[blocks[-1].end():]
    traces=re.findall(r'Tr\[ns\(\s*(\d+)\)\]\s*\(up, down, total\)\s*=\s*('+NUMBER+r')\s+('+NUMBER+r')\s+('+NUMBER+r')',block)
    moments=re.findall(r'Atomic magnetic moment for atom\s+(\d+)\s*=\s*('+NUMBER+r')',block)
    expected_indices=np.where(atoms.numbers==25)[0];expected_set={int(i)+1 for i in expected_indices}
    if len(traces)!=len(expected_indices) or {int(x[0]) for x in traces}!=expected_set or len(moments)!=len(expected_indices):
        raise ValueError('Hubbard output does not identify every Mn atom exactly once')
    reported={int(i):float(v.replace('D','E')) for i,v in moments};derived={}
    for index,up,down,total in traces:
        up,down,total=[float(v.replace('D','E')) for v in [up,down,total]];index=int(index)
        if abs(up+down-total)>3e-5 or abs(up-down-reported.get(index,float('inf')))>3e-5:
            raise ValueError('Occupation traces and printed magnetic moments disagree')
        derived[index]=up-down
    actual=np.array([derived[int(i)+1] for i in expected_indices]);initial=starting_spins(atoms,profile)[expected_indices]
    matching=np.all(actual*initial>0) or np.all(actual*initial<0)
    net=re.findall(r'^\s*total magnetization\s*=\s*('+NUMBER+r')',text,re.MULTILINE)
    if not net:raise ValueError('Missing final total magnetization')
    net=float(net[-1].replace('D','E'))
    return dict(applicable=True,passed=bool(matching and np.min(abs(actual))>.1 and abs(net)<.1),
        atom_indices_zero_based=expected_indices.tolist(),hubbard_3d_moment_muB=actual.tolist(),total_magnetization_muB=net,
        requested_pattern=profile['order'],thresholds=dict(minimum_site_magnitude_muB=.1,maximum_net_magnitude_muB=.1),
        convention='Final QE Mn-3d ortho-atomic occupation trace up-minus-down, independently checked against the printed moment; differs from atomic-sphere and VASP projections.',
        source='https://github.com/QEF/q-e/blob/qe-7.5/PW/src/write_ns.f90')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);parser.add_argument('--system',choices=list(PROFILES),required=True);parser.add_argument('--structure',type=Path,required=True);args=parser.parse_args()
    record=json.loads(args.structure.read_text())
    print(json.dumps(audit_hubbard_spin(args.output.read_text(),atoms_from_record(record),PROFILES[args.system]),indent=2))
