"""Decode QE total forces without mistaking verbose component forces for atoms."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import re
from run_qe_smoke import parse_output


def parse_total_output(text,n_atoms):
    start=text.rfind('Forces acting on atoms')
    if start<0:raise ValueError('Missing total-force section')
    total=text.find('Total force',start)
    if total<0:raise ValueError('Missing total-force footer')
    block=text[start:total]
    rows=list(re.finditer(r'^\s*atom\s+\d+\s+type\s+\d+\s+force\s*=.*$',block,re.MULTILINE))
    if len(rows)<n_atoms:raise ValueError('Incomplete total-force block')
    # The first N lines are the total force block. Later identical-looking rows
    # are labelled nonlocal/ionic/local/etc. decompositions in verbosity=high.
    # Change only this parser view, never the original QE output artifact.
    view=text[:start]+block[:rows[n_atoms-1].end()]+'\n'+text[total:]
    result=parse_output(view,n_atoms)
    result['force_parsing']='First N total-force rows after Forces acting on atoms; verbose component rows excluded from parsing view only'
    return result
