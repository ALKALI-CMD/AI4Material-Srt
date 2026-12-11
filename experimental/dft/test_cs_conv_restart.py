import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import PurePosixPath as Path
import pytest
from resume_cs_convergence_20261119 import clean_stop,resumed_input,normalized_input


TEXT="""&CONTROL
 outdir = '/old/case/scratch'
 restart_mode = 'from_scratch'
 max_seconds = 86400
/
&SYSTEM
 ecutwfc = 80
 ecutrho = 640
/
&ELECTRONS
 conv_thr = 1e-09
 mixing_beta = 0.2
/
"""


def test_restart_preserves_all_physical_lines_and_time_budget():
    new=resumed_input(TEXT,Path('/old/case'),Path('/new/case'))
    assert "restart_mode = 'restart'" in new and "outdir = '/new/case/scratch'" in new
    assert normalized_input(new)==normalized_input(TEXT)
    assert 'max_seconds = 86400' in new


def test_wrong_source_path_rejected():
    with pytest.raises(ValueError,match='Unexpected checkpoint'):resumed_input(TEXT,Path('/wrong'),Path('/new'))


@pytest.mark.parametrize('live,code,passed,raw,scf,kpoint',[
    (True,0,False,'Maximum CPU time exceeded\nJOB DONE.',True,True),
    (False,1,False,'Maximum CPU time exceeded\nJOB DONE.',True,True),
    (False,0,True,'Maximum CPU time exceeded\nJOB DONE.',True,True),
    (False,0,False,'JOB DONE.',True,True),
    (False,0,False,'Maximum CPU time exceeded',True,True),
    (False,0,False,'Maximum CPU time exceeded\nJOB DONE.',False,True),
    (False,0,False,'Maximum CPU time exceeded\nJOB DONE.',True,False),
])
def test_no_restart_without_all_stop_evidence(live,code,passed,raw,scf,kpoint):
    with pytest.raises(ValueError):clean_stop(dict(exit_code=code,passed=passed),raw,live,scf,kpoint)


def test_verified_clean_stop_accepted():
    clean_stop(dict(exit_code=0,passed=False),'Maximum CPU time exceeded\nJOB DONE.',False,True,True)
