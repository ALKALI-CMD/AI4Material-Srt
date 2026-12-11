import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import pytest
import build_qe_eigenfloor_diagnostic_20261119 as a


SOURCE='''subroutine electrons_scf
  LOGICAL :: lhb
  lhb = .FALSE.
        ethr = MAX( ethr, 1.D-13 )
              ethr = MAX( 0.1D0*dr2 / MAX( 1.D0, nelec ), 1.D-13 )
end subroutine electrons_scf
'''


def test_patch_preserves_other_code_and_both_floor_sites():
    sentinel='! unrelated physical equations and a value 1.D-13 stay intact\n'
    text=a.patched(SOURCE+sentinel)
    assert text.endswith(sentinel)
    assert 'MAX( ethr, atomlens_diago_floor )' in text
    assert 'MAX( 0.1D0*dr2 / MAX( 1.D0, nelec ), atomlens_diago_floor )' in text
    original=text.replace(a.DECLARATIONS,'').replace(a.SELECTOR,'').replace('MAX( ethr, atomlens_diago_floor )','MAX( ethr, 1.D-13 )').replace('MAX( 0.1D0*dr2 / MAX( 1.D0, nelec ), atomlens_diago_floor )','MAX( 0.1D0*dr2 / MAX( 1.D0, nelec ), 1.D-13 )')
    assert original==SOURCE+sentinel


@pytest.mark.parametrize('bad',[SOURCE.replace('MAX( ethr, 1.D-13 )','MAX( ethr, 1.D-12 )'),SOURCE+SOURCE,SOURCE.replace('  lhb = .FALSE.','  lhb = .TRUE.')])
def test_unexpected_source_is_rejected(bad):
    with pytest.raises(ValueError):a.patched(bad)
