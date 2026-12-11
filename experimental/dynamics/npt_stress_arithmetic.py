"""Independent stress bookkeeping with the stored IEEE precision respected.

ASE adds the double-precision kinetic stress IN PLACE to the calculator stress.
For float32 calculators, both that addition and division into GPa round to
float32. Only the already rounded GPa virial was recorded. Recover all nearby
native float32 values that reproduce that recorded virial exactly, then require
the recorded total stress to be an exact possible result of ASE's arithmetic.
This does not widen a physical tolerance or alter any saved trajectory.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
from ase import units


def check_stress(virial, total, pressure, momenta, masses, cells):
    virial=np.asarray(virial);total=np.asarray(total);pressure=np.asarray(pressure)
    if virial.dtype!=total.dtype or virial.dtype not in [np.dtype('float32'),np.dtype('float64')]:
        raise ValueError('Unexpected recorded stress precision')
    if virial.shape!=total.shape or virial.ndim!=3 or virial.shape[1:]!=(3,3):
        raise ValueError('Unexpected stress tensor shape')
    volume=np.linalg.det(cells)
    if not np.isfinite(volume).all() or np.any(volume<=0):raise ValueError('Invalid cell volumes')
    kinetic=-np.einsum('tna,tnb,n->tab',momenta,momenta,1/np.asarray(masses))/volume[:,None,None]
    reconstructed=virial.astype(np.float64)+kinetic/units.GPa
    error=float(np.max(abs(reconstructed-total.astype(np.float64))))
    if virial.dtype==np.dtype('float64'):
        np.testing.assert_allclose(reconstructed,total,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(-np.trace(reconstructed,axis1=1,axis2=2)/3,pressure,rtol=1e-10,atol=1e-10)
        method='Original float64 reconstruction and unchanged 1e-10 tolerance'
    else:
        factor=np.asarray(units.GPa,dtype=np.float32)
        center=(virial*factor).astype(np.float32)
        lower1=np.nextafter(center,np.float32(-np.inf));upper1=np.nextafter(center,np.float32(np.inf))
        candidates=np.stack([np.nextafter(lower1,np.float32(-np.inf)),lower1,center,
                             upper1,np.nextafter(upper1,np.float32(np.inf))])
        # Roundtrip equality filters out neighboring values that could not
        # have produced the saved virial. This is an exact representability
        # check, not a multi-ULP tolerance on the observed total.
        eligible=(candidates/factor)==virial[None]
        predicted=((candidates.astype(np.float64)+kinetic[None]).astype(np.float32)/factor)
        accepted=np.any(eligible & (predicted==total[None]),axis=0)
        if not accepted.all():
            raise ValueError(f'{np.count_nonzero(~accepted)} total-stress components are incompatible with recorded float32 arithmetic')
        expected_pressure=-np.trace(total,axis1=1,axis2=2)/3
        np.testing.assert_array_equal(expected_pressure,pressure)
        method='Exact admissible float32 divide/add/divide arithmetic; exact float32 trace pressure'
    return dict(dtype=str(virial.dtype),method=method,maximum_float64_bookkeeping_difference_GPa=error)
