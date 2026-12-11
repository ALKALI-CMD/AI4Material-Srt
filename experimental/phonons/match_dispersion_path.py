"""Explicit reciprocal-coordinate path for matched phonon interpolation.

Nodes are coordinates of the actual reference cell, not symmetry labels.
No claim that a path samples the full Brillouin zone is made.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np

NODES=np.array([[0,0,0],[.5,0,0],[.5,.5,0],[0,0,0],[.5,.5,.5],[.5,0,0]],dtype=float)

def reciprocal_path(cell, intervals=40):
    cell=np.asarray(cell,dtype=float)
    if cell.shape!=(3,3) or not np.isfinite(cell).all() or abs(np.linalg.det(cell))<1e-12:
        raise ValueError('Reference cell must be finite and nonsingular')
    if isinstance(intervals,bool) or not isinstance(intervals,(int,np.integer)) or intervals<1:
        raise ValueError('Intervals must be a positive integer')
    basis=2*np.pi*np.linalg.inv(cell).T
    pieces=[np.linspace(a,b,intervals+1)[:-1] for a,b in zip(NODES[:-1],NODES[1:])]
    q=np.concatenate(pieces+[NODES[-1:]])
    cart=q@basis
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(cart,axis=0),axis=1))]
    return dict(q_fractional=q,q_cartesian_inverse_A=cart,distance_inverse_A=distance,
                reciprocal_rows_inverse_A=basis,node_indices=np.arange(len(NODES))*intervals,
                node_fractional=NODES.copy())

def require_matching_paths(left,right):
    for key in ['q_fractional','q_cartesian_inverse_A','distance_inverse_A',
                'reciprocal_rows_inverse_A','node_indices','node_fractional']:
        a,b=np.asarray(left[key]),np.asarray(right[key])
        if a.shape!=b.shape or not np.allclose(a,b,atol=1e-12,rtol=1e-12):
            raise ValueError('Phonon paths differ: '+key)
