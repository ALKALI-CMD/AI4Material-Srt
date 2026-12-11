"""Shared periodic, fixed-cell perovskite displacement paths.

Rotational amplitudes parametrize linear tangential displacements in degrees;
they are not exact finite rigid-octahedron rotations. Q2 is a bond-length mode
in Angstrom. Only X atoms move on these paths, which limits atomic attribution.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
from ase import Atoms

SPECIES={'SrMnO3':('Sr','Mn','O'),'LaMnO3':('La','Mn','O'),'CsPbI3':('Cs','Pb','I')}
MODES=['M_z','R_z','R_xy_M_z','Q2_xy']


def make_path(formula,volume_per_formula,mode,amplitude,repeat=2):
    if mode not in MODES or repeat%2:
        raise ValueError('An even supercell and a registered M/R/Q2 mode are required')
    a=volume_per_formula**(1/3)
    a_symbol,b_symbol,x_symbol=SPECIES[formula]
    symbols=[];positions=[];tangent=[]
    for i in range(repeat):
        for j in range(repeat):
            for k in range(repeat):
                cell=np.array([i,j,k]);base=a*cell
                symbols.extend([a_symbol,b_symbol]);positions.extend([base+a/2,base]);tangent.extend([np.zeros(3),np.zeros(3)])
                r_sign=(-1)**(i+j+k);m_sign=(-1)**(i+j)
                omega={'M_z':[0,0,m_sign],'R_z':[0,0,r_sign],'R_xy_M_z':[r_sign,r_sign,m_sign],'Q2_xy':[0,0,0]}[mode]
                for axis in np.eye(3):
                    bond=a/2*axis
                    if mode=='Q2_xy':
                        derivative=m_sign*(axis[0]-axis[1])*axis/(2*np.sqrt(2))
                    else:
                        derivative=np.cross(np.deg2rad(omega),bond)
                    symbols.append(x_symbol);positions.append(base+bond+amplitude*derivative);tangent.append(derivative)
    return Atoms(symbols,positions=positions,cell=np.eye(3)*repeat*a,pbc=True),np.array(tangent)


def integrate_path(calc,formula,volume_per_formula,mode,endpoint,points):
    nodes,weights=np.polynomial.legendre.leggauss(points)
    attribution=None
    for t,w in zip((nodes+1)/2,weights/2):
        atoms,tangent=make_path(formula,volume_per_formula,mode,endpoint*t)
        atoms.calc=calc
        contribution=-np.sum(atoms.get_forces()*tangent*endpoint,axis=1)*w
        attribution=contribution if attribution is None else attribution+contribution
    return attribution
