"""Finite-size stress test; run separately from the structure matrix."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json,os,time
from pathlib import Path
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','1')
import numpy as np
import torch
from atomlens.models import calculator_by_name
from atomlens.structures import cspbi3_supercell,cspbi3_iodine_vacancy
from atomlens.differential import iodine_molecule
from atomlens.gating import edge_gate_integrated_gradients
from atomlens.chgnet_gating import chgnet_edge_gate_integrated_gradients
from run_validation import dump,OUT

torch.set_num_threads(1)
for model in ['chgnet','mace-mp']:
    torch.set_default_dtype(torch.float32 if model=='chgnet' else torch.float64)
    calc=calculator_by_name(model,device='cpu',float64=model=='mace-mp')
    molecule=iodine_molecule();molecule.calc=calc;mu=molecule.get_potential_energy()/2
    for n in [2,3,4,5,6]:
        target=OUT/model/f'size_n{n}.json'
        if target.exists():continue
        start=time.time();p=cspbi3_supercell(n=n);v=cspbi3_iodine_vacancy(n=n)
        p.calc=calc;v.calc=calc;ep=p.get_potential_energy();ev=v.get_potential_energy()
        result=dict(n=n,atoms_perfect=len(p),atoms_vacancy=len(v),mu_I_model_eV=mu,
                    energy_perfect=ep,energy_vacancy=ev,unrelaxed_reference_energy=ev-ep+mu)
        if n in [2,4]:
            method=edge_gate_integrated_gradients if model=='mace-mp' else chgnet_edge_gate_integrated_gradients
            r=method(calc,v,n_steps=33)
            result['gate_points']=33
            result['gate_relative_residual']=abs(r['completeness_residual'])/abs(r['energy_full']-r['energy_closed'])
            result['gate_pair_count']=len(r['attribution'])
        result['seconds']=time.time()-start;dump(target,result);print(model,n,result['seconds'],flush=True)
