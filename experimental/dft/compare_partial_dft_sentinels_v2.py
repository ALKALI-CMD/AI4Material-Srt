"""Exploratory comparison of all locked models against incomplete DFT references.

Exactly two structures per material, all four completed paired DFT settings,
and every one of the 20 previously evaluated weights. No model selection.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile
import numpy as np

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
OUT=ROOT/'results/partial_dft_sentinel_comparison_20261118_v2'
PATHS=ROOT/'results/distortion_paths_20261116'
DFT=ROOT/'results/qe_distortion_convergence_continuation_20261117'
AUDITS={'SrMnO3':'sr_convergence8_audit_20261118','CsPbI3_black':'cs_convergence9_audit_20261118_v2'}
EXPECTED={'SrMnO3':'7a32ea9aa1788c3addcb0d8480c44f8b61897b93d8dfa2c9cb081fff09b08822',
          'CsPbI3_black':'04edf370dcee53216604a345bed19698cf47c3740e6fb540aed5f75d366b75d6'}
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not OUT.exists()
    complete=read(PATHS/'completed.json');protocol=read(PATHS/'protocol.json');structures=read(PATHS/'structures.json')
    assert sha(PATHS/'protocol.json')==complete['protocol_sha256'] and sha(PATHS/'structures.json')==complete['structures_sha256']
    dp=read(DFT/'protocol.json')
    assert dp['source_hashes']['path_protocol']==complete['protocol_sha256'] and dp['source_hashes']['path_structures']==complete['structures_sha256']
    failed=ROOT/'results/partial_dft_sentinel_comparison_20261118'
    files=[Path(__file__),DFT/'protocol.json',PATHS/'protocol.json',PATHS/'structures.json',PATHS/'completed.json',
           failed/'protocol.json',failed/'failure.json',ROOT/'experimental/dft/compare_partial_dft_sentinels.py']
    cases={}; models={}
    for system,folder in AUDITS.items():
        f=ROOT/'results'/folder/'audit.json';a=read(f);archive=f.parent/'audit_evidence.zip'
        assert sha(archive)==EXPECTED[system]
        with zipfile.ZipFile(archive) as z:
            manifest=json.loads(z.read('manifest.json'))
            for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
        assert a['protocol_sha256']==sha(DFT/'protocol.json') and not a['full_reference_accepted']
        cases[system]=a['cases'];files.extend([f,archive])
        records={}
        for sentinel,mode,amp in [('cubic','M_z',0),('coupled6','R_xy_M_z',6)]:
            matched=[v for v in structures[system][mode] if v['amplitude']==amp];assert len(matched)==1
            records[sentinel]=matched[0]
            for j in dp['jobs'][system]:
                if j['sentinel']==sentinel:
                    for key in ['numbers','cell_A','positions_A']:
                        assert j['structure'][key]==matched[0][key]
        models[system]=[]
        for key,h in complete['result_sha256'].items():
            if not key.startswith(system+'__'):continue
            f=PATHS/(key+'.json');assert sha(f)==h;d=read(f);files.append(f)
            assert d['system']==system and d['run'] in protocol['runs']
            values=d['curves']['R_xy_M_z']['values'];point=next(v for v in values if v['amplitude']==6)
            reference=next(v for v in d['curves']['M_z']['values'] if v['amplitude']==0)
            assert abs(reference['energy_total_eV']-d['reference_energy_total_eV'])<=1e-7
            energy=(point['energy_total_eV']-reference['energy_total_eV'])/40
            assert abs(energy-point['relative_energy_eV_per_atom'])<=1e-9
            models[system].append(dict(key=key,variant=d['run']['variant'],seed=d['run']['seed'],
                                      relative_energy_meV_per_atom=1000*energy,
                                      directional_derivative_meV_per_atom_per_degree=1000*point['directional_derivative_eV_per_parameter']/40,
                                      source_prediction_sha256=h))
        assert len(models[system])==20
        tangent=np.array(records['coupled6']['derivative_A_per_parameter'])
        for level in ['cut0_k2','cut1_k2','cut2_k2','cut2_k3']:
            c=cases[system][level+'__cubic']['prediction'];d=cases[system][level+'__coupled6']['prediction']
            cases[system][level]=dict(level=cases[system][level+'__cubic']['level'],
                                     relative_energy_meV_per_atom=1000*(d['energy_total_eV']-c['energy_total_eV'])/40,
                                     directional_derivative_meV_per_atom_per_degree=-1000*float(np.sum(np.array(d['forces_eV_per_A'])*tangent))/40)
    registration=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),systems=list(AUDITS),
                      mode='R_xy_M_z',amplitude_degrees=6,reference='same material cubic, fixed 40-atom cell',
                      model_weights_per_system=20,completed_DFT_levels=['cut0_k2','cut1_k2','cut2_k2','cut2_k3'],
                      candidate_reporting_level='cut2_k3: highest completed paired grid, not accepted converged reference',
                      units='Registered ASE CODATA2006 E/F conversions retained; XML geometry audit uses QE2018 Bohr convention',
                      selection='Post hoc exploratory comparison, all locked model weights, no training or selection changes',
                      source_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
                      scope='Two fixed structures per material, not an independent large test set. '
                            'Differences across four DFT settings are sensitivity diagnostics, not confidence intervals '
                            'or rigorous errors against exact DFT. No accepted DFT accuracy, full curves, minima, '
                            'curvatures, phonon, phase or Tc claim. Native CHGNet repeatability limitations remain.')
    OUT.mkdir();(OUT/'protocol.json').write_text(json.dumps(registration,indent=2));files.append(OUT/'protocol.json')
    results={}
    for system in AUDITS:
        refs={level:cases[system][level] for level in registration['completed_DFT_levels']}
        rows=models[system]
        for row in rows:
            row['differences_by_DFT_level']={level:{metric:row[metric]-ref[metric] for metric in ['relative_energy_meV_per_atom','directional_derivative_meV_per_atom_per_degree']} for level,ref in refs.items()}
        results[system]=dict(profile=dp['profiles'][system],DFT=refs,models=rows,
                            energy_sign_agreement_at_k3=sum(bool(np.sign(row['relative_energy_meV_per_atom'])==np.sign(refs['cut2_k3']['relative_energy_meV_per_atom'])) for row in rows))
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),
                results=results,scope=registration['scope'])
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2));files.append(OUT/'comparison.json')
    with zipfile.ZipFile(OUT/'comparison_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):name=str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    summary={s:dict(reference=results[s]['DFT']['cut2_k3'],sign_agreement=results[s]['energy_sign_agreement_at_k3'],
                    model_energies={r['key']:r['relative_energy_meV_per_atom'] for r in results[s]['models']}) for s in AUDITS}
    print(json.dumps(dict(summary=summary,archive_sha256=sha(OUT/'comparison_evidence.zip'),files=len(manifest))))


if __name__=='__main__':main()
