"""Guard the full Sr continuation, scientific thresholds and receipt adapters.

Fixtures are synthetic acceptance/identity cases, not material measurements.
Real seventeen-grid and seventy-two reference input roundtrips run in preflight.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import copy
import json
import tempfile
import unittest
import numpy as np
import continue_sr_k5_grid_reference_20261119 as m
import extend_sr_kmesh_20261119 as extension


def accepted_panel():
    results={key:dict(passed=True,magnetic_audit={'passed':True},prediction=dict(
        energy_total_eV=(-.08 if key.startswith(('cut2_k4','cut2_k5')) else 0.),
        forces_eV_per_A=np.zeros((40,3)).tolist(),
        stress_tension_positive_GPa=np.zeros((3,3)).tolist())) for key in extension.KEYS}
    checks=extension.compare(results)
    record=dict(SCFs=12,new_SCFs=2,protocol_sha256=m.EXTENSION_SHA,
        required_final_pairs=extension.REQUIRED[:],checks=copy.deepcopy(checks),
        numerically_converged=True,selected_level='cut2_k5',original_numerically_converged=False)
    return results,checks,record


class CompletionTests(unittest.TestCase):
    def test_full_panel_accepts_with_historical_failure_retained(self):
        _,checks,record=accepted_panel()
        m.check_completion(record,checks,extension.REQUIRED)
        self.assertFalse(checks['cut2_k3__cut2_k4']['passed'])

    def test_missing_old_or_new_case_cannot_reach_acceptance(self):
        for key in ['cut0_k2__cubic','cut2_k4__coupled6','cut2_k5__coupled6']:
            with self.subTest(key=key):
                results,_,_=accepted_panel();results.pop(key)
                with self.assertRaises(ValueError):extension.compare(results)

    def test_completion_counts_provenance_and_selected_grid_are_required(self):
        for field,value in [('SCFs',11),('new_SCFs',1),('protocol_sha256','other'),
                ('numerically_converged',False),('selected_level','cut2_k4'),
                ('original_numerically_converged',True)]:
            with self.subTest(field=field):
                _,checks,record=accepted_panel();record[field]=value
                with self.assertRaises(ValueError):m.check_completion(record,checks,extension.REQUIRED)

    def test_missing_comparison_or_final_requirement_rejected(self):
        _,checks,record=accepted_panel();checks.pop('cut0_k2__cut1_k2')
        record['checks']=checks
        with self.assertRaises(ValueError):m.check_completion(record,checks,extension.REQUIRED)
        _,checks,record=accepted_panel();required=extension.REQUIRED[:1]
        record['required_final_pairs']=required
        with self.assertRaises(ValueError):m.check_completion(record,checks,required)

    def test_old_failure_cannot_be_erased(self):
        _,checks,record=accepted_panel();checks['cut2_k3__cut2_k4']['passed']=True
        record['checks']=checks
        with self.assertRaises(ValueError):m.check_completion(record,checks,extension.REQUIRED)

    def test_final_cutoff_or_kmesh_failure_rejected_even_with_success_flag(self):
        for pair in extension.REQUIRED:
            with self.subTest(pair=pair):
                _,checks,record=accepted_panel();checks[pair]['passed']=False
                record['checks']=checks
                with self.assertRaises(ValueError):m.check_completion(record,checks,extension.REQUIRED)

    def test_second_sentinel_force_and_relative_energy_still_checked(self):
        for field in ['force','relative']:
            with self.subTest(field=field):
                results,_,record=accepted_panel()
                if field=='force':results['cut2_k5__coupled6']['prediction']['forces_eV_per_A'][39][2]=.010001
                else:
                    results['cut2_k5__cubic']['prediction']['energy_total_eV']+=.016
                    results['cut2_k5__coupled6']['prediction']['energy_total_eV']-=.016
                checks=extension.compare(results);record['checks']=checks
                with self.assertRaises(ValueError):m.check_completion(record,checks,extension.REQUIRED)


class ContractTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);root=Path(temp.name)
        for name,folder in [('ROOT',root),('OLD_GRID',root/'old_grid'),('OLD_REFERENCE',root/'old_reference'),
                ('DEPENDENCY',root/'dependency'),('GRID',root/'grid'),('REFERENCE',root/'reference')]:
            p=patch.object(m,name,folder);p.start();self.addCleanup(p.stop)
        (root/'experimental/.original').mkdir()
        for name in m.SOURCES:(root/'experimental/.original'/name).write_text(name)
        for folder in [m.OLD_GRID,m.OLD_REFERENCE,m.DEPENDENCY]:
            folder.mkdir();(folder/'protocol.json').write_text('{}')

    def fixture(self):
        jobs=[dict(key=str(i),aliases=[dict(mode='zero'+str(j),amplitude=0.) for j in range(4)] if i==0 else
                [dict(mode='signed',amplitude=(-6. if i%2 else 6.))],
            input_sha256='old',input_data={'control':{'outdir':'old','max_seconds':86400}},
            initial_magnetic_moments_muB=[3.,-3.],structure={'numbers':[25,25],'positions_A':[[0.,0.,0.],[1.,1.,1.]]},
            level=dict(name='cut2_k4',ecutwfc_Ry=95,ecutrho_Ry=1140,kmesh=[4,4,4])) for i in range(17)]
        jobs[0]['reuse_convergence_key']='cut2_k4__cubic';jobs[1]['reuse_convergence_key']='cut2_k4__coupled6'
        profiles={m.SYSTEM:{'functional':'PBEsol','U_eV':3.,'order':'G-AFM'},'LaMnO3':{'other':'fixed'},'CsPbI3_black':{'other':'fixed'}}
        oldg=dict(profiles=profiles,jobs={m.SYSTEM:jobs},grid={'signed':True},
            convergence_thresholds=extension.LIMITS.copy(),openmp_threads_per_worker=8,
            scripts_sha256={'original.py':'unchanged'},source_sha256={'source.json':'fixed'})
        oldr=dict(profiles=profiles,levels={},branches=['grid_minimum','cubic_rattle'],
            rattle_seed=74291,rattle_sigma_A=.01,acceptance={'maximum_force_eV_per_A':.002,'maximum_stress_component_GPa':.02},
            convergence_thresholds=extension.LIMITS.copy(),optimization={'SCF_convergence_Ry':1e-10},
            scripts_sha256={'original.py':'unchanged'},preflight_sha256='original-io-proof')
        gp,rp=copy.deepcopy(oldg),copy.deepcopy(oldr)
        gp['profiles']={m.SYSTEM:copy.deepcopy(profiles[m.SYSTEM])};rp['profiles']=copy.deepcopy(gp['profiles'])
        for job in gp['jobs'][m.SYSTEM]:
            job['level']=copy.deepcopy(m.BASE);job['input_sha256']='new';job['input_data']['control']['outdir']='new'
            if 'reuse_convergence_key' in job:job['reuse_convergence_key']=job['reuse_convergence_key'].replace('cut2_k4','cut2_k5')
        rp['levels']={m.SYSTEM:m.levels()};gp['dependency_protocol_sha256']=m.EXTENSION_SHA
        for target in [gp,rp]:
            target['scripts_sha256'].update({n:m.sha(m.ROOT/'experimental/.original'/n) for n in m.SOURCES})
            target['continuation']=m.continuation_record()
        gp['source_sha256'].update({str(p.relative_to(m.ROOT)):m.sha(p) for p in
            [m.OLD_GRID/'protocol.json',m.OLD_REFERENCE/'protocol.json',m.DEPENDENCY/'protocol.json']})
        return gp,rp,oldg,oldr

    def test_all_geometries_signed_points_and_stricter_probes_retained(self):
        gp,rp,oldg,oldr=self.fixture();m.assert_contract(gp,rp,oldg,oldr)
        self.assertEqual(rp['levels'][m.SYSTEM]['denser_kmesh']['kmesh'],[6,6,6])
        self.assertEqual(rp['levels'][m.SYSTEM]['higher_cutoff']['ecutwfc_Ry'],114.)
        self.assertEqual(sum('reuse_convergence_key' not in j for j in gp['jobs'][m.SYSTEM]),15)

    def test_geometric_magnetic_and_scope_changes_rejected(self):
        for change in ['drop','duplicate','sign','position','magnetic','wrong_reuse','foreign_material']:
            with self.subTest(change=change):
                gp,rp,oldg,oldr=self.fixture();jobs=gp['jobs'][m.SYSTEM]
                if change=='drop':jobs.pop()
                elif change=='duplicate':jobs[-1]=copy.deepcopy(jobs[0])
                elif change=='sign':jobs[1]['aliases'][0]['amplitude']=6.
                elif change=='position':jobs[1]['structure']['positions_A'][0][0]=.01
                elif change=='magnetic':jobs[1]['initial_magnetic_moments_muB'][0]=-3.
                elif change=='wrong_reuse':jobs[0]['reuse_convergence_key']='cut2_k4__cubic'
                else:gp['profiles']['LaMnO3']={}
                with self.assertRaises(ValueError):m.assert_contract(gp,rp,oldg,oldr)

    def test_cutoffs_kmeshes_and_physical_profile_cannot_be_downgraded(self):
        for change in ['base_k4','smaller_cutoff','probe_k5','missing_cutoff','different_U']:
            with self.subTest(change=change):
                gp,rp,oldg,oldr=self.fixture()
                if change=='base_k4':gp['jobs'][m.SYSTEM][0]['level']['kmesh']=[4,4,4]
                elif change=='smaller_cutoff':gp['jobs'][m.SYSTEM][0]['level']['ecutwfc_Ry']=80
                elif change=='probe_k5':rp['levels'][m.SYSTEM]['denser_kmesh']['kmesh']=[5,5,5]
                elif change=='missing_cutoff':rp['levels'][m.SYSTEM].pop('higher_cutoff')
                else:rp['profiles'][m.SYSTEM]['U_eV']=0.
                with self.assertRaises(ValueError):m.assert_contract(gp,rp,oldg,oldr)

    def test_branches_thresholds_and_runtime_are_preserved(self):
        for change in ['branch','rattle','stationarity','convergence','SCF','threads']:
            with self.subTest(change=change):
                gp,rp,oldg,oldr=self.fixture()
                if change=='branch':rp['branches'].pop()
                elif change=='rattle':rp['rattle_seed']=1
                elif change=='stationarity':rp['acceptance']['maximum_force_eV_per_A']=.01
                elif change=='convergence':gp['convergence_thresholds']['relative_energy_eV_per_atom']=.001
                elif change=='SCF':rp['optimization']['SCF_convergence_Ry']=1e-8
                else:gp['openmp_threads_per_worker']=1
                with self.assertRaises(ValueError):m.assert_contract(gp,rp,oldg,oldr)

    def test_source_pins_and_full_continuation_provenance_are_mandatory(self):
        for change in ['source','original_source','protocol','metadata','dependency']:
            with self.subTest(change=change):
                gp,rp,oldg,oldr=self.fixture()
                if change=='source':rp['scripts_sha256'].pop(m.SOURCES[0])
                elif change=='original_source':gp['scripts_sha256']['original.py']='changed'
                elif change=='protocol':gp['source_sha256'].pop(str((m.DEPENDENCY/'protocol.json').relative_to(m.ROOT)))
                elif change=='metadata':rp['continuation']['reference_calculations']=4
                else:gp['dependency_protocol_sha256']='different'
                with self.assertRaises(ValueError):m.assert_contract(gp,rp,oldg,oldr)

    def test_live_parent_blocks_registration_and_launch_without_outputs(self):
        with patch.object(m,'parent_gate',side_effect=ValueError('Actual parent still live')),\
                patch.object(m.subprocess,'Popen',side_effect=AssertionError('Must not launch')):
            for action in [m.register,m.launch]:
                with self.assertRaisesRegex(ValueError,'still live'):action()
        self.assertFalse(m.GRID.exists());self.assertFalse(m.REFERENCE.exists())

    def test_partial_registration_is_preserved(self):
        m.GRID.mkdir();p=m.GRID/'partial';p.write_text('original')
        with patch.object(m,'parent_gate',side_effect=AssertionError('No overwrite')):
            with self.assertRaises(FileExistsError):m.register()
        self.assertEqual(p.read_text(),'original')


class BridgeTests(unittest.TestCase):
    def test_only_two_exact_sentinel_receipts_get_output_aliases(self):
        receipt=dict(passed=True,protocol_sha256=m.EXTENSION_SHA,artifacts_sha256={'pw.out':'digest'},prediction={'E':1.})
        before=copy.deepcopy(receipt);bridge=m.receipt_bridge(lambda p:receipt)
        for s in ['cubic','coupled6']:
            base=m.DEPENDENCY/m.SYSTEM/('cut2_k5__'+s);value=bridge(base/'completed.json')
            self.assertEqual(value['output_path'],str((base/'pw.out').relative_to(m.ROOT)))
            self.assertEqual(value['output_sha256'],'digest')
        for path in [m.DEPENDENCY/'completed.json',m.GRID/m.SYSTEM/'cut2_k5__cubic/completed.json',
                m.DEPENDENCY/'LaMnO3/cut2_k5__cubic/completed.json']:
            self.assertIs(bridge(path),receipt)
        self.assertEqual(receipt,before)

    def test_incomplete_or_foreign_sentinel_receipt_rejected(self):
        for receipt in [{},dict(passed=False),dict(passed=True,protocol_sha256='other'),
                dict(passed=True,protocol_sha256=m.EXTENSION_SHA,artifacts_sha256={})]:
            with self.subTest(receipt=receipt):
                with self.assertRaises(ValueError):m.receipt_bridge(lambda p:receipt)(m.DEPENDENCY/m.SYSTEM/'cut2_k5__cubic/completed.json')

    def test_launch_adapter_requires_full_process_identity(self):
        handle=dict(pid=12,start_ticks=500,command=['python','extension'])
        value=m.receipt_bridge(lambda p:handle)(m.DEPENDENCY/'launch.json')
        self.assertEqual(value,{m.SYSTEM:handle})
        for field in list(handle):
            broken=handle.copy();broken.pop(field)
            with self.assertRaises(ValueError):m.receipt_bridge(lambda p:broken)(m.DEPENDENCY/'launch.json')

    def test_callbacks_and_paths_restore_after_failure(self):
        original_load=lambda p:{};original_live=lambda h:False;original_audit=lambda *a:{}
        grid=SimpleNamespace(core=SimpleNamespace(load=original_load),live_receipt=original_live,
            audit_dependency=original_audit,DEPENDENCY=Path('/old_parent'),OUT=Path('/old_grid'))
        reference=SimpleNamespace(GRID=Path('/old_grid'),OUT=Path('/old_ref'))
        paths=(grid.DEPENDENCY,grid.OUT,reference.GRID,reference.OUT)
        with patch.object(m,'modules',return_value=(grid,reference,extension)):
            with self.assertRaisesRegex(RuntimeError,'diagnosis'):
                with m.runtime_bindings():
                    self.assertIs(grid.audit_dependency,m.extension_dependency)
                    self.assertEqual(grid.DEPENDENCY,m.DEPENDENCY)
                    raise RuntimeError('Keep failure for diagnosis')
        self.assertEqual((grid.DEPENDENCY,grid.OUT,reference.GRID,reference.OUT),paths)
        self.assertIs(grid.core.load,original_load);self.assertIs(grid.live_receipt,original_live)
        self.assertIs(grid.audit_dependency,original_audit)

    def test_foreign_material_or_protocol_cannot_use_extension_gate(self):
        with patch.object(m,'parent_gate',side_effect=AssertionError('Wrong route')):
            for system,digest in [('LaMnO3',m.EXTENSION_SHA),(m.SYSTEM,'other')]:
                with self.assertRaises(ValueError):m.extension_dependency(system,{'dependency_protocol_sha256':digest})

    def test_actual_live_parent_is_rejected_before_any_completion_read(self):
        fake=SimpleNamespace(verify=lambda p:None,actual=lambda h:True)
        protocol={'parent_worker':{'pid':2}}
        def load(path):
            if Path(path)==m.DEPENDENCY/'protocol.json':return protocol
            if Path(path)==m.DEPENDENCY/'launch.json':return {'pid':1}
            self.fail('A live producer must block completion replay')
        with patch.object(m,'bind',return_value=(None,None,fake)),\
                patch.object(m,'sha',return_value=m.EXTENSION_SHA),patch.object(m,'read',side_effect=load):
            with self.assertRaisesRegex(ValueError,'still live'):m.parent_gate()


if __name__=='__main__':unittest.main()
