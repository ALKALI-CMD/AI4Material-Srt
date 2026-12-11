"""Keep unavailable series, insufficient sampling and success distinct."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import math
import pytest
import diagnose_npt_sampling_20261119 as d


def stat(neff=25,blocks=6):
    return dict(available=True,effective_samples=neff,complete_blocks=blocks,
        block_confidence_interval_95=[-1.,1.] if blocks>=4 else None,
        adequate_effective_samples=neff>=20 and blocks>=4)


@pytest.mark.parametrize('neff,blocks,expected',[(20,4,'passed'),(19.99,4,'low_neff'),
    (20,3,'no_ci'),(19.99,3,'low_neff_and_no_ci')])
def test_exact_original_boundaries(neff,blocks,expected):
    assert d.classify(stat(neff,blocks))==expected


def test_unavailable_and_constant_are_distinct():
    assert d.classify(dict(available=False))=='unavailable'
    assert d.classify(dict(available=True,constant_series=True,effective_samples=None,
        block_confidence_interval_95=None,adequate_effective_samples=False))=='constant'


@pytest.mark.parametrize('change',['flag','blocks','interval','nonfinite','unavailable_pass'])
def test_corrupt_or_relaxed_status_rejected(change):
    value=stat()
    if change=='flag':value['adequate_effective_samples']=False
    elif change=='blocks':value['complete_blocks']=3
    elif change=='interval':value['block_confidence_interval_95']=[1.,-1.]
    elif change=='nonfinite':value['effective_samples']=math.nan
    else:value=dict(available=False,adequate_effective_samples=True)
    with pytest.raises(AssertionError):d.classify(value)


def row_fixture():
    stats={f:dict(stat(),mean=300. if f=='temperature_K_dof3N' else 1.,
        first_half_mean=1.,second_half_mean=1.) for f in d.FIELDS}
    checks={}
    for field in d.THERMO_GEOMETRIC:
        checks[field+'_effective_samples']=True;checks[field+'_half_window_agreement']=True
    checks.update(mean_temperature_within_5_percent=True,all_production_geometry_valid=True)
    return dict(statistics=stats,checks=checks,case=dict(relative_folder='example',system='SrMnO3',
        stage=dict(index=0,temperature_K=300)),model='efs_seed17',velocity_seed=37,
        preliminary_passed=True,all_six_mode_checks=True,both_passed=True,
        production_frames=150,fully_valid_production_frames=150)


def test_full_stage_and_each_observable_retained():
    row=row_fixture();result=d.summarize([row])
    assert result['joint_partition']['both_passed']==1
    assert len(result['field_categories'])==13
    assert all(sum(v.values())==1 for v in result['field_categories'].values())


def test_partial_geometry_is_not_mislabeled_as_only_low_neff():
    row=row_fixture();row['fully_valid_production_frames']=149
    row['checks']['all_production_geometry_valid']=False
    for mode in d.MODES:row['statistics'][mode]=dict(available=False)
    row.update(preliminary_passed=False,all_six_mode_checks=False,both_passed=False)
    result=d.summarize([row])
    assert result['mode_partition']['one_or_more_unavailable']==1
    assert result['mode_partition']['available_but_failed']==0


@pytest.mark.parametrize('change',['duplicate','temperature','geometry','modeflag'])
def test_failed_reconstruction_or_duplicate_stage_rejected(change):
    row=row_fixture();rows=[row]
    if change=='duplicate':rows.append(copy.deepcopy(row))
    elif change=='temperature':row['statistics']['temperature_K_dof3N']['mean']=400
    elif change=='geometry':row['fully_valid_production_frames']=149
    else:row['all_six_mode_checks']=False
    with pytest.raises(AssertionError):d.summarize(rows)
