"""Recompute signs and magnitude gaps from all unchanged original records."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections
import datetime
import hashlib
import json
import math
import statistics
import zipfile
from refine_attribution_paths_20261119 import prior_record

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'releases/attribution_path_gap_20261119'
ARCHIVE=ROOT/'artifacts/physical-study-20261117/attribution_complete_raw_20261119.zip'
SHA='c6511618c841ce13191a63b51c9751638cb125d3850577fbb8f5991f59dd91e4'


def main():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==SHA
    rows=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest=json.loads(z.read('manifest.json'));assert z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'manifest.json'}
        for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
        base='results/attribution_external_panel_20261117/'
        p=json.loads(z.read(base+'protocol.json'));end=json.loads(z.read(base+'completed.json'))
        assert len(p['runs'])*len(p['panel'])==end['cases']==672
        assert hashlib.sha256(z.read(base+'protocol.json')).hexdigest()==end['protocol_sha256']
        for name,h in end['results_sha256'].items():
            data=z.read(base+'cases/'+name);assert hashlib.sha256(data).hexdigest()==h
            old=json.loads(data);row=prior_record(old)
            row.update(source_result_sha256=h,original_integration_points=old['integration_points'],
                       original_global_relative_residual=old['relative_residual'])
            # Independently check the two sums without calling prior_record.
            for key in ['top','nearest']:
                vals=[old['attribution'][i] for i in row['sets'][key]]
                assert row[key]['signed_sum_eV']==math.fsum(vals)
                assert row[key]['sum_absolute_eV']==math.fsum(map(abs,vals))
            rows.append(row)
    assert len(rows)==len({(r['model'],r['sample']) for r in rows})==672
    by_material={}
    for f in ['SrMnO3','LaMnO3','CsPbI3']:
        selected=[r for r in rows if r['formula']==f];group=dict(cases=len(selected))
        for name in ['top','nearest']:
            values=[r[name] for r in selected]
            group[name]=dict(all_ten_negative=sum(v['negative']==10 for v in values),
                zero_cancellation=sum(v['cancellation_fraction']==0 for v in values),
                magnitude_mismatch_eV=dict(min=min(v['magnitude_mismatch_eV'] for v in values),
                    median=statistics.median(v['magnitude_mismatch_eV'] for v in values),max=max(v['magnitude_mismatch_eV'] for v in values)))
        by_material[f]=group
    summary=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=SHA,
        original_protocol_sha256=end['protocol_sha256'],cases=672,sets_evaluated=1344,
        by_material=by_material,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Post hoc derivation from all original 672 records. No new predictions, independent samples, deletion signs or rigorous integration-error bounds are supplied by these records.')
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    (OUT/'records.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    text='''归因路径与删边响应：原始记录中的符号检查

全部 42 个结构 × 16 份权重的 672 组，保留两种原始前十边选择，共 1344 个选择集合。
逐组复算发现：每个集合内的十个已存储归因值均为负，符号抵消比例均为零。
因此，报告中的线性符号抵消反例虽然在数学上成立，却不是这批已存储选择集合的直接解释。

定义 B(S)=sum_{e in S} A_e，I(S)=|E(1)-E(1-chi_S)|。
原始屏蔽记录只存了绝对响应 I，未保留带符号的 D(S)。
这里的差值 L(S)=||B(S)|-I(S)|，是给定存储 B 时 |B-D| 的下界；不能据此恢复 D 的符号。
La 的归因前十集合 L 中位数为 11.1175749876 eV，距离前十集合为 4.6984467710 eV。
这些是内部屏蔽路径的能量量纲差值，不能称为真实键能误差。

原归因通过的是所有边总和的完整性检查，不能将这一总残差当作任意边子集的积分误差上界。
在全体 672 组合上进一步计算带符号端点和两条删边路径，并以 33/65/129 点嵌套积分细化：
原始边集合、权重、结构和判定不变；记录全部失败。细化差仍仅是经验指标，不是严格积分误差界。
正式注册及实际进程见同目录 path_refinement_protocol.json、path_refinement_launch.json（启动后保存）。

这份结果由完整原始 ZIP 逐成员核验后生成。源码为 experimental/attribution/summarize_attr_path_gap.py，
数值定义及后续运行脚本为 experimental/attribution/refine_attr_paths.py。
原图文补充保持冻结版本；本说明将“符号抵消可导致失败”的一般反例与本批材料实际情况分开。
'''
    (OUT/'结果与后续核验说明.txt').write_text(text,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
