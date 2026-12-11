"""Freeze a three-page NPT update and its complete, scoped source evidence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import fitz
from package_evidence import package

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'releases/npt_Sr_La_three_training_seeds_20261119'
FIG=ROOT/'report/output/figures/npt_Sr_La_three_training_seeds_20261119'
PDF=FIG/'AtomLens_Sr_La_三训练种子与采样诊断_20261119.pdf'
ARCHIVE=ROOT/'artifacts/physical-study-20261117/npt_progress_snapshot_20261119_sr_la_three_seeds.zip'
SHA='164c4244ac3d9e26d4d20070e7f8f14be728a79956b36ea22181f8fac63854c0'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SOURCES=['snapshot_npt_comparisons_20261119.py','snapshot_npt_progress_20261119.py','verify_npt_progress_20261119.py','verify_npt_efs_two_seeds_20261119.py',
         'test_npt_progress_20261119.py','plot_npt_progress_20261119.py','diagnose_npt_sampling_20261119.py',
         'test_npt_sampling_diagnosis_20261119.py','plot_npt_sampling_diagnosis_20261119.py',
         'build_npt_three_seeds_supplement_20261119.py','package_evidence.py']


def build():
    assert sha(ARCHIVE)==SHA and not PDF.exists()
    local=read(DATA/'local_verified.json');remote=read(DATA/'remote_verified.json')
    assert {k:v for k,v in local.items() if k!='at_utc'}=={k:v for k,v in remote.items() if k!='at_utc'}
    diagnosis=read(DATA/'local_sampling_diagnosis.json')
    assert diagnosis==read(DATA/'remote_sampling_diagnosis.json')
    assert local['passed'] and diagnosis['passed']
    assert local['selected_groups']==10 and local['selected_stages']==210
    verification=dict(passed=True,all_comparison_scientific_fields_identical=True,ignored_fields=['at_utc'],
        entire_sampling_diagnosis_identical=True,source_archive_sha256=SHA,all_15_original_groups_replayed=True,
        retained_pending_groups=48,statistical_flags_recomputed=2730,preliminary_check_flags_recomputed=2100,
        independent_comparison_scalar_checks=3854)
    (DATA/'cross_environment_verified.json').write_text(json.dumps(verification,indent=2))
    doc=fitz.open();records=[]
    for title,path in [('Sr / La 三训练种子与三初速度',FIG/'velocity_groups.pdf'),('采样失败的逐项分解',FIG/'sampling_diagnosis.pdf')]:
        with fitz.open(path) as src:
            first=len(doc);doc.insert_pdf(src);records.append(dict(title=title,path=path.relative_to(ROOT).as_posix(),first=first,pages=len(src),sha256=sha(path)))
    assert len(doc)==3
    doc.set_toc([[1,'SrMnO3：三训练种子与三初速度',1],[1,'LaMnO3：三训练种子与三初速度',2],[1,'温度、模态与采样失败分解',3]])
    doc.set_metadata(dict(title='AtomLens：Sr / La 三训练种子与采样诊断',author='AtomLens 项目',
        subject='210 个阶段；原始 63 组计划完整保留；未宣称物理平衡或独立 DFT 准确度。'))
    doc.save(PDF,garbage=4,deflate=True);doc.close();checks=[]
    with fitz.open(PDF) as doc:
        for part in records:
            with fitz.open(ROOT/part['path']) as src:
                for i,page in enumerate(src):
                    n=part['first']+i;a=doc[n];actual=a.get_pixmap(matrix=fitz.Matrix(1.2,1.2));original=page.get_pixmap(matrix=fitz.Matrix(1.2,1.2))
                    assert actual.samples==original.samples and a.get_text()==page.get_text()
                    for block in a.get_text('dict')['blocks']:
                        for line in block.get('lines',[]):
                            for span in line['spans']:assert (a.rect+(-1,-1,1,1)).contains(fitz.Rect(span['bbox']))
                    actual.save(FIG/f'pdf_page_{n+1}.png');checks.append(dict(page=n+1,text_and_pixels_identical=True,no_out_of_bounds_text=True))
    (FIG/'pdf_checks.json').write_text(json.dumps(dict(pdf_sha256=sha(PDF),pages=3,parts=records,page_checks=checks),indent=2))
    lines=['Sr / La：三个 E/F/S 训练种子与三组初速度，采样检查补充（3 页）',
        '证据截止 2026-11-19 15:16:24 JST。完整快照保留原计划 63 组：15 组完成、48 组待完成，上游审核 602/1092 个阶段。',
        '本图覆盖两种材料、每种两个冻结模型与三个 E/F/S 训练种子、初速度 37/73/109，共 210 个阶段。每阶段 5 ps，丢弃前 2 ps；320 原子。',
        '', '材料 | 模型 | 各初速度联合条件满足数 / 7 | 三速度共同满足数 / 7 | 各初速度 Q2 满足数 / 7 | Q2 共同满足数 / 7']
    for row in local['selected_summaries']:
        lines.append(' | '.join([row['system'],row['model'],'/'.join(map(str,row['joint_by_velocity_seed'])),str(row['all_three_joint_stages']),
            '/'.join(map(str,row['Q2_by_velocity_seed'])),str(row['all_three_Q2_stages'])]))
    lines += ['', '新增 Sr 种子 43 的联合条件仅在初速度 73 的降温 900 K 一段满足，其余两个初速度均为 0/7；三速度没有共同满足的阶段。',
        '三个 E/F/S 训练种子在 Sr 的三速度共同满足数均为 0/7；La 对应为 2/7、3/7、4/7。不能把这解释为物理准确度或训练效果排名。',
        '', '第 3 页区分两种未通过情况：统计可用但原有效样本/分块条件不满足，以及模态统计不可用。',
        '全部 210 段温度均值在目标 ±5% 内，但六个 M/R 模态同时满足条件的阶段为 Sr 6/105、La 66/105。',
        'Sr：68 段统计可用但未通过，31 段存在统计不可用；La：11 段统计可用但未通过，28 段存在统计不可用。',
        '六模态通过不等于原联合条件通过：加入其他预检查后，联合满足数为 Sr 4/105、La 65/105。Q2 继续单列，不包含在上述联合条件中。',
        '', '核验范围',
        '两端重放全部十五个完成组，共 280 个不同阶段、3854 项比较算术。新诊断从已审查统计量重算 2730 个观测量标记和 2100 个预检查标记，两端输出完全一致。16 项新失败路径检查在两端通过。',
        '没有重估自相关或重新执行轨迹。轨迹原始数据仍位于既有分周期归档，本快照主要保存汇总及来源索引。',
        '同一模型跨初速度的权重、起始结构相同；不同模型起始结构不同。阶段先后相连，模型共享结构，计数不代表独立材料样本。',
        '统计不可用保留原几何有效性掩码，不能据此宣称结构失稳、相变或计算崩溃。所有时长、尺寸及其他模型比较继续保留。',
        '', '阅读与复核',
        '第 1–2 页看跨初速度的温度阶段，第 3 页看具体观测量与未通过类别。可作为现有 30 页研究报告的单独补充。',
        '在项目根目录运行 experimental/dynamics/verify_npt_progress.py 与 experimental/dynamics/diag_npt_sample.py；参数和来源 SHA 见 invocation.json 及验证文件。输出使用新文件名以保留既有结果。',
        '图表脚本在 Windows 使用 Microsoft YaHei；替换字体可在其他系统重建。包内 manifest 与内嵌归档可逐一校验。']
    (DATA/'两材料三训练种子与采样诊断.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(pages=3,pdf_sha256=sha(PDF),all_scientific_fields_match=True)))


def bundle():
    qa=read(FIG/'visual_qa.json');assert qa['passed'] and qa['pdf_sha256']==sha(PDF)
    regression=ROOT/'artifacts/physical-study-20261117/npt_progress_snapshot_20261119_la_efs_three_seeds.zip'
    assert sha(regression)=='5625e836c7e501fe755488e8571afe37efffb6bc75a943c34c5ff577aac67596'
    files=[ARCHIVE,regression]+[ROOT/'experimental/.original'/n for n in SOURCES]
    files += [ROOT/'artifacts/training-check'/n for n in ['audit_npt_geometry403_20261118.py','analyze_npt_heating_cooling.py']]
    files += [p for p in DATA.iterdir() if p.is_file() and p.suffix!='.zip' and p.name not in ['delivery_receipt.json','remote_verified_delivery.json']]
    files += [p for p in FIG.iterdir() if p.is_file()]
    result=package(DATA/'AtomLens_Sr_La_three_training_seeds_evidence_20261119.zip',files)
    (DATA/'delivery_receipt.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(package_sha256=result['package_sha256'],package_bytes=result['package_bytes'],
        archives=len(result['recursively_verified_archives']),verified_members=result['total_verified_archive_members'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',action='store_true');a=p.parse_args();bundle() if a.package else build()
