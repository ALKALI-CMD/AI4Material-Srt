"""Plot only the completed ten-output, independently audited Sr force column.

Requires the SHA-256 of the completed audit archive. Incomplete or inconsistent
data stops before an output directory is created. Failed parity comparisons
remain visible; no new acceptance threshold is introduced for curvatures.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import itertools
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUDIT = "results/qe_force_column_full_audit_20261119"
PANEL = "results/qe_force_column_diagnostic_20261118"
DEVICES = ("CPU", "GPU")
STEPS = (0.01, 0.005)


def load_verified(archive, digest):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("Archive digest does not match the completion receipt")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        manifest = json.loads(z.read("manifest.json"))
        assert len(names) == len(set(names)) and z.testzip() is None
        assert set(names) == set(manifest) | {"manifest.json"}
        for name, expected in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected, name
        result = json.loads(z.read(AUDIT + "/completed.json"))
        protocol = json.loads(z.read(PANEL + "/protocol.json"))
        assert result["protocol_sha256"] == hashlib.sha256(z.read(AUDIT + "/protocol.json")).hexdigest()
        assert result["audit_completed"] and result["all_outputs_independently_decoded"]
        assert result["expected_outputs"] == result["independently_decoded_outputs"] == 10
        assert not result["failures"] and result["original_collector_reductions_match"]
        assert protocol["unchanged_absolute_EFS_and_moment_limit"] == 1e-7
        assert protocol["conv_thr_Ry"] == 1e-18
        assert protocol["displaced_atom_zero_based"] == 2 and protocol["cartesian_axis_zero_based"] == 0
        expected = {d + "_zero" for d in DEVICES} | {
            f"{d}_h{h:.3f}_{s}" for d, h, s in itertools.product(DEVICES, STEPS, ("plus", "minus"))}
        assert set(result["audits"]) == expected
        for value in result["audits"].values():
            pred = value["prediction"]
            assert np.asarray(pred["forces_eV_per_A"]).shape == (10, 3)
            assert np.asarray(pred["stress_tension_positive_GPa"]).shape == (3, 3)
            for array in pred.values():
                assert np.isfinite(array).all()
        for device, h in itertools.product(DEVICES, STEPS):
            a, b = [result["audits"][f"{device}_h{h:.3f}_{s}"]["prediction"] for s in ("plus", "minus")]
            zero = result["audits"][device + "_zero"]["prediction"]
            rebuilt = -(np.asarray(a["forces_eV_per_A"]) - b["forces_eV_per_A"]) / (2 * h)
            column = result["columns"][f"{device}_{h}"]
            np.testing.assert_array_equal(rebuilt, column["force_constant_column_eV_per_A2"])
            energy = (a["energy_total_eV"] - 2 * zero["energy_total_eV"] + b["energy_total_eV"]) / h**2
            assert energy == column["diagonal_energy_curvature_eV_per_A2"]
            assert rebuilt[2, 0] == column["diagonal_force_curvature_eV_per_A2"]
        comparisons = [dict(left="CPU_zero", right="GPU_zero", **result["zero_reference_comparison"])] + result["comparisons"]
        assert len(comparisons) == 5
        suffixes = ["zero"] + [f"h{h:.3f}_{s}" for h, s in itertools.product(STEPS, ("plus", "minus"))]
        assert [(r["left"], r["right"]) for r in comparisons] == [("CPU_" + s, "GPU_" + s) for s in suffixes]
        for row in comparisons:
            a, b = [result["audits"][row[k]]["prediction"] for k in ("left", "right")]
            differences = {k: float(np.max(abs(np.asarray(a[k]) - b[k]))) for k in a}
            assert differences == row["differences"]
            assert row["passed"] == all(v <= 1e-7 for v in differences.values())
    return result, comparisons, dict(archive_sha256=digest, archive_members=len(names),
                                   audit_protocol_sha256=result["protocol_sha256"])


def make_plot(result, comparisons, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8), layout="constrained")
    x = np.arange(30)
    colors = {"CPU": "#315d80", "GPU": "#ba6b3f"}
    for device, h in itertools.product(DEVICES, STEPS):
        col = result["columns"][f"{device}_{h}"]
        axes[0, 0].plot(x, np.asarray(col["force_constant_column_eV_per_A2"]).ravel(),
                        label=f"{device}, h={h:g} Å", color=colors[device],
                        ls="-" if h == 0.01 else "--", lw=1.3, alpha=0.8)
    axes[0, 0].set(title="a  One full force-constant column", xlabel="Force component index (atom-major xyz)",
                   ylabel=r"$\Phi_{i\alpha,2x}$ (eV / Å$^2$)")
    axes[0, 0].axhline(0, color="0.65", lw=0.6)
    axes[0, 0].legend(fontsize=8, ncol=2)
    axes[0, 0].set_xticks([0, 6, 12, 18, 24, 29])

    for index, h in enumerate(STEPS):
        cpu, gpu = [np.asarray(result["columns"][f"{d}_{h}"]["force_constant_column_eV_per_A2"]).ravel() for d in DEVICES]
        axes[0, 1].bar(x + (index - 0.5) * 0.4, abs(cpu - gpu), width=0.4,
                       color=["#315d80", "#ba6b3f"][index], label=f"h={h:g} Å")
    axes[0, 1].set(title="b  Component-wise CPU/GPU difference", xlabel="Force component index (atom-major xyz)",
                   ylabel=r"$|\Delta\Phi|$ (eV / Å$^2$)")
    axes[0, 1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].set_xticks([0, 6, 12, 18, 24, 29])

    hs = sorted(STEPS)
    for device in DEVICES:
        for key, label, marker in [("diagonal_force_curvature_eV_per_A2", "force", "o"),
                                    ("diagonal_energy_curvature_eV_per_A2", "energy", "s")]:
            y = [result["columns"][f"{device}_{h}"][key] for h in hs]
            axes[1, 0].plot(hs, y, marker=marker, label=f"{device}: {label}",
                            color=colors[device], ls="-" if label == "force" else "--")
    axes[1, 0].set(title="c  Curvature along the displaced O coordinate", xlabel="Central-difference step h (Å)",
                   ylabel=r"Curvature (eV / Å$^2$)")
    axes[1, 0].set_xticks(hs)
    axes[1, 0].ticklabel_format(axis="y", useOffset=False)
    axes[1, 0].legend(fontsize=8, ncol=2)

    fields = ["energy_total_eV", "forces_eV_per_A", "stress_tension_positive_GPa"]
    ratios = np.array([[r["differences"][f] / 1e-7 for f in fields] for r in comparisons])
    logs = np.log10(np.maximum(ratios, 1e-8))
    bound = max(1.0, float(abs(logs).max()))
    axes[1, 1].imshow(logs, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), aspect="auto")
    for i in range(5):
        for j in range(3):
            axes[1, 1].text(j, i, f"{ratios[i,j]:.3g}", ha="center", va="center",
                            color="white" if abs(logs[i,j]) > bound * 0.65 else "black")
    axes[1, 1].set(title="d  Original E/F/S parity: difference / limit",
                   xticks=np.arange(3), xticklabels=["Energy (eV)", "Force (eV/Å)", "Stress (GPa)"],
                   yticks=np.arange(5), yticklabels=["zero", "+0.010 Å", "-0.010 Å", "+0.005 Å", "-0.005 Å"])
    axes[1, 1].set_xlabel("Blue: ratio ≤ 1; red: ratio > 1. Original limit: 1e-7 in each unit.", fontsize=8)
    fig.suptitle("SrMnO$_3$: CPU/GPU finite-difference diagnostic", fontsize=15)
    fig.supxlabel("Ten-atom nonstationary fixture; O atom 2, x displacement; eight new SCFs + two zero references.\n"
                  "A single numerical column is not a full Hessian, converged DFT phonon spectrum or production approval.", fontsize=9)
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    fig.savefig(out / "force_column_diagnostic.pdf")
    fig.savefig(out / "force_column_diagnostic.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "report/output/figures/qe_force_column_20261119")
    args = parser.parse_args()
    result, comparisons, provenance = load_verified(args.archive, args.sha256)
    args.output.mkdir(parents=True, exist_ok=False)
    make_plot(result, comparisons, args.output)
    summary = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **provenance,
                   completed_audit_utc=result["at_utc"], independently_decoded_outputs=10,
                   comparisons=comparisons, columns=result["columns"],
                   cross_device_bounds=result["cross_device_bounds"], displacement_refinement=result["displacement_refinement"],
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   scope="Full registered single-column numerical diagnostic. All five E/F/S pairs shown. No new curvature acceptance rule, full-Hessian claim, independent physical agreement or production approval.")
    (args.output / "plotted_data.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    rows = ["SrMnO3：完整单列力常数的 CPU/GPU 数值诊断", "",
            "范围：十原子、非平衡测试胞；只位移编号 2（从零计数）的 O 原子的 x 坐标。",
            "两档步长 0.010/0.005 Å、正负位移、两种设备，共八次新 SCF，另复用两份零位移参照。",
            "十份输出全部经过独立核验后才生成本图；五项配对中的失败保留。",
            "A：全部 30 个力分量组成的一列力常数。曲线重合不等于逐分量完全相同。",
            "B：两设备力常数列之差；这里没有新设曲率验收阈值。",
            "C：同一 O-x 方向的能量和力曲率，展示两档步长的变化；两点不足以证明渐近收敛。",
            "D：五个结构对照的能量/力/应力差除以原限值，数值大于 1 即该项未通过。",
            "单个力常数列不是完整 Hessian，不是收敛的 DFT 声子谱，也不批准正式计算的运行方式。", "",
            "原始比较（总能量 eV；力 eV/Å；应力 GPa；各项原绝对限值均为 1e-7）："]
    for row in comparisons:
        v = row["differences"]
        rows.append(f"{row['left']} / {row['right']}: E={v['energy_total_eV']:.12g}, F={v['forces_eV_per_A']:.12g}, S={v['stress_tension_positive_GPa']:.12g}; "
                    + ("通过" if row["passed"] else "未通过"))
    rows += ["", "图中数值和全部磁矩比较保存在 plotted_data.json；原始输出、完整核验结果及成员哈希在来源归档中。",
             "来源归档：" + str(args.archive.resolve()), "来源 SHA-256：" + args.sha256,
             "使用 experimental/phonons/plot_qe_force_column.py，并传入归档路径、--sha256 和一个尚不存在的 --output 目录即可重建。"]
    (args.output / "图表说明.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.iterdir() if p.is_file()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(args.output), source=provenance, figures=2)))


if __name__ == "__main__":
    main()
