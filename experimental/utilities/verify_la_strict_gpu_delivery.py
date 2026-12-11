"""Replay the five archived La outputs locally without importing job launchers.

This checks the complete registered comparison, including known CPU failures.
It reads XML directly and uses the registered CODATA 2006 reporting convention.
No calculation is launched and no original receipt is modified.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import itertools
import json
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from ase.units import create_units

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = {
    "qe_la_strict_GPU_registration_20261119.zip": "c595a190180b1005c4ae2a7c5669ac5eaf5f00bf54d10dc6cbca1e4541910d62",
    "qe_la_strict_GPU_completed_20261119.zip": "cb08b58828a6b46c9099a620b0791ea33affd9a716dc16ce4e1061ddedbde1c0",
}
BASE = "results/qe_la_strict_gpu_20261119"
DEST = ROOT / "releases/numerical_runtime_20261118"
UNITS = create_units("2006")
QE_GEOMETRY_BOHR_A = 0.529177210903
KEYS = ["CPU_native_low", "CPU_native_repeat", "CPU_FFTW_low", "GPU_0", "GPU_1"]


def main():
    blobs, archives = {}, []
    for name, digest in ARCHIVES.items():
        path = ROOT / "artifacts/physical-study-20261117" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            assert len(names) == len(set(names)) and z.testzip() is None
            manifest = json.loads(z.read("manifest.json"))
            assert set(names) == set(manifest) | {"manifest.json"}
            for member, expected in manifest.items():
                data = z.read(member)
                assert hashlib.sha256(data).hexdigest() == expected, member
                if member in blobs:
                    assert blobs[member] == data, member
                blobs[member] = data
            archives.append(dict(path=str(path.relative_to(ROOT)), sha256=digest,
                                 files=len(names), bytes=path.stat().st_size))

    read = lambda name: json.loads(blobs[name])
    protocol = read(BASE + "/protocol.json")
    completed = read(BASE + "/completed.json")
    assert hashlib.sha256(blobs[BASE + "/protocol.json"]).hexdigest() == completed["protocol_sha256"]
    assert protocol["absolute_limit"] == 1e-7
    assert completed["panel_completed"] and not completed["failures"]
    assert completed["validated_new_GPU_cases"] == 2
    specs = dict(protocol["references"])
    for case in protocol["cases"]:
        specs[case["name"]] = dict(folder=case["folder"], receipt=case["folder"] + "/completed.json")
        assert hashlib.sha256(blobs[case["folder"] + "/input.in"]).hexdigest() == case["input_sha256"]
    assert set(specs) == set(KEYS)
    values, solver, normalized, geometries = {}, {}, [], []
    checked_artifacts = 0
    for name in KEYS:
        spec = specs[name]
        folder = spec["folder"]
        receipt = read(spec["receipt"])
        assert receipt["exit_code"] == 0 and receipt["passed_decode"]
        for member, expected in receipt["artifacts_sha256"].items():
            full = folder + "/" + member
            if full in blobs:
                assert hashlib.sha256(blobs[full]).hexdigest() == expected
                checked_artifacts += 1
        inp = blobs[folder + "/input.in"].decode()
        normalized.append(re.sub(r"(?m)^(\s*outdir\s*=\s*)'[^']+'", r"\1'OUTDIR'", inp))
        raw = blobs[folder + "/pw.out"].decode()
        assert "JOB DONE." in raw and "Error in routine" not in raw
        assert ("GPU acceleration is ACTIVE." in raw) == name.startswith("GPU")
        assert re.findall(r"Starting wfcs are\s+(\d+)\s+([^\n]+)", raw) == [("114", "atomic wfcs")]
        tree = ET.fromstring(blobs[folder + "/scratch/reference.save/data-file-schema.xml"])
        assert tree.attrib["Units"] == "Hartree atomic units"
        out = tree.find("output")
        structure = out.find("atomic_structure")
        assert int(structure.attrib["nat"]) == 10
        positions = [(a.attrib["name"], np.fromstring(a.text, sep=" ")) for a in structure.find("atomic_positions")]
        cell = np.array([np.fromstring(a.text, sep=" ") for a in structure.find("cell")])
        geometries.append((positions, cell))
        conv = out.find("convergence_info/scf_conv")
        assert conv.findtext("convergence_achieved").strip() == "true"
        residual = 2 * float(conv.findtext("scf_error"))
        assert 0 <= residual <= 1e-18
        forces = np.fromstring(out.findtext("forces"), sep=" ").reshape(10, 3)
        stress = np.fromstring(out.findtext("stress"), sep=" ").reshape(3, 3)
        pred = dict(energy_total_eV=float(out.findtext("total_energy/etot")) * UNITS.Hartree,
                    forces_eV_per_A=(forces * UNITS.Hartree / UNITS.Bohr).tolist(),
                    stress_tension_positive_GPa=(-stress * UNITS.Hartree / UNITS.Bohr**3 / UNITS.GPa).tolist())
        # Read the final occupation block, retaining the printed precision.
        block = raw[raw.rindex("HUBBARD OCCUPATIONS"):]
        moments = {}
        for line in block.splitlines():
            if "Tr[ns(" not in line:
                continue
            index = int(re.search(r"Tr\[ns\(\s*(\d+)\)", line).group(1)) - 1
            up, down, total = map(float, line.split("=")[1].split())
            assert abs(up + down - total) <= 3e-5 and index not in moments
            moments[index] = up - down
        assert set(moments) == {1, 6} and moments[1] * moments[6] < 0
        pred["hubbard_3d_moment_muB"] = [moments[1], moments[6]]
        pred["total_magnetization_muB"] = float(re.findall(r"^\s*total magnetization\s*=\s*([-+\d.Ee]+)", raw, re.M)[-1])
        expected = dict(receipt["decoded"]["prediction"])
        if not name.startswith("GPU"):
            expected.update({k: receipt["decoded"]["magnetic_audit"][k] for k in ["hubbard_3d_moment_muB", "total_magnetization_muB"]})
        for key, value in pred.items():
            assert np.isfinite(value).all()
            np.testing.assert_array_equal(value, expected[key])
        values[name] = pred
        solver[name] = dict(iterations=int(conv.findtext("n_scf_steps")), scf_error_Ry=residual,
                            eigenvalue_warning_messages=raw.count("eigenvalues not converged"))
    assert len(set(normalized)) == 1
    geometry_differences = []
    for positions, cell in geometries[1:]:
        assert [x[0] for x in positions] == [x[0] for x in geometries[0][0]]
        delta_positions = (np.array([x[1] for x in positions]) - np.array([x[1] for x in geometries[0][0]])) * QE_GEOMETRY_BOHR_A
        delta_cell = (cell - geometries[0][1]) * QE_GEOMETRY_BOHR_A
        # qe_relaxed_references.decode_reference already registers 1e-8 A
        # for fixed SCF geometry. Cross-compiler XML decimals are not bitwise
        # equal; this geometry check does not alter the 1e-7 E/F/S criteria.
        np.testing.assert_allclose(delta_positions, 0, rtol=0, atol=1e-8)
        np.testing.assert_allclose(delta_cell, 0, rtol=0, atol=1e-8)
        geometry_differences.append(dict(max_positions_A=float(abs(delta_positions).max()),
                                        max_cell_A=float(abs(delta_cell).max())))
    comparisons = []
    for left, right in itertools.combinations(KEYS, 2):
        diff = {k: float(np.max(abs(np.asarray(v) - values[right][k]))) for k, v in values[left].items()}
        failures = [k for k, v in diff.items() if v > protocol["absolute_limit"]]
        comparisons.append(dict(left=left, right=right, available=True, differences=diff,
                                passed=not failures, failed_components=failures))
    assert [(x["left"], x["right"]) for x in comparisons] == [(x["left"], x["right"]) for x in protocol["comparisons"]]
    assert comparisons == completed["comparisons"]
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  archives=archives, unique_archived_members=len(blobs),
                  case_artifact_hashes_checked=checked_artifacts,
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  protocol_sha256=completed["protocol_sha256"], all_five_raw_outputs_replayed=True,
                  normalized_inputs_exactly_equal=True, geometry_within_original_1e8_A=True,
                  geometry_differences_from_first_CPU=geometry_differences, solver=solver,
                  comparisons=comparisons, comparison_counts=dict(passed=sum(x["passed"] for x in comparisons),
                  failed=sum(not x["passed"] for x in comparisons), unavailable=0),
                  scope="Local replay of the five archived La10 outputs and all ten original comparisons. Same physical fixture; not five independent structures. Magnetic moments retain QE printed precision. Numerical repeatability is not accuracy against exact DFT or production approval.")
    DEST.mkdir(exist_ok=True)
    (DEST / "la_strict_GPU_completed.json").write_bytes(blobs[BASE + "/completed.json"])
    (DEST / "la_strict_GPU_completed_verified.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(archives=archives, comparison_counts=result["comparison_counts"], solver=solver), indent=2))


if __name__ == "__main__":
    main()
