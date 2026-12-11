import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import unittest
import numpy as np
from external_attribution_panel import volume_quantiles, align_scores


class ExternalPanelTests(unittest.TestCase):
    def test_panel_selection_is_independent_of_target_values_and_input_order(self):
        rows = [dict(frame_id=f'frame{i:02d}', volume_per_atom_A3=10. + i / 10., raw_energy_total_eV=float(i)) for i in range(11)]
        original = [r['frame_id'] for r in volume_quantiles(rows, 6)]
        self.assertEqual(original, ['frame00', 'frame02', 'frame04', 'frame06', 'frame08', 'frame10'])
        changed = copy.deepcopy(rows)
        for r in changed: r.update(raw_energy_total_eV=-999999., forces_eV_per_A=[[1e10, -1e10, 0.]], model_error=1e20)
        changed.reverse()
        self.assertEqual([r['frame_id'] for r in volume_quantiles(changed, 6)], original)
        self.assertEqual(volume_quantiles(rows, 1, median_only=True)[0]['frame_id'], 'frame05')

    def test_invalid_volume_and_repeated_source_identity_are_rejected(self):
        with self.assertRaises(ValueError): volume_quantiles([dict(frame_id='a', volume_per_atom_A3=float('nan'))], 1)
        with self.assertRaises(ValueError): volume_quantiles([dict(frame_id='a', volume_per_atom_A3=10.)] * 2, 2)
        with self.assertRaises(ValueError): volume_quantiles([], 1)

    def test_permutation_alignment_preserves_periodic_direction_and_self_images(self):
        reference = [(0, 1, (1, 0, 0)), (1, 2, (0, -1, 0)), (2, 2, (0, 0, 1))]
        # New atoms are old [2,0,1]. The second physical pair reverses its
        # endpoint order, so its periodic image must reverse as well.
        changed = [(0, 0, (0, 0, 1)), (0, 2, (0, 1, 0)), (1, 2, (1, 0, 0))]
        np.testing.assert_array_equal(align_scores(reference, changed, [30., 20., 10.], [2, 0, 1]), [10., 20., 30.])
        bad = copy.deepcopy(changed); bad[1] = (0, 2, (0, -1, 0))
        with self.assertRaises(ValueError): align_scores(reference, bad, [30., 20., 10.], [2, 0, 1])

    def test_changed_graph_missing_pairs_and_unpaired_scores_are_rejected(self):
        reference = [(0, 1, (0, 0, 0)), (0, 1, (1, 0, 0))]
        with self.assertRaises(ValueError): align_scores(reference, reference[:1], [1.])
        with self.assertRaises(ValueError): align_scores(reference, reference, [1., 2., 3.])
        with self.assertRaises(ValueError): align_scores(reference, [reference[0], reference[0]], [1., 2.])


if __name__ == '__main__': unittest.main()
