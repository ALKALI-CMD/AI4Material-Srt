import unittest
import torch
from ase import units
from atomlens.training.data_loss import multitask_loss


class TrainingLossChecks(unittest.TestCase):
    def inputs(self):
        prediction = dict(energy=torch.tensor([-20.],requires_grad=True),
            forces=torch.zeros((5,3),requires_grad=True),
            stress=torch.full((1,3,3),2.*units.GPa,requires_grad=True),
            magnetic_moment_magnitude=torch.ones(5,requires_grad=True))
        target = dict(n_atoms=5,energy_per_atom=torch.tensor(-4.),forces=torch.zeros((5,3)),
            stress=torch.full((3,3),2.),magnetic=torch.full((5,),float('nan')),
            magnetic_mask=torch.zeros(5,dtype=torch.bool))
        scales = dict.fromkeys(['energy','forces','stress','magnetic'],1.)
        return prediction,target,scales

    def test_per_atom_energy_and_stress_conversion(self):
        p,t,s = self.inputs()
        loss,mse = multitask_loss(p,t,s,s)
        self.assertAlmostEqual(float(loss),0.,places=10)
        loss.backward()
        self.assertTrue(torch.isfinite(p['energy'].grad).all())
        self.assertTrue(torch.isfinite(p['magnetic_moment_magnitude'].grad).all())
        self.assertEqual(float(p['magnetic_moment_magnitude'].grad.abs().sum()),0.)

    def test_masked_magnetic_and_explicit_weight(self):
        p,t,s = self.inputs()
        t['magnetic_mask'][0] = True
        t['magnetic'][0] = 3.
        weights = dict(s,magnetic=.25)
        loss,mse = multitask_loss(p,t,s,weights)
        self.assertAlmostEqual(float(loss),1.)
        loss.backward()
        self.assertAlmostEqual(float(p['magnetic_moment_magnitude'].grad[0]),-1.)

    def test_missing_stress_and_invalid_scales(self):
        p,t,s = self.inputs()
        t['stress'] = None
        p['stress'] = None
        loss,_ = multitask_loss(p,t,s,s)
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            multitask_loss(p,t,dict(s,energy=0.),s)


if __name__ == '__main__':
    unittest.main()
