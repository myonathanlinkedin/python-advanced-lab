"""
Unit‑test suite for the spiking neural network implementation.
The tests verify deterministic dynamics, refractory handling,
synaptic delay, and overall network execution.
"""

import unittest
from typing import List
from core import LIFNeuron, Synapse, SpikingNetwork


class TestLIFNeuron(unittest.TestCase):
    def test_basic_spiking(self):
        """Neuron should fire regularly with sufficient constant current."""
        neuron = LIFNeuron(v_rest=-65.0, v_reset=-65.0,
                           v_thresh=-55.0, r_m=10.0, c_m=0.1,
                           refractory=2.0)
        dt = 0.1
        i_const = 2.0  # nA, enough to cross threshold quickly
        spikes: List[float] = []
        t = 0.0
        while t < 30.0:
            if neuron.step(dt, i_const, t):
                spikes.append(t)
            t += dt
        # Expect spikes roughly every (refractory + charging time)
        self.assertGreaterEqual(len(spikes), 5)
        # Verify inter‑spike intervals respect refractory period
        for prev, cur in zip(spikes, spikes[1:]):
            self.assertGreaterEqual(cur - prev, neuron.refractory - 1e-9)

    def test_refractory_block(self):
        """During refractory the membrane potential stays at reset."""
        neuron = LIFNeuron(v_rest=-70.0, v_reset=-70.0,
                           v_thresh=-60.0, r_m=5.0, c_m=0.2,
                           refractory=5.0)
        dt = 0.5
        # Provide a huge current to guarantee a spike at t=0
        neuron.step(dt, 10.0, 0.0)
        self.assertTrue(neuron.is_refractory(1.0))
        # During refractory, voltage must equal reset
        neuron.step(dt, 0.0, 2.0)
        self.assertAlmostEqual(neuron.v, neuron.v_reset)

    def test_invalid_dt(self):
        neuron = LIFNeuron()
        with self.assertRaises(ValueError):
            neuron.step(0.0, 0.0, 0.0)


class TestSynapse(unittest.TestCase):
    def test_delay_propagation(self):
        pre = LIFNeuron(v_thresh=-55.0)
        post = LIFNeuron(v_thresh=-55.0)
        syn = Synapse(pre=pre, post=post, weight=5.0, delay=2.0)

        # Simulate a spike at t=0
        syn.schedule_spike(0.0)
        # No current before delay
        self.assertEqual(syn.retrieve_current(1.0), 0.0)
        # Current appears exactly at delay
        self.assertEqual(syn.retrieve_current(2.0), 5.0)
        # Subsequent calls return zero
        self.assertEqual(syn.retrieve_current(2.0), 0.0)


class TestSpikingNetwork(unittest.TestCase):
    def test_two_neuron_chain(self):
        """A simple chain: neuron A spikes -> after delay excites neuron B."""
        net = SpikingNetwork()
        a = LIFNeuron(v_thresh=-55.0, r_m=10.0, c_m=0.1, refractory=1.0)
        b = LIFNeuron(v_thresh=-55.0, r_m=10.0, c_m=0.1, refractory=1.0)
        net.add_neuron(a)
        net.add_neuron(b)

        syn = Synapse(pre=a, post=b, weight=4.0, delay=1.0)
        net.add_synapse(syn)

        # External current only to neuron A, enough to fire once at t≈0
        def ext(idx: int, t: float) -> float:
            return 3.0 if idx == 0 and t < 0.5 else 0.0

        spikes = net.run(duration=10.0, dt=0.1, external_input=ext)

        # Neuron A should have at least one spike
        self.assertTrue(len(spikes[0]) >= 1)
        # Neuron B should spike after the synaptic delay
        self.assertTrue(len(spikes[1]) >= 1)
        self.assertAlmostEqual(spikes[1][0] - spikes[0][0], syn.delay, places=1)

    def test_invalid_synapse(self):
        net = SpikingNetwork()
        n = LIFNeuron()
        with self.assertRaises(ValueError):
            net.add_synapse(Synapse(pre=n, post=n))

    def test_zero_duration(self):
        net = SpikingNetwork()
        net.add_neuron(LIFNeuron())
        with self.assertRaises(ValueError):
            net.run(duration=0.0, dt=0.1)

    def test_negative_dt(self):
        net = SpikingNetwork()
        net.add_neuron(LIFNeuron())
        with self.assertRaises(ValueError):
            net.run(duration=10.0, dt=-0.1)


if __name__ == '__main__':
    unittest.main()
