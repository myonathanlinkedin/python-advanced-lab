from __future__ import annotations

from typing import List, Dict, Tuple

from .types import NeuronParams, Synapse
from .engine import SpikingNetwork


def test_single_neuron_firing() -> None:
    """
    Verify that a solitary neuron integrates external input and fires once
    when its membrane potential crosses the threshold, respecting the refractory
    period.
    """
    params = NeuronParams(tau=10.0, threshold=1.0, reset=0.0, refractory=2.0)
    net = SpikingNetwork([params], [], dt=1.0)

    # External input schedule: inject weight 0.5 at t=0,1,2
    external: Dict[float, Dict[int, float]] = {
        0.0: {0: 0.5},
        1.0: {0: 0.5},
        2.0: {0: 0.5},
        3.0: {0: 0.5},  # extra input after expected spike
    }

    spikes = net.run(duration=5.0, external_schedule=external)

    # Expected: first spike at t=2 (after three inputs, potential = 1.5 > 1)
    # Refractory of 2 ms prevents another spike at t=3 despite extra input.
    assert spikes == [(2.0, 0)], f"Unexpected spike pattern: {spikes}"


def test_two_neuron_propagation() -> None:
    """
    Verify that a spike from neuron 0 propagates to neuron 1 via a synapse
    with weight sufficient to cause firing after the prescribed delay.
    """
    p0 = NeuronParams(tau=10.0, threshold=1.0, reset=0.0, refractory=1.0)
    p1 = NeuronParams(tau=10.0, threshold=0.8, reset=0.0, refractory=1.0)
    syn = Synapse(pre_idx=0, post_idx=1, weight=1.0, delay=1.0)  # 1 ms delay
    net = SpikingNetwork([p0, p1], [syn], dt=1.0)

    # External input forces neuron 0 to fire at t=0
    external: Dict[float, Dict[int, float]] = {
        0.0: {0: 1.2},  # enough to cross threshold immediately
    }

    spikes = net.run(duration=3.0, external_schedule=external)

    # Expected: neuron 0 spikes at t=0, neuron 1 receives weight at t=1 and spikes.
    assert spikes == [(0.0, 0), (1.0, 1)], f"Propagation failed: {spikes}"


def test_inhibitory_synapse() -> None:
    """
    Verify that a negative-weight synapse reduces the postsynaptic potential,
    potentially preventing a spike.
    """
    p0 = NeuronParams(tau=10.0, threshold=1.0, reset=0.0, refractory=1.0)
    p1 = NeuronParams(tau=10.0, threshold=0.5, reset=0.0, refractory=1.0)
    inhibitory = Synapse(pre_idx=0, post_idx=1, weight=-0.6, delay=1.0)
    net = SpikingNetwork([p0, p1], [inhibitory], dt=1.0)

    # Neuron 0 fires at t=0, delivering -0.6 to neuron 1 at t=1.
    external: Dict[float, Dict[int, float]] = {
        0.0: {0: 1.2},  # neuron 0 spikes
        1.0: {1: 0.7},  # excitatory input that alone would cause a spike
    }

    spikes = net.run(duration=3.0, external_schedule=external)

    # Without inhibition, neuron 1 would fire at t=1.
    # Inhibition arrives simultaneously, net input = 0.7 - 0.6 = 0.1 < threshold.
    # Hence neuron 1 should not fire.
    assert spikes == [(0.0, 0)], f"Inhibitory test failed: {spikes}"


def test_refractory_behavior() -> None:
    """
    Ensure that a neuron cannot fire again within its refractory window,
    even if the membrane potential exceeds the threshold.
    """
    p = NeuronParams(tau=5.0, threshold=1.0, reset=0.0, refractory=3.0)
    net = SpikingNetwork([p], [], dt=1.0)

    external: Dict[float, Dict[int, float]] = {
        0.0: {0: 1.2},  # first spike
        1.0: {0: 1.2},  # would cause second spike if not refractory
        4.0: {0: 1.2},  # after refractory, should fire again
    }

    spikes = net.run(duration=6.0, external_schedule=external)

    # Expected spikes at t=0 and t=4
    assert spikes == [(0.0, 0), (4.0, 0)], f"Refractory test failed: {spikes}"


def demo_simulation() -> None:
    """
    Run a small network (3 neurons) demonstrating excitatory chain propagation.
    """
    params = [
        NeuronParams(tau=10.0, threshold=1.0, reset=0.0, refractory=1.0),  # neuron 0
        NeuronParams(tau=10.0, threshold=0.9, reset=0.0, refractory=1.0),  # neuron 1
        NeuronParams(tau=10.0, threshold=0.8, reset=0.0, refractory=1.0),  # neuron 2
    ]
    synapses = [
        Synapse(pre_idx=0, post_idx=1, weight=1.0, delay=1.0),
        Synapse(pre_idx=1, post_idx=2, weight=1.0, delay=1.0),
    ]
    net = SpikingNetwork(params, synapses, dt=1.0)

    external = {0.0: {0: 1.5}}  # kick-start neuron 0

    spikes = net.run(duration=5.0, external_schedule=external)

    print("Demo spike log (time, neuron):")
    for t, n in spikes:
        print(f"{t:.1f} ms -> neuron {n}")


if __name__ == "__main__":
    # Run unit tests
    test_single_neuron_firing()
    test_two_neuron_propagation()
    test_inhibitory_synapse()
    test_refractory_behavior()
    print("All unit tests passed.")

    # Run demonstration
    demo_simulation()
