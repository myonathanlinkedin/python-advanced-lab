from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple


@dataclass(frozen=True, slots=True)
class NeuronParams:
    """
    Fixed parameters for a leaky integrate-and-fire neuron.

    Attributes
    ----------
    tau : float
        Membrane time constant (ms). Determines the rate of exponential decay.
    threshold : float
        Membrane potential at which the neuron emits a spike.
    reset : float
        Potential to which the membrane is set after a spike.
    refractory : float
        Minimum time (ms) after a spike during which the neuron cannot fire.
    """
    tau: float
    threshold: float
    reset: float
    refractory: float


@dataclass(slots=True)
class NeuronState:
    """
    Dynamic state of a neuron during simulation.

    Attributes
    ----------
    potential : float
        Current membrane potential.
    last_spike_time : float
        Simulation time of the most recent spike; -inf if never spiked.
    """
    potential: float = 0.0
    last_spike_time: float = float("-inf")


@dataclass(frozen=True, slots=True)
class Synapse:
    """
    Directed connection between two neurons.

    Attributes
    ----------
    pre_idx : int
        Index of the presynaptic neuron.
    post_idx : int
        Index of the postsynaptic neuron.
    weight : float
        Amplitude added to the postsynaptic potential when a spike arrives.
    delay : float
        Transmission delay (ms) between pre- and post-synaptic spikes.
    """
    pre_idx: int
    post_idx: int
    weight: float
    delay: float


# Types used by the engine
SpikeQueue = Dict[float, List[Tuple[int, float]]]  # time -> list of (post_idx, weight)
