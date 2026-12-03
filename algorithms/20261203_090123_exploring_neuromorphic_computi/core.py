"""
Core implementation of a minimal event‑driven Spiking Neural Network (SNN)
using Leaky Integrate‑and‑Fire (LIF) neurons.

The module provides:
- LIFNeuron: a deterministic neuron model with refractory handling.
- Synapse: weighted, delayed connections between neurons.
- SpikingNetwork: container to run a network simulation with fixed time step.

All calculations are performed with explicit Euler integration; the code
is pure Python and relies only on the standard library.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Callable, Optional


@dataclass
class LIFNeuron:
    """
    Leaky Integrate‑and‑Fire neuron.

    Attributes
    ----------
    v_rest : float
        Resting membrane potential (mV).
    v_reset : float
        Potential after a spike (mV).
    v_thresh : float
        Spike threshold (mV).
    r_m : float
        Membrane resistance (MΩ).
    c_m : float
        Membrane capacitance (nF).
    refractory : float
        Refractory period (ms). During this interval after a spike the
        neuron ignores input.
    """
    v_rest: float = -65.0
    v_reset: float = -65.0
    v_thresh: float = -50.0
    r_m: float = 10.0          # MΩ
    c_m: float = 0.1           # nF
    refractory: float = 5.0   # ms

    # internal state (not part of init)
    v: float = field(init=False, default=-65.0)
    last_spike: float = field(init=False, default=-float('inf'))

    def __post_init__(self) -> None:
        self.v = self.v_rest

    @property
    def tau(self) -> float:
        """Membrane time constant τ = R·C (ms)."""
        return self.r_m * self.c_m

    def is_refractory(self, t: float) -> bool:
        """Return True if neuron is within refractory period at time t."""
        return (t - self.last_spike) < self.refractory

    def step(self, dt: float, i_ext: float, t: float) -> bool:
        """
        Advance the neuron by one time step.

        Parameters
        ----------
        dt : float
            Time step size (ms). Must be > 0.
        i_ext : float
            External input current (nA) applied during this step.
        t : float
            Current simulation time (ms).

        Returns
        -------
        bool
            True if a spike occurred during this step, else False.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        if self.is_refractory(t):
            # Hold at reset potential during refractory.
            self.v = self.v_reset
            return False

        # Euler integration of dV/dt = (-(V - V_rest) + R·I) / τ
        dv = (-(self.v - self.v_rest) + self.r_m * i_ext) / self.tau * dt
        self.v += dv

        if self.v >= self.v_thresh:
            # Spike event
            self.last_spike = t
            self.v = self.v_reset
            return True
        return False


@dataclass
class Synapse:
    """
    Directed, weighted, delayed connection between two LIF neurons.

    Attributes
    ----------
    pre : LIFNeuron
        Presynaptic neuron.
    post : LIFNeuron
        Postsynaptic neuron.
    weight : float
        Synaptic weight (nA) added to the postsynaptic current when a spike arrives.
    delay : float
        Transmission delay (ms). Must be non‑negative.
    """
    pre: LIFNeuron
    post: LIFNeuron
    weight: float = 1.0
    delay: float = 1.0

    # internal buffer for delayed spikes; maps delivery time → accumulated weight
    _buffer: Dict[float, float] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        if self.delay < 0:
            raise ValueError("Synaptic delay must be non‑negative")

    def schedule_spike(self, spike_time: float) -> None:
        """Record a spike from the presynaptic neuron to be delivered later."""
        delivery = spike_time + self.delay
        self._buffer[delivery] = self._buffer.get(delivery, 0.0) + self.weight

    def retrieve_current(self, t: float) -> float:
        """
        Return the total current contributed by this synapse at time t
        and remove the entry from the buffer.
        """
        return self._buffer.pop(t, 0.0)


class SpikingNetwork:
    """
    Container for a set of neurons and synapses with a simple discrete‑time
    simulation loop.

    The network records spike times for each neuron.
    """

    def __init__(self) -> None:
        self.neurons: List[LIFNeuron] = []
        self.synapses: List[Synapse] = []
        self._spike_log: List[List[float]] = []  # per‑neuron spike times

    def add_neuron(self, neuron: LIFNeuron) -> int:
        """Add a neuron to the network and return its index."""
        self.neurons.append(neuron)
        self._spike_log.append([])
        return len(self.neurons) - 1

    def add_synapse(self, synapse: Synapse) -> None:
        """Add a synapse; both neurons must already belong to the network."""
        if synapse.pre not in self.neurons or synapse.post not in self.neurons:
            raise ValueError("Both pre and post neurons must be part of the network")
        self.synapses.append(synapse)

    def run(self, duration: float, dt: float,
            external_input: Optional[Callable[[int, float], float]] = None
            ) -> List[List[float]]:
        """
        Simulate the network.

        Parameters
        ----------
        duration : float
            Total simulation time (ms). Must be > 0.
        dt : float
            Simulation time step (ms). Must be > 0.
        external_input : Callable[[int, float], float] | None
            Function returning external current for neuron `idx` at time `t`.
            If None, zero current is used.

        Returns
        -------
        List[List[float]]
            Spike times per neuron (list indexed like `self.neurons`).
        """
        if duration <= 0:
            raise ValueError("duration must be positive")
        if dt <= 0:
            raise ValueError("dt must be positive")
        steps = int(duration / dt) + 1
        times = [i * dt for i in range(steps)]

        # Reset internal state before simulation
        for n in self.neurons:
            n.v = n.v_rest
            n.last_spike = -float('inf')
        for s in self.synapses:
            s._buffer.clear()
        for log in self._spike_log:
            log.clear()

        for t in times:
            # 1. Gather spikes from neurons
            spikes: List[int] = []
            for idx, neuron in enumerate(self.neurons):
                i_ext = 0.0
                if external_input is not None:
                    i_ext = external_input(idx, t)
                # Add synaptic current scheduled for this time step
                i_syn = sum(s.retrieve_current(t) for s in self.synapses if s.post is neuron)
                if neuron.step(dt, i_ext + i_syn, t):
                    spikes.append(idx)
                    self._spike_log[idx].append(t)

            # 2. Propagate spikes through synapses
            for syn in self.synapses:
                if syn.pre in self.neurons and self.neurons.index(syn.pre) in spikes:
                    syn.schedule_spike(t)

        return self._spike_log
