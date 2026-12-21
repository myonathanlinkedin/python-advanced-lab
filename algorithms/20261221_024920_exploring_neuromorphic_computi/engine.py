from __future__ import annotations

from typing import List, Dict, Tuple
from collections import defaultdict

from .types import NeuronParams, NeuronState, Synapse, SpikeQueue


class SpikingNetwork:
    """
    Deterministic simulation of a network of leaky integrate-and-fire neurons
    with synaptic delays.

    The simulation proceeds in fixed time steps (`dt`).  All time arguments are
    expressed in the same units (typically milliseconds).
    """

    def __init__(
        self,
        neuron_params: List[NeuronParams],
        synapses: List[Synapse],
        dt: float = 1.0,
    ) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.dt: float = dt
        self.neuron_params: List[NeuronParams] = neuron_params
        self.synapses: List[Synapse] = synapses
        self.num_neurons: int = len(neuron_params)
        self.states: List[NeuronState] = [NeuronState() for _ in range(self.num_neurons)]
        # Build adjacency list for fast lookup of outgoing synapses
        self.outgoing: Dict[int, List[Synapse]] = defaultdict(list)
        for s in synapses:
            self.outgoing[s.pre_idx].append(s)
        # Queue for delayed spikes: maps future time -> list of (post_idx, weight)
        self.spike_queue: SpikeQueue = defaultdict(list)

    def reset(self) -> None:
        """Reset all neuron states and clear pending spikes."""
        self.states = [NeuronState() for _ in range(self.num_neurons)]
        self.spike_queue.clear()

    def _apply_leak(self, idx: int, dt: float) -> None:
        """Apply exponential leak to the membrane potential of neuron idx."""
        p = self.neuron_params[idx]
        state = self.states[idx]
        decay = dt / p.tau
        # V(t+dt) = V(t) - decay * V(t) = V(t) * (1 - dt/tau)
        state.potential *= max(0.0, 1.0 - decay)

    def step(
        self,
        current_time: float,
        external_inputs: Dict[int, float] | None = None,
    ) -> List[int]:
        """
        Advance the simulation by one time step.

        Parameters
        ----------
        current_time : float
            The absolute simulation time at the start of this step.
        external_inputs : dict[int, float] | None
            Optional mapping from neuron index to injected current (weight) that
            arrives instantly at this time step.

        Returns
        -------
        List[int]
            Indices of neurons that emitted a spike during this step.
        """
        if external_inputs is None:
            external_inputs = {}

        # 1. Deliver delayed spikes scheduled for this time
        incoming: Dict[int, float] = defaultdict(float)
        for post_idx, weight in self.spike_queue.pop(current_time, []):
            incoming[post_idx] += weight

        # 2. Add external inputs
        for idx, w in external_inputs.items():
            incoming[idx] += w

        spiked: List[int] = []

        # 3. Update each neuron
        for idx in range(self.num_neurons):
            p = self.neuron_params[idx]
            state = self.states[idx]

            # Refractory check
            if current_time - state.last_spike_time < p.refractory:
                # Neuron is silent; still apply leak to avoid accumulation
                self._apply_leak(idx, self.dt)
                continue

            # Apply leak before adding new input (standard Euler discretization)
            self._apply_leak(idx, self.dt)

            # Add incoming weighted spikes
            if idx in incoming:
                state.potential += incoming[idx]

            # Spike condition
            if state.potential >= p.threshold:
                # Record spike
                spiked.append(idx)
                state.last_spike_time = current_time
                state.potential = p.reset

                # Schedule outgoing spikes with delays
                for syn in self.outgoing.get(idx, []):
                    arrival_time = current_time + syn.delay
                    # Align to simulation grid to avoid floating point drift
                    arrival_time = round(arrival_time / self.dt) * self.dt
                    self.spike_queue[arrival_time].append((syn.post_idx, syn.weight))

        return spiked

    def run(
        self,
        duration: float,
        external_schedule: Dict[float, Dict[int, float]] | None = None,
    ) -> List[Tuple[float, int]]:
        """
        Run the network for a given duration.

        Parameters
        ----------
        duration : float
            Total simulation time.
        external_schedule : dict[float, dict[int, float]] | None
            Mapping from absolute time to external input dicts (as accepted by `step`).

        Returns
        -------
        List[Tuple[float, int]]
            Chronological list of spikes as (time, neuron_index).
        """
        if external_schedule is None:
            external_schedule = {}

        spikes: List[Tuple[float, int]] = []
        t = 0.0
        while t <= duration:
            inputs = external_schedule.get(t, {})
            spiked = self.step(t, inputs)
            for idx in spiked:
                spikes.append((t, idx))
            t = round(t + self.dt, 10)  # avoid floating point accumulation
        return spikes
