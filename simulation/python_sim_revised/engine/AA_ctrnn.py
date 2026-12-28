"""
CTRNN controller: neuron parameters and state, sub-stepping, Euler-Maruyama step, layers.

Moved from physics_engine_revised.py; see that file for the module layout.
"""

import math

from .AA_sim_config import CONFIG


class ControllerMixin:
    """PyBulletWorld methods for the CTRNN controller."""



    def _zero_vector_for_matrix(self, weights, fallback_length=0):
        """Return a zero-filled output vector matching the matrix width, or the fallback length if provided."""
        if not weights:
            return []

        width = max((len(row) for row in weights), default=0)
        if width == 0 and fallback_length > 0:
            return [0.0] * fallback_length
        if width == 0:
            return []
        if fallback_length > width:
            width = fallback_length
        return [0.0] * width


    @staticmethod
    def _output_at(output, index):
        """Return one ANN contribution, treating an absent pathway as zero."""
        return float(output[index]) if 0 <= index < len(output) else 0.0


    def _neuron_params(self, num_neurons):
        """Per-neuron (biases, time constants) for the first num_neurons
        neurons, falling back to NEURON_BIAS / NEURON_TIME_CONSTANT where no
        evolved value exists, and clamping tau to NEURON_TAU_MIN_STEPS*dt."""
        tau_floor = CONFIG.neuron.time_constant_min_steps * self.dt
        biases, taus = [], []
        for i in range(num_neurons):
            b = self.neuron_bias[i] if i < len(self.neuron_bias) else CONFIG.neuron.bias
            if i < len(self.neuron_tau):
                t = self.neuron_tau[i]
            elif CONFIG.neuron.tau_cycle:
                t = CONFIG.neuron.tau_cycle[i % len(CONFIG.neuron.tau_cycle)]
            else:
                t = CONFIG.neuron.time_constant
            biases.append(float(b))
            taus.append(max(float(t), tau_floor))
        return biases, taus

    def _ensure_neuron_state(self, num_neurons):
        """Initialise the neuron state once per episode (or if the neuron count changes)."""
        if len(self.neuron_state) == num_neurons:
            return
        if CONFIG.neuron.noise_sd > 0.0:
            self.neuron_state = [
                float(v) for v in self._noise_rng.normal(0.0, CONFIG.neuron.noise_sd, num_neurons)
            ]
        else:
            self.neuron_state = [
                (1e-3 if i % 2 == 0 else -1e-3) for i in range(num_neurons)
            ]

    def _ctrnn_substeps(self, num_neurons):
        """Number of neural sub-steps per physics step (NEURON_SUBSTEPS)."""
        if CONFIG.neuron.substeps != 'auto':
            return max(1, int(CONFIG.neuron.substeps))
        if num_neurons == 0 or not self.weights_n2n:
            return 1
        _, taus = self._neuron_params(num_neurons)
        incoming = [0.0] * num_neurons
        for i, row in enumerate(self.weights_n2n[:num_neurons]):
            for j in range(min(len(row), num_neurons)):
                w = float(row[j])
                if i == j and CONFIG.neuron.self_gain != 1.0:
                    w *= CONFIG.neuron.self_gain
                incoming[j] += abs(w)
        rate = max((1.0 + 0.5 * incoming[j]) / taus[j] for j in range(num_neurons))
        return min(CONFIG.neuron.substep_max, max(1, math.ceil(self.dt * rate / CONFIG.neuron.substep_target)))

    def _update_ctrnn_neurons(self, sensor_drive, noise=True):
        """One physics step of neural integration (K Euler sub-steps, sensor input held for
        the step)."""
        k = self._ctrnn_substeps(len(sensor_drive))
        if k <= 1:
            return self._ctrnn_euler_step(sensor_drive, noise)
        dt0 = self.dt
        self.dt = dt0 / k
        try:
            for _ in range(k):
                out = self._ctrnn_euler_step(sensor_drive, noise)
        finally:
            self.dt = dt0
        return out

    def _ctrnn_euler_step(self, sensor_drive, noise=True):
        """One Euler (-Maruyama) sub-step of the CTRNN: leaky integration of recurrent,
        sensor and noise input."""
        num_neurons = len(sensor_drive)
        if num_neurons == 0:
            self.neuron_state = []
            return []

        # Initial state: a draw from the noise's stationary distribution, or the deterministic
        # +/-1e-3 seed when noise is off.
        self._ensure_neuron_state(num_neurons)

        # Recurrent drive uses last step's activation (sigma of the OLD
        # state), consistent with proper Euler integration order -- the
        # new state hasn't been computed yet.
        biases, taus = self._neuron_params(num_neurons)
        activations = [self.tanh(y + b) for y, b in zip(self.neuron_state, biases)]
        recurrent_drive = self.calculate_layer(self.weights_n2n, activations)
        if CONFIG.neuron.self_gain != 1.0 and self.weights_n2n:
            recurrent_drive = list(recurrent_drive)
            for i in range(min(num_neurons, len(self.weights_n2n), len(recurrent_drive))):
                row = self.weights_n2n[i]
                if i < len(row) and row[i]:
                    recurrent_drive[i] += (CONFIG.neuron.self_gain - 1.0) * row[i] * activations[i]

        colored = noise and CONFIG.neuron.noise_sd > 0.0 and CONFIG.neuron.noise_tau > 0.0
        if colored:
            eta = getattr(self, '_noise_current', None)
            if eta is None or len(eta) != num_neurons:
                eta = [0.0] * num_neurons
            a = math.exp(-self.dt / CONFIG.neuron.noise_tau)
            xi_c = self._noise_rng.standard_normal(num_neurons)
            eta = [e * a + CONFIG.neuron.noise_sd * math.sqrt((tau + CONFIG.neuron.noise_tau) / CONFIG.neuron.noise_tau)
                   * math.sqrt(1.0 - a * a) * float(x)
                   for e, x, tau in zip(eta, xi_c, taus)]
            self._noise_current = eta

        new_state = [0.0] * num_neurons
        for i in range(num_neurons):
            total_input = sensor_drive[i] if i < len(sensor_drive) else 0.0
            if i < len(recurrent_drive):
                total_input += recurrent_drive[i]
            if colored:
                total_input += eta[i]
            y = self.neuron_state[i]
            new_state[i] = y + (self.dt / taus[i]) * (-y + total_input)

        if noise and CONFIG.neuron.noise_sd > 0.0 and not colored:
            # Euler-Maruyama noise increment: (sigma_n / tau) * sqrt(dt) * xi
            # per neuron: sigma_n = SD*sqrt(2*tau), increment (sigma_n/tau)*sqrt(dt)*xi,
            # so every neuron's stationary SD is NEURON_NOISE_SD whatever its tau
            xi = self._noise_rng.standard_normal(num_neurons)
            new_state = [
                y + (CONFIG.neuron.noise_sd * math.sqrt(2.0 * tau) / tau) * math.sqrt(self.dt) * float(x)
                for y, x, tau in zip(new_state, xi, taus)
            ]

        self.neuron_state = new_state
        return [self.tanh(y + b) for y, b in zip(new_state, biases)]


    def calculate_layer(self, weights, data_in): ###
        """
        Neural network layer calculation 
        output[j] = sum_i(data_in[i] * weights[i][j])
        """
        if not weights:
            return []

        num_outputs = max((len(row) for row in weights), default=0)
        if num_outputs == 0:
            return []

        if not data_in:
            return [0.0] * num_outputs

        output = [0.0] * num_outputs
        num_inputs = min(len(data_in), len(weights))

        for i in range(num_inputs):
            row = weights[i]
            for j in range(min(len(row), num_outputs)):
                output[j] += float(data_in[i]) * float(row[j])

        return output


    def tanh(self, x):
        """
        Used in steps to adjust the neural network
        Tanh activation: 2/(1+exp(-x)) - 1
        """
        try:
            return 2.0 / (1.0 + math.exp(-x)) - 1.0
        except OverflowError:
            return 1.0 if x > 0 else -1.0
