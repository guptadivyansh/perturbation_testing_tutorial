"""Spontaneous-activity generators for the perturbation-testing tutorial.

Two models, sharing one base:
  - `RNN`  — vanilla rate ReLU RNN.
  - `LIF`  — leaky integrate-and-fire spiking RNN with per-synapse delays,
             deriving from `RNN`.

Both optionally enforce Dale's law (sign-constrained, E/I-balanced `W`).
"""

import torch
from torch import nn

from models.initialize_signed_weight_matrices import init_signed_W


class RNN(nn.Module):
    """Vanilla rate RNN and shared base for the spontaneous-activity generators.

    Dynamics: x_t = relu(x_{t-1} @ W + b + input + noise). The external input
    term is optional. `sign_vector` (optional) enables Dale's law: W is init
    sign-constrained and E/I-balanced (Sourmpis 2023) and `apply_constraint`
    re-projects the signs after every optimizer step. `LIF` derives from this.
    """

    def __init__(self, n_neurons, sign_vector=None, n_inputs=0, behavior_hidden=16):
        super().__init__()
        if sign_vector is not None:
            W0, sign_matrix = init_signed_W(sign_vector, p0=0.5)
            assert torch.all(torch.tensor(sign_vector)[:, None] * W0 >= 0), "wrong signs"
            self.W = nn.Parameter(W0)
            self.register_buffer("sign_matrix", sign_matrix)
        else:
            self.W = nn.Parameter(torch.randn(n_neurons, n_neurons) / n_neurons ** 0.5)
            self.sign_matrix = None
        self.b = nn.Parameter(torch.zeros(n_neurons))
        # Noise must start nonzero — otherwise a ReLU rate net with no external
        # input sits at x=relu(0)=0 with zero
        # gradient and never learns.
        self.sigma_noise = nn.Parameter(torch.ones(n_neurons) * 0.1)
        self.scale = nn.Parameter(torch.ones(1))
        # Behavioral drive: a small MLP maps the behavioral inputs (e.g.
        # log-pupil + running speed) to a per-neuron current. GELU gives it a
        # mild nonlinearity so arousal/locomotion can modulate units in a
        # non-monotone way rather than as a single linear projection.
        self.behavior_mlp = (nn.Sequential(
            nn.Linear(n_inputs, behavior_hidden),
            nn.GELU(),
            nn.Linear(behavior_hidden, n_neurons),
        ) if n_inputs else None)

    @torch.no_grad()
    def apply_constraint(self):
        """Call after each optimizer step: zero the diagonal, enforce Dale's-law
        signs (if constrained), and re-pin the spectral radius. The recurrence has
        little/no leak, so without this scale control an expansive W blows the
        dynamics up to inf over a trial (the E/I matrix is strongly non-normal)."""
        self.W.data.fill_diagonal_(0.0)
        if self.sign_matrix is not None:
            sm = self.sign_matrix
            self.W.data[sm > 0] = self.W[sm > 0].clamp(min=0)
            self.W.data[sm < 0] = self.W[sm < 0].clamp(max=0)

        # Force stabilization with matrix eigenalues

        spectral_radius_max = 1.2
        eig = torch.linalg.eigvals(self.W).abs().max()
        if eig > spectral_radius_max:
            self.W.data.mul_(spectral_radius_max / eig)

    def _behavior_drive(self, external_input_t):
        return self.behavior_mlp(external_input_t)

    def generate(self, B, T, device=None, perturb_current=None, external_input=None,
                 behavior_scale=1.0):
        # perturb_current: (T, N) added to the pre-activation — the PV-opto hook
        # (+ve drives a unit, large -ve silences it via the ReLU floor).
        # behavior_scale: down-weights the behavioral inputs at eval time. The
        # perturbation block's pupil distribution is ~10x stronger than the
        # spontaneous training distribution, so scaling it down (~0.1) keeps the
        # behavioral drive from overwhelming the recurrent dynamics.
        device = device or next(self.parameters()).device
        if external_input is not None:
            external_input = external_input.to(device) * behavior_scale
        N = self.W.shape[1]
        # Warm-start from the previous call's DETACHED end state (no BPTT across
        # calls). Resample B rows (with replacement) from the stored batch so any
        # batch size works; cold-start from zeros only on the very first call.
        state = getattr(self, "_state", None)
        if state is None:
            x = torch.zeros(B, N, device=device)
        else:
            x = state[torch.randint(0, state.shape[0], (B,), device=device)]
        out = []
        for t in range(T):
            u = x @ self.W + self.b + self.sigma_noise * torch.randn_like(x)
            if self.behavior_mlp is not None and external_input is not None:
                u = u + self._behavior_drive(external_input[:, t])
            if perturb_current is not None:
                u = u + perturb_current[t]
            x = u.clip(min=0, max=1)
            out.append(x)
        self._state = x.detach()
        return torch.stack(out, dim=1) * self.scale


class LIF(RNN):
    """Leaky integrate-and-fire RNN with per-synapse transmission delays.

    Membrane `v` leaks (factor `al`) and integrates delayed recurrent spikes;
    spikes fire via a straight-through Bernoulli (forward = sampled 0/1, gradient
    through p = sigmoid(v)). Each i->j synapse is assigned at init to one of
    `num_delays` delay bins via the one-hot `W_d`, so the delayed weight tensor is
    `W_d[i,j,k] * W[i,j]` and each synapse reads its presynaptic spike from its
    own delay in the past.
    """

    def __init__(self, n_neurons, sign_vector=None, al=0.5, v_thr=0.1, num_delays=3,
                 n_inputs=0, behavior_hidden=16):
        super().__init__(n_neurons, sign_vector, n_inputs=n_inputs,
                         behavior_hidden=behavior_hidden)
        self.register_buffer("al", torch.tensor(float(al)))
        self.register_buffer("v_thr", torch.tensor(float(v_thr)))
        W_d = nn.functional.one_hot(
            torch.randint(0, num_delays, (n_neurons, n_neurons)), num_delays)
        self.register_buffer("W_d", W_d)            # (N, N, num_delays) one-hot
        self.temp = 1 #nn.Parameter(torch.ones(1) * 0.1)


    def generate(self, B, T, device=None, perturb_current=None, external_input=None,
                 behavior_scale=1.0):
        device = device or next(self.parameters()).device
        if external_input is not None:
            external_input = external_input.to(device) * behavior_scale
        N, n_delays = self.W.shape[1], self.W_d.shape[-1]
        # Warm-start the spike buffer (feeds the delayed einsum) AND the membrane
        # from the previous call's DETACHED state. Resample B rows with SHARED
        # indices (so a new trial is seeded consistently across delays and v) for
        # any batch size; cold-start from zeros only on the very first call.
        state = getattr(self, "_state", None)
        if state is None:
            p0 = 0.01 * 5 # approx 5Hz
            #z_buffer = [torch.zeros(B, N, device=device) for _ in range(n_delays)]
            z_buffer = [(torch.rand(B, N, device=device) < p0).float() for _ in range(n_delays)]
            v = torch.zeros(B, N, device=device)
        else:
            idx = torch.randint(0, state[0].shape[0], (B,), device=device)
            z_buffer = [s[idx] for s in state]
            v = self._v[idx]
        W = torch.einsum("ijk,ij->ijk", self.W_d, self.W)   # delayed weight tensor
        out = []
        for t in range(T):
            u = torch.einsum("kbi,ijk->bj", torch.stack(z_buffer), W)
            u = u + self.b + self.sigma_noise * torch.randn_like(u)
            if self.behavior_mlp is not None and external_input is not None:
                u = u + self._behavior_drive(external_input[:, t])
            if perturb_current is not None:
                u = u + perturb_current[t]
            reset = z_buffer[-1].detach() * self.v_thr
            v = self.al * v + (1 - self.al) * u - reset
            p = torch.sigmoid(self.temp * (v - self.v_thr))
            hard = (0.5 < p).float()
            z = p + (hard - p).detach()             # straight-through spike
            z_buffer = z_buffer[1:] + [z]
            out.append(z)
        self._state = [zz.detach() for zz in z_buffer]
        self._v = v.detach()
        return torch.stack(out, dim=1)
