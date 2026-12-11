"""Independent noiseless benchmark for the finite-QPE postselection filter.

No Qiskit or sampled data are needed. This reproduces the mathematical
reference in README.md, not the results of a circuit simulation.
"""

import numpy as np


def main():
    n, m, time = 16, 16, 0.2
    scale = 2 * np.pi / (32 * time)
    diagonal = [8, 9.2, 7.5, 10.1, 8.7, 11.3, 9.6, 7.8,
                10.8, 8.3, 12, 9.1, 11.6, 7.2, 10.4, 8.9]
    matrix = scale * (
        np.diag(diagonal)
        + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
        + 0.5 * np.diag(np.ones(n - 2), 2)
        + 0.5 * np.diag(np.ones(n - 2), -2)
    )
    rhs = scale * np.array([1, -2, 3, -1, 4, -3, 2, 5,
                           -4, 1, 3, -2, 5, -1, 2, 4], dtype=float)
    eigenvalues, basis = np.linalg.eigh(matrix)
    beta = basis.T @ (rhs / np.linalg.norm(rhs))
    phases = eigenvalues * time / (2 * np.pi)

    # Evaluate QPE probabilities by the finite Fourier sum, avoiding the
    # removable singularity in the equivalent sine-ratio expression.
    bins = np.arange(m)
    offsets = phases[:, None] - bins[None, :] / m
    qpe_amplitudes = np.exp(
        2j * np.pi * offsets[:, :, None] * np.arange(m)[None, None, :]
    ).mean(axis=-1)
    weights = np.abs(qpe_amplitudes) ** 2
    np.testing.assert_allclose(weights.sum(axis=1), 1)

    # Decode signed phase bins and apply the same reciprocal as hhl.py.
    signed_bins = np.where(bins > m / 2, bins - m, bins)
    g = np.zeros(m)
    g[1:] = time / (2 * np.pi * signed_bins[1:] / m)
    assert np.all(np.abs(g) <= 1)
    spectral_filter = weights @ g
    y = basis @ (beta * spectral_filter)
    success = np.vdot(y, y).real
    z = y / np.sqrt(success)
    if z[0] < 0:
        z = -z

    reference = np.linalg.solve(matrix, rhs)
    reference /= np.linalg.norm(reference)
    fidelity = abs(np.vdot(reference, z)) ** 2
    expected_shots = 5_000_000 * success
    threshold = np.sqrt(2 * np.log(2 * n / 0.01) / expected_shots)
    contrast = 2 * z * np.roll(z, -1)

    # Verify both interference matchings by directly applying their transforms.
    def interference(state):
        output = np.empty_like(state)
        output[::2] = (state[::2] + state[1::2]) / np.sqrt(2)
        output[1::2] = (state[::2] - state[1::2]) / np.sqrt(2)
        return output ** 2

    p_a, p_b = interference(z), interference(np.roll(z, -1))
    np.testing.assert_allclose(p_a[::2] - p_a[1::2], contrast[::2])
    np.testing.assert_allclose(p_b[::2] - p_b[1::2], contrast[1::2])
    for probabilities in (z ** 2, p_a, p_b):
        np.testing.assert_allclose(probabilities.sum(), 1)

    print('Eigenvalue bounds:', eigenvalues[[0, -1]])
    print('Condition number:', eigenvalues[-1] / eigenvalues[0])
    print('Phase bounds:', phases[[0, -1]])
    print('Joint success probability:', success)
    print('Exact reciprocal success:', np.sum((beta / eigenvalues) ** 2))
    print('Expected successes per setting:', expected_shots)
    print('Expected-count threshold:', threshold)
    print('Minimum absolute edge contrast:', np.min(np.abs(contrast)))
    print('Finite-QPE fidelity:', fidelity)
    print('Finite-QPE state:', np.round(z, 5))
    print('Interference identities verified.')


if __name__ == '__main__':
    main()
