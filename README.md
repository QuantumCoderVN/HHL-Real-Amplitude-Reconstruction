# HHL with Real-Amplitude Reconstruction

Qiskit implementation of the HHL algorithm for a 16×16 real symmetric positive-definite system, with recovery of the **signed** solution vector from measurement counts.

Measuring the solution register alone gives only |xᵢ|². Two extra interference measurements recover the relative signs.

## Method

- 9 qubits: 4 phase + 4 target + 1 ancilla
- Pentadiagonal, diagonally dominant matrix (condition number ≈ 2.0), T = 0.2
- Three circuits, postselected on ancilla = 1 and phase = 0:
  - **Z**: computational basis, gives the magnitudes
  - **A**: Hadamard on the lowest target qubit, compares pairs (0,1), (2,3), …
  - **B**: cyclic shift then Hadamard, compares pairs (1,2), …, (15,0)
- A Hoeffding bound (99% family-wise) rejects statistically weak sign edges; signs are propagated around the resulting cycle graph.

## Results

Noiseless Qiskit Aer, 5,000,000 shots per setting, seed 42:

| Quantity | Value |
|---|---|
| Fidelity with `numpy.linalg.solve` | 0.99926 |
| Signs resolved | 16 / 16 |
| Accepted shots (Z / A / B) | 69,182 / 69,661 / 69,968 |
| Postselection probability (analytic) | 1.39 % |
| Fidelity limit from finite phase estimation (analytic) | 0.99930 |

Derivations and full explanation: [THEORY.md](THEORY.md).

## Run

```bash
pip install -r requirements.txt
python verify_model.py   # analytic reference, no Qiskit needed
python hhl.py            # full simulation and plots
```

Set `DRAW_CIRCUITS` and `SHOW_PLOTS` to `False` in `hhl.py` for a headless run (about 20 s on a small cloud CPU).

## Limitations

- Classical simulation of a small system; no speed-up is claimed.
- Dense matrix exponentials and generic state preparation do not scale.
- The method assumes a real solution vector.
- Reading out all amplitudes removes the exponential advantage HHL can offer for scalar observables.

## License

MIT
