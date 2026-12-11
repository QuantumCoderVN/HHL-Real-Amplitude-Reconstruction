"""Educational HHL solver with three-setting real-amplitude reconstruction.

The quantum circuit prepares an approximate normalized solution to A x = b.
The classical reconstruction uses interference to recover relative signs.
See README.md for derivations, assumptions, and limitations.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import QFT, RYGate, UnitaryGate
from qiskit_aer import AerSimulator

# Sampling and visualization settings. SHOTS is the number per measurement
# circuit, not the number of accepted (postselected) outcomes.
SHOTS = 5_000_000
SEED = 42
CONFIDENCE = 0.99  # Family-wise confidence level for the sign-edge tests.
DRAW_CIRCUITS = True
SHOW_PLOTS = True

# Four target qubits encode 16 vector components; four phase qubits encode
# 16 eigenphase bins. T and SCALE keep the spectrum in the signed phase range.
N_TARGET = 4
N_PHASE = 4
T = 0.2
SCALE = 2 * np.pi / (32 * T)

# Construct a real, symmetric, strictly diagonally dominant pentadiagonal
# matrix. The first and second off-diagonals have weights 1 and 0.5.
diagonal = np.array([
    8.0, 9.2, 7.5, 10.1,
    8.7, 11.3, 9.6, 7.8,
    10.8, 8.3, 12.0, 9.1,
    11.6, 7.2, 10.4, 8.9
])

A = SCALE * (
    np.diag(diagonal)
    + np.diag(np.ones(15), 1)
    + np.diag(np.ones(15), -1)
    + 0.5 * np.diag(np.ones(14), 2)
    + 0.5 * np.diag(np.ones(14), -2)
)

# Scaling both A and b by the same nonzero factor preserves the solution.
# Negative entries deliberately require relative-sign reconstruction.
b = SCALE * np.array([
    1, -2, 3, -1, 4, -3, 2, 5,
    -4, 1, 3, -2, 5, -1, 2, 4
], dtype=float)

# A is Hermitian, so exp(i A T) is unitary. Its eigenphases encode the
# eigenvalues of A. This dense exponential is a small-system simulation tool.
U = expm(1j * A * T)


def qpe(qc, phase, target):
    """Append coherent quantum phase estimation using the global U."""
    # Prepare a uniform superposition over all phase-register basis states.
    for q in phase:
        qc.h(q)

    # Reverse the controls to compensate for the omitted QFT swaps below.
    # For an eigenstate of U, controlled powers imprint the eigenphase.
    for k, control in enumerate(reversed(phase)):
        gate = UnitaryGate(np.linalg.matrix_power(U, 2**k), label=f"U^{2**k}")
        qc.append(gate.control(1), [control, *target])

    # Convert the phase information to a computational-basis integer.
    qc.append(QFT(len(phase), inverse=True, do_swaps=False), phase)


def controlled_rotation(qc, phase, ancilla):
    """Encode a reciprocal eigenvalue into the ancilla |1> amplitude."""
    n = len(phase)
    # Skip d=0: its reciprocal is undefined, so its success amplitude is zero.
    for d in range(1, 2**n):
        phi = d / 2**n
        # Decode phases in (-1/2, 1/2]; the midpoint is kept positive.
        if phi > 0.5:
            phi -= 1

        eigenvalue = 2 * np.pi * phi / T
        # RY(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1>.
        # Here C=1, which is valid for every nonzero bin of this phase grid.
        angle = 2 * np.arcsin(1 / eigenvalue)
        # Activate this rotation only when the phase register represents d.
        gate = RYGate(angle).control(n, ctrl_state=f"{d:0{n}b}")
        qc.append(gate, [*phase, ancilla])


def cyclic_shift(qc, target):
    """Implement |j> -> |(j-1) mod N> on a little-endian register."""
    # Ripple-borrow decrement: after flipping lower bits, flip the next bit
    # only when all already-updated lower bits are 1 (originally all 0).
    qc.x(target[0])
    for k in range(1, len(target)):
        qc.mcx(target[:k], target[k])


def build_hhl():
    """Build the unmeasured HHL circuit and return its target qubits."""
    phase = QuantumRegister(N_PHASE, "phase")
    target = QuantumRegister(N_TARGET, "target")
    ancilla = QuantumRegister(1, "ancilla")
    qc = QuantumCircuit(phase, target, ancilla)

    # Amplitude encoding: a quantum state must have unit Euclidean norm.
    qc.initialize(b / np.linalg.norm(b), target)
    qc.barrier(label="QPE")
    qpe(qc, phase, target)
    qc.barrier(label="CRY")
    controlled_rotation(qc, phase, ancilla[0])

    # Invert only the QPE block, not initialization or the ancilla rotation.
    # Exact phase estimates uncompute to |0...0>; finite precision can leave
    # residual phase information, which is filtered during postselection.
    inverse_qpe = QuantumCircuit(N_PHASE + N_TARGET)
    qpe(inverse_qpe, list(range(N_PHASE)), list(range(N_PHASE, N_PHASE + N_TARGET)))
    qc.barrier(label="QPE†")
    qc.append(inverse_qpe.inverse().to_instruction(label="QPE†"), [*phase, *target])
    return qc, list(target)


def measurement_circuit(hhl, target, setting):
    """Create a fresh circuit for Z, even-pair (A), or odd-pair (B) readout."""
    qc = hhl.copy()
    # B shifts the amplitudes first, bringing (1,2), (3,4), ..., (15,0)
    # into the same even/odd pairs used by A.
    if setting == "B":
        cyclic_shift(qc, target)
    # Hadamard on the least significant target bit interferes each pair.
    # Even and odd outcomes correspond to sum and difference amplitudes.
    if setting != "Z":
        qc.h(target[0])

    # Measure all registers to enable joint ancilla and phase postselection.
    readout = ClassicalRegister(qc.num_qubits, "readout")
    qc.add_register(readout)
    qc.measure(range(qc.num_qubits), readout)
    return qc


def measure(hhl, target):
    """Sample three circuits and return conditional target probabilities."""
    settings = ("Z", "A", "B")
    circuits = [measurement_circuit(hhl, target, s) for s in settings]
    simulator = AerSimulator()
    compiled = transpile(circuits, simulator, seed_transpiler=SEED)
    result = simulator.run(compiled, shots=SHOTS, seed_simulator=SEED).result()

    probabilities, successes = {}, {}
    N = 2**N_TARGET
    # The phase register occupies the low bits; the ancilla is the high bit.
    phase_mask = (1 << N_PHASE) - 1
    ancilla_bit = N_PHASE + N_TARGET

    for i, setting in enumerate(settings):
        counts = np.zeros(N, dtype=int)
        for bitstring, number in result.get_counts(i).items():
            # Qiskit displays the most significant classical bit on the left.
            state = int(bitstring.replace(" ", ""), 2)
            # Accept only phase=0 and ancilla=1; discard all other outcomes.
            if (state & phase_mask) == 0 and ((state >> ancilla_bit) & 1):
                j = (state >> N_PHASE) & (N - 1)
                counts[j] += number

        successes[setting] = counts.sum()
        if successes[setting] == 0:
            raise ValueError(f"No successful shots for setting {setting}")
        # Normalize by accepted shots, not total shots.
        probabilities[setting] = counts / successes[setting]

    return probabilities, successes, circuits


def recover_signs(p, successes):
    """Recover real amplitudes up to a global sign using a cycle graph."""
    N = len(p["Z"])
    delta = np.zeros(N)
    relations = np.full(N, np.nan)  # Unknown or statistically weak edges.

    for j in range(N):
        # A supplies even edges; B supplies odd edges, including wraparound.
        setting = "A" if j % 2 == 0 else "B"
        k = j // 2
        # In the ideal real-state model, P_plus - P_minus = 2*x_j*x_(j+1).
        delta[j] = p[setting][2*k] - p[setting][2*k+1]
        # Two-sided Hoeffding bound with a union bound over N edge tests.
        threshold = np.sqrt(2 * np.log(2*N / (1 - CONFIDENCE)) / successes[setting])
        # Ignore edges with an unobserved endpoint or insufficient contrast.
        if p["Z"][j] * p["Z"][(j+1) % N] > 0 and abs(delta[j]) > threshold:
            relations[j] = np.sign(delta[j])

    # Choose one observed component as a positive global-sign reference.
    signs = np.full(N, np.nan)
    signs[np.flatnonzero(p["Z"])[0]] = 1  # Global sign is arbitrary.

    # Propagate known signs across reliable edges in either direction.
    # At most N passes suffice to traverse a connected N-vertex graph.
    for _ in range(N):
        for j in range(N):
            k = (j + 1) % N
            if np.isnan(relations[j]):
                continue
            if np.isfinite(signs[j]) and np.isnan(signs[k]):
                signs[k] = signs[j] * relations[j]
            elif np.isfinite(signs[k]) and np.isnan(signs[j]):
                signs[j] = signs[k] * relations[j]

    # Detect contradictions among edges whose endpoint signs are known.
    for j in range(N):
        k = (j + 1) % N
        if np.isfinite(relations[j]) and np.isfinite(signs[j]) and np.isfinite(signs[k]):
            if signs[j] * relations[j] != signs[k]:
                raise ValueError("Inconsistent sign relations")

    # Z readout provides magnitudes. Unreachable signs remain NaN; do not
    # silently invent amplitudes for disconnected components.
    return np.sqrt(p["Z"]) * signs, relations, delta


def draw_circuits(hhl, circuits):
    """Draw the full HHL circuit and compact views of the readout circuits."""
    hhl.draw(output="mpl", fold=24, style="bw")
    block = hhl.to_instruction(label="HHL")

    for setting, circuit in zip(("Z", "A", "B"), circuits):
        # Replace the repeated HHL prefix with one visual block, then append
        # only the measurement-specific operations from the original circuit.
        view = QuantumCircuit(*circuit.qregs, *circuit.cregs, name=setting)
        view.append(block, range(hhl.num_qubits))
        for instruction in circuit.data[len(hhl.data):]:
            view.append(instruction.operation, instruction.qubits, instruction.clbits)
        view.draw(output="mpl", fold=-1, style="bw")


def plot_results(p, reconstructed, reference):
    """Compare conditional probabilities and signed solution amplitudes."""
    N = len(reconstructed)
    indices = np.arange(N)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    # Computational-basis readout contains squared magnitudes only.
    axes[0, 0].bar(indices, p["Z"])
    axes[0, 0].set_title("Z: probabilities")

    # The difference between the two bars in each pair determines its sign.
    for ax, setting in zip((axes[0, 1], axes[1, 0]), ("A", "B")):
        k = np.arange(N // 2)
        ax.bar(k - 0.2, p[setting][::2], 0.4, label="P+")
        ax.bar(k + 0.2, p[setting][1::2], 0.4, label="P-")
        ax.set_title(f"{setting}: interference")
        ax.legend()

    # Compare normalized vectors after aligning their arbitrary global signs.
    ax = axes[1, 1]
    ax.bar(indices - 0.2, reconstructed, 0.4, label="HHL reconstructed")
    ax.bar(indices + 0.2, reference, 0.4, label="Classical")
    ax.set_title("Solution (up to global sign)")
    ax.legend()
    plt.show()


# End-to-end workflow: prepare, sample, reconstruct, validate, and visualize.
hhl, target = build_hhl()
p, successes, circuits = measure(hhl, target)
reconstructed, relations, delta = recover_signs(p, successes)

# A classical direct solve provides a baseline, not an input to reconstruction.
reference = np.linalg.solve(A, b)
reference /= np.linalg.norm(reference)
reference *= np.sign(reference[np.flatnonzero(p["Z"])[0]])

print("Successful shots:", successes)
print("Relative signs:", relations)
print("Delta:", np.round(delta, 5))
print("Reconstructed:", np.round(reconstructed, 5))
print("Classical:", np.round(reference, 5))
# Pure-state fidelity for normalized vectors; NaN signals unresolved signs.
print("Fidelity:", abs(np.vdot(reference, reconstructed))**2)

if DRAW_CIRCUITS:
    draw_circuits(hhl, circuits)
if SHOW_PLOTS:
    plot_results(p, reconstructed, reference)
elif DRAW_CIRCUITS:
    plt.show()
