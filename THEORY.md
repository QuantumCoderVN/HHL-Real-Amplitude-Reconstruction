# HHL Linear Solver with Three-Setting Real-Amplitude Reconstruction

A small, transparent implementation of the Harrow–Hassidim–Lloyd (HHL) quantum linear-systems algorithm, followed by interference-based reconstruction of the signs of a real solution vector.

The example solves a real, symmetric, positive-definite $16\times16$ linear system using Qiskit and Aer. Instead of reporting only computational-basis probabilities, it uses two additional measurement circuits to infer relative signs and reconstruct the normalized solution, up to a global sign.

## At a glance

| Component | Implementation |
| --- | --- |
| Linear system | 16-dimensional pentadiagonal matrix |
| Quantum registers | 4 phase + 4 target + 1 ancilla = 9 qubits |
| Eigenvalue estimation | 4-bit quantum phase estimation (QPE) |
| Reciprocal encoding | Phase-conditioned $R_y$ rotations, $C=1$ |
| Postselection | Ancilla = 1 and phase register = 0 |
| Readout | Three settings: computational basis, even-pair and odd-pair interference |
| Sign inference | Cycle graph + Hoeffding threshold + consistency check |
| Validation | Normalized classical solution and pure-state fidelity |

**Key idea for experienced readers.** With $M=2^{n_p}$, let $a_d(\lambda)$ be the QPE amplitude in bin $d$, and let $g_d=C/\tilde\lambda_d$ for nonzero signed bins, with $g_0=0$. Joint postselection implements the spectral filter $f_M(\lambda)=\sum_d |a_d(\lambda)|^2 g_d$, rather than the exact reciprocal at finite phase precision. The resulting target state is real for this problem. Two matchings of a cycle graph provide interference contrasts $\Delta_j=2z_jz_{j+1}$, whose signs determine relative amplitudes on connected components. The third setting supplies $|z_j|$.

This is an educational state-preparation and readout experiment, **not a demonstration of quantum computational advantage**. It uses dense classical matrix exponentiation, explicit controlled unitaries, amplitude initialization, and classical reconstruction of all 16 components.

## Quick start

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell (instead of the line above)
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python hhl.py
```

The source uses Qiskit's legacy `QFT` class, deprecated since Qiskit 2.1; the requirements constrain Qiskit to the 1.x/2.x API family. For new implementations see the migration note in [Section 4](#4-quantum-phase-estimation--qpe). The full simulator run has not been tested in the authoring environment; the independent NumPy benchmark below was executed successfully.

For a quick exploratory run, reduce `SHOTS` to `10_000` or `100_000` and turn `DRAW_CIRCUITS` and `SHOW_PLOTS` off. These smaller shot counts may be insufficient for complete sign recovery; `NaN` is an expected diagnostic, not necessarily a circuit error. The default uses 5 million shots **per setting**, or 15 million total shots. Run `python verify_model.py` for an independent, deterministic NumPy reference that requires no quantum simulator.

## Reading guide

- **Experienced reader:** read the overview, [finite-precision filter](#6-uncomputation-and-joint-postselection), [three-setting reconstruction](#8-three-measurement-settings), [benchmark](#12-benchmark-and-output), and [limitations](#14-limitations-and-possible-extensions).
- **New reader:** follow Sections 1–13 in order. The equations are derived alongside the corresponding functions, and Section 13 provides a practical implementation sequence.

## 1. What problem are we solving?

We want to solve

```math
A x=b,\qquad A\in\mathbb{R}^{N\times N},\quad b\in\mathbb{R}^{N},\quad N=16.
```

Classically, if $A$ is invertible, $x=A^{-1}b$. Quantum mechanically, a register of $n_t=\log_2N=4$ qubits has $N$ computational basis states. It can encode a normalized vector through its amplitudes:

```math
|b\rangle=\frac{1}{\Vert b\Vert _2}\sum_{j=0}^{N-1}b_j|j\rangle.
```

For example, the vector $(1,-2)^T$ becomes $(|0\rangle-2|1\rangle)/\sqrt{5}$. Measurement probabilities are $1/5$ and $4/5$, so direct measurement cannot distinguish this state from $(|0\rangle+2|1\rangle)/\sqrt{5}$.

The desired output is

```math
|x\rangle=\frac{A^{-1}|b\rangle}{\Vert A^{-1}|b\rangle\Vert _2}
=\frac{x}{\Vert x\Vert _2}.
```

HHL prepares this direction rather than directly returning the classical vector $x$ and its norm. The readout stage estimates its real amplitudes. Both $|x\rangle$ and $-|x\rangle$ describe the same quantum state; an absolute classical sign requires an external convention or additional information.

### Why eigenvalues matter

Since $A$ is real symmetric, the spectral theorem gives an orthonormal eigenbasis $\lbrace |u_l\rangle\rbrace $:

```math
A=\sum_l\lambda_l|u_l\rangle\langle u_l|,\qquad
|b\rangle=\sum_l\beta_l|u_l\rangle,
\quad \beta_l=\langle u_l|b\rangle.
```

For nonzero eigenvalues, multiplying the spectral expansions proves

```math
A^{-1}=\sum_l\frac{1}{\lambda_l}|u_l\rangle\langle u_l|,
\qquad A^{-1}|b\rangle=\sum_l\frac{\beta_l}{\lambda_l}|u_l\rangle.
```

Thus HHL needs to estimate each eigenvalue coherently, apply a reciprocal weighting, and remove the eigenvalue register without measuring it independently.

## 2. Constructing the linear system

**Code:** module-level `diagonal`, `A`, `b`, `T`, `SCALE` and register constants.

Let $A=sB$, where $s=2\pi/(32T)$ and $T=0.2$. The unscaled matrix has entries

```math
B_{ij}=\begin{cases}
d_i & i=j,\\
1 & |i-j|=1,\\
0.5 & |i-j|=2,\\
0 & \text{otherwise}.
\end{cases}
```

`np.diag(diagonal)` creates the main diagonal. `np.diag(np.ones(15), 1)` creates the first upper diagonal; offset `-1` creates its transpose. The offsets `2` and `-2` generate the second pair of diagonals. The first rows of $B$ are

```math
\begin{pmatrix}
8 & 1 & 0.5 & 0 & \cdots\\
1 & 9.2 & 1 & 0.5 & \cdots\\
0.5 & 1 & 7.5 & 1 & \cdots\\
\vdots & \vdots & \vdots & \ddots & \ddots
\end{pmatrix}.
```

The matrix is symmetric, and the sum of absolute off-diagonal entries in any row is at most 3. By the Gershgorin circle theorem, every eigenvalue of $B$ lies in $[7.2-3,12+3]=[4.2,15]$. Since $B$ is symmetric, its eigenvalues are real and strictly positive. Therefore $A$ is positive definite and invertible.

The same scale multiplies the right-hand side: $b=sb_0$. This preserves the classical solution, because $(sB)^{-1}(sb_0)=B^{-1}b_0$.

### Why this scaling is used

The unitary phase is $\phi_l=\lambda_lT/(2\pi)$. Substituting $\lambda_l=s\mu_l$ for an eigenvalue $\mu_l$ of $B$ gives $\phi_l=\mu_l/32$. The bounds above imply

```math
0.13125\leq\phi_l\leq0.46875<\frac12.
```

This avoids phase wrapping for the actual positive spectrum under the chosen signed-phase convention. It does not eliminate QPE leakage into other bins.

## 3. Turning a Hermitian matrix into a unitary

**Code:** `U = expm(1j * A * T)`.

A general matrix $A$ is not a valid quantum gate, because it need not preserve vector norms. For Hermitian $A$, however,

```math
U=e^{iAT}=\sum_{k=0}^{\infty}\frac{(iAT)^k}{k!}
```

is unitary: $U^\dagger=e^{-iAT}$ and $U^\dagger U=I$ because the two exponents commute. Moreover,

```math
U|u_l\rangle=e^{i\lambda_l T}|u_l\rangle=e^{2\pi i\phi_l}|u_l\rangle.
```

The eigenvalues of $A$ are now encoded in unitary eigenphases. `scipy.linalg.expm` computes the matrix exponential, not the elementwise exponential. The positive sign in $e^{iAT}$ is intentional; changing it requires changing the phase-decoding convention as well.

## 4. Quantum phase estimation — QPE

**Code:** `qpe(qc, phase, target)`.

Let $n_p=4$ and $M=2^{n_p}=16$. For one eigenstate $|u_l\rangle$, begin with $|0\rangle^{\otimes n_p}|u_l\rangle$. Hadamards produce

```math
\frac{1}{\sqrt M}\sum_{m=0}^{M-1}|m\rangle|u_l\rangle.
```

Writing $m=\sum_{k=0}^{n_p-1}m_k2^k$, a controlled $U^{2^k}$ applies $e^{2\pi i\phi_l m_k2^k}$. Multiplying all these phases yields the logical phase-estimation state

```math
\frac{1}{\sqrt M}\sum_m e^{2\pi i m\phi_l}|m\rangle|u_l\rangle.
```

Define the QFT by

```math
F_M|m\rangle=\frac1{\sqrt M}\sum_{d=0}^{M-1}e^{2\pi i md/M}|d\rangle.
```

Applying its inverse gives the amplitude in bin $d$:

```math
a_d(\lambda_l)=\frac1M\sum_{m=0}^{M-1}e^{2\pi i m(\phi_l-d/M)}.
```

Let $\epsilon=\phi_l-d/M$. The finite geometric series gives

```math
a_d=\frac{1-e^{2\pi i M\epsilon}}{M(1-e^{2\pi i\epsilon})},\qquad
|a_d|^2=\frac{\sin^2(\pi M\epsilon)}{M^2\sin^2(\pi\epsilon)}.
```

Use the continuous limit when the denominator vanishes. If $\phi_l=d_*/M$ exactly, the roots-of-unity sum vanishes for all $d\ne d_*$ and equals 1 for $d=d_*$. Otherwise the probability spreads across multiple bins. For a superposition input, linearity gives $\sum_{l,d}\beta_l a_d(\lambda_l)|d\rangle|u_l\rangle$.

**Example.** If $\phi=3/8$, then $M\phi=6$ and the ideal four-bit output is `0110`. Its decoded eigenvalue is $2\pi(6/16)/T\approx11.781$.

### Qiskit bit order and omitted swaps

Qiskit treats the first qubit in a register as the least significant bit. Let $R$ be the bit-reversal permutation, satisfying $R^2=I$. Qiskit's forward QFT without final swaps is $RF_M$, so its inverse without swaps is $F_M^\dagger R$.

The loop uses `reversed(phase)` so the physical powers assigned to `phase[3]`, `phase[2]`, `phase[1]`, `phase[0]` are $1,2,4,8$. Compared to the usual least-significant-first assignment, this produces the reversed logical phase state, $R|v\rangle$. The following inverse no-swap QFT therefore gives $F_M^\dagger RR|v\rangle=F_M^\dagger|v\rangle$. The output is an ordinary little-endian integer. Do not remove the reversal without also changing the QFT convention.

The first loop iteration constructs controlled $U$ on `phase[3]`; the second constructs controlled $U^2$ on `phase[2]`. `np.linalg.matrix_power` computes integer matrix powers, not elementwise powers.

For Qiskit versions that support the synthesis API, an equivalent modern replacement for the final line is:

```python
from qiskit.synthesis import synth_qft_full
qc.append(synth_qft_full(len(phase), do_swaps=False, inverse=True), phase)
```

This migration is documented here but not applied to the supplied source.

## 5. Reciprocal encoding with controlled rotations

**Code:** `controlled_rotation(qc, phase, ancilla)`.

For bin $d\in\lbrace 0,\ldots,M-1\rbrace $ define the signed phase and eigenvalue estimate by

```math
\tilde\phi_d=\begin{cases}d/M& d\leq M/2,\\d/M-1&d>M/2,\end{cases}
\qquad \tilde\lambda_d=\frac{2\pi}{T}\tilde\phi_d.
```

The midpoint is assigned the positive value $1/2$. This is a convention, since both signs of the endpoint have the same unitary phase. The chosen true spectrum lies strictly inside the interval. QPE leakage can nevertheless reach negative bins.

The ancilla rotation matrix is

```math
R_y(\theta)=e^{-i\theta Y/2}=\begin{pmatrix}
\cos(\theta/2)&-\sin(\theta/2)\\
\sin(\theta/2)&\cos(\theta/2)
\end{pmatrix}.
```

Applying it to $|0\rangle$ gives $\cos(\theta/2)|0\rangle+\sin(\theta/2)|1\rangle$. Choose a constant $C$ such that $|C/\tilde\lambda_d|\leq1$ for every rotated bin, and set

```math
\theta_d=2\arcsin(C/\tilde\lambda_d).
```

Then, conditional on phase bin $d$, the ancilla becomes

```math
\sqrt{1-g_d^2}|0\rangle+g_d|1\rangle,
\qquad g_d=\frac{C}{\tilde\lambda_d}.
```

This is the essential nonunitary reciprocal weighting expressed as a unitary operation with an ancilla and later postselection. In this code $C=1$, and the smallest nonzero bin magnitude is $2\pi/(MT)\approx1.9635$, so every arcsine is valid. Bin zero is skipped, implementing $g_0=0$. If `N_PHASE` or `T` changes, this validity condition must be checked again.

| Bin $d$ | Control state | $\tilde\lambda_d$ | $g_d$ |
| --- | --- | ---: | ---: |
| 1 | `0001` | 1.9635 | 0.5093 |
| 2 | `0010` | 3.9270 | 0.2546 |
| 8 | `1000` | 15.7080 | 0.0637 |
| 15 | `1111` | -1.9635 | -0.5093 |

For the first two loop iterations the rotation angles are approximately 1.069 and 0.515 radians. `ctrl_state` ensures each rotation acts only when the phase register equals that integer. The rotations have disjoint control states. No explicit eigenvalue measurement takes place.

## 6. Uncomputation and joint postselection

**Code:** `build_hhl()` and the postselection condition in `measure()`.

The circuit creates separate phase, target and ancilla registers and initializes the target with $b/\Vert b\Vert _2$. Barriers mark logical stages; they are not mathematical operations on the state.

```text
phase:   |0...0> ── QPE ───●──── QPE† ── measure (accept 0)
                           │
target:  |b> ────── QPE ───┼──── QPE† ── readout
                           │
ancilla: |0> ───────────── Ry ────────── measure (accept 1)
```

The diagram denotes register-level operations; QPE jointly acts on phase and target, and the controlled rotation jointly acts on phase and ancilla.

### Exact-grid case

Assume every occupied eigenphase is exactly representable. After QPE and rotations, the state is

```math
\sum_l\beta_l|d_l\rangle|u_l\rangle
\left(\sqrt{1-C^2/\lambda_l^2}|0\rangle+
\frac{C}{\lambda_l}|1\rangle\right).
```

Inverse QPE sends $|d_l\rangle|u_l\rangle$ back to $|0\rangle|u_l\rangle$, leaving the reciprocal weighting on the ancilla branch. Selecting ancilla $1$ yields the unnormalized target vector $CA^{-1}|b\rangle$. The success probability is its squared norm:

```math
P_{\rm ideal}=C^2\sum_l\frac{|\beta_l|^2}{\lambda_l^2}
=C^2\Vert A^{-1}|b\rangle\Vert _2^2.
```

Normalizing that branch produces $|x\rangle$.

### Finite-precision case: what this circuit actually prepares

For each eigenstate, write the phase-register unitary induced by QPE as $W_l$. Then $W_l|0\rangle=\sum_d a_d(\lambda_l)|d\rangle$. Selecting the ancilla-one branch is equivalent to applying $G=\sum_d g_d|d\rangle\langle d|$ to the phase register. The subsequent inverse QPE gives $W_l^\dagger GW_l|0\rangle$. Projecting the phase register onto zero extracts

```math
f_M(\lambda_l)=\langle0|W_l^\dagger G W_l|0\rangle
=\sum_d |a_d(\lambda_l)|^2g_d.
```

Therefore the unnormalized postselected target and its success probability are

```math
|y\rangle=\sum_l\beta_l f_M(\lambda_l)|u_l\rangle,
\qquad P_{\rm succ}=\sum_l|\beta_l|^2|f_M(\lambda_l)|^2.
```

The normalized output is $|z\rangle=|y\rangle/\sqrt{P_{\rm succ}}$. It need not equal $|x\rangle$ because $f_M(\lambda)$ need not equal $C/\lambda$. This formula describes the actual ideal noiseless circuit, including the zero-bin rule and leakage into negative bins.

Because $A$, $b$ and every $g_d$ are real, the eigenbasis can be chosen real and $f_M$ is real. Hence $z$ is real, a crucial assumption for the sign-reconstruction method below.

Postselecting only the ancilla without the phase-zero test generally leaves residual phase–target entanglement and can give a mixed target state. Joint postselection avoids this at the cost of fewer accepted shots. The separate `inverse_qpe` circuit contains only QPE gates: initialization is not unitary and must not be inverted as part of this block.

## 7. Why standard measurement is insufficient

For a normalized real state $|z\rangle=\sum_j z_j|j\rangle$, the Born rule gives $p_Z(j)=|z_j|^2$. Thus $|z_j|=\sqrt{p_Z(j)}$ but $\mathrm{sgn}(z_j)$ remains unknown.

The trick is to make two amplitudes interfere. Using $`H=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}`$, a pair $(a,b)$ transforms into $((a+b)/\sqrt2,(a-b)/\sqrt2)$. Their probability difference is

```math
\frac{|a+b|^2-|a-b|^2}{2}=2\mathrm{Re}(a^*b).
```

For real $a,b$ this becomes $2ab$, which is positive for equal signs and negative for opposite signs. This is the entire readout principle.

## 8. Three measurement settings

**Code:** `measurement_circuit()` and `cyclic_shift()`.

| Setting | Operation on target | Information |
| --- | --- | --- |
| Z | None | Magnitudes of all components |
| A | Hadamard on least significant bit | Even edges: (0,1), (2,3), …, (14,15) |
| B | Cyclic decrement, then the same Hadamard | Odd edges: (1,2), (3,4), …, (15,0) |

The three circuits are copies of the same unmeasured HHL circuit. Readout operations affect only the target register and commute with the phase/ancilla postselection projector. Therefore all three settings refer to the same conditional state, with equal ideal success probability.

### Setting A: even pairs

Flipping the least significant bit maps $2k$ to $2k+1$ and vice versa. A Hadamard on that bit applies the pair transform simultaneously for all $k$. Consequently

```math
p_A(2k)=\frac{(z_{2k}+z_{2k+1})^2}{2},\qquad
p_A(2k+1)=\frac{(z_{2k}-z_{2k+1})^2}{2}.
```

Subtracting yields $p_A(2k)-p_A(2k+1)=2z_{2k}z_{2k+1}$. These are probabilities of full-register outcomes; they are not renormalized within each pair.

### Setting B: odd pairs

Define the cyclic decrement $D|j\rangle=|(j-1)\bmod N\rangle$. The amplitude at output index $r$ is therefore $z_{(r+1)\bmod N}$. The same Hadamard now interferes original amplitudes $(z_{2k+1},z_{(2k+2)\bmod N})$:

```math
p_B(2k)-p_B(2k+1)=2z_{2k+1}z_{(2k+2)\bmod N}.
```

For $k=7$ this compares $z_{15}$ with $z_0$, closing the cycle.

**Proof of the decrement circuit.** In binary subtraction of one, the least significant bit always flips. Bit $k>0$ flips exactly when all original lower bits were zero (a borrow reaches bit $k$). The earlier gates have turned those zero bits into ones, so a multi-controlled X with the updated lower bits as controls implements the correct borrow condition. Applying this inductively proves modular decrement. The `X` followed by ascending `mcx` gates is therefore essential; reversing their order would change the operation.

Example with four qubits: `0100` (4) becomes `0101` after the first X, `0111` after the controlled X on bit 1, and `0011` (3) after the controlled X on bit 2; bit 3 does not flip. `0000` wraps to `1111` (15).

### A complete four-component example

Take $z=(1,-2,-3,4)/\sqrt{30}$. The three ideal probability vectors are

| Outcome | Z | A | B |
| ---: | ---: | ---: | ---: |
| 0 | 1/30 | 1/60 | 25/60 |
| 1 | 4/30 | 9/60 | 1/60 |
| 2 | 9/30 | 1/60 | 25/60 |
| 3 | 16/30 | 49/60 | 9/60 |

The edge contrasts in original index order are $(-4,12,-24,8)/30$. Starting with positive component 0, they imply signs $(+,-,-,+)$, and Z gives magnitudes $(1,2,3,4)/\sqrt{30}$. Together these reproduce the original state without measuring its amplitudes directly.

## 9. Sampling and decoding measurement results

**Code:** `measure(hhl, target)`.

`transpile` translates the circuits to instructions supported by `AerSimulator`; simulator and transpiler seeds are fixed for reproducibility within a given software environment. Each circuit is sampled separately. No noise model is specified.

The register order is phase, target, ancilla, and measurements map quantum bit $i$ to classical bit $i$. Qiskit's printed string lists high bits first:

```text
ancilla | target[3:0] | phase[3:0]
   1    |    0101     |    0000
```

Interpreting this as an integer gives $s=2^8+5\cdot2^4=336$. The mask `(1 << N_PHASE) - 1` is binary `1111`; `state & phase_mask` isolates the low four bits. `(state >> ancilla_bit) & 1` isolates the ancilla. Finally `(state >> N_PHASE) & (N - 1)` extracts the target index, here 5.

For comparison, `101010001` has phase value 1 and is rejected, even though its ancilla equals 1. An outcome with ancilla 0 is also rejected.

Let $c_s(j)$ count accepted outcomes $j$ in setting $s$, and let $m_s=\sum_j c_s(j)$. The estimator is

```math
\hat p_s(j)=\frac{c_s(j)}{m_s}.
```

This estimates a conditional probability, not the joint probability of success and a target outcome. Dividing by `SHOTS` would estimate the latter and would generally give a vector of probabilities summing to much less than 1. Zero accepted shots raise an exception.

## 10. Statistical confidence for relative signs

**Code:** first loop in `recover_signs(p, successes)`.

For original edge $j\to(j+1)\bmod N$, use setting A if $j$ is even and B otherwise. In either case `k = j // 2` gives the measured outcome pair `(2*k, 2*k+1)`. Let

```math
\Delta_j=2z_jz_{(j+1)\bmod N},\qquad
\hat\Delta_j=\hat p_s(2k)-\hat p_s(2k+1).
```

An accepted shot defines a random variable $X$ equal to $+1$ for outcome $2k$, $-1$ for outcome $2k+1$, and $0$ for every other outcome. Then $\mathbb{E}[X]=\Delta_j$, and $\hat\Delta_j$ is its empirical mean.

For independent, identically distributed accepted shots conditional on the accepted count $m_s$, Hoeffding's inequality for variables in $[-1,1]$ states

```math
\Pr(|\hat\Delta_j-\Delta_j|\geq t)\leq2e^{-m_s t^2/2}.
```

With total allowed error $\alpha=1-\texttt{CONFIDENCE}$, allocate $\alpha/N$ to each of $N$ edge tests. Solving $2e^{-m_s t^2/2}=\alpha/N$ yields

```math
t_s=\sqrt{\frac{2\ln(2N/\alpha)}{m_s}}.
```

A union bound gives simultaneous coverage of all edge contrasts with probability at least $1-\alpha$, under the sampling model. Independence between edges is not required for this union bound; the bound on each sample mean does require the assumed independent shots.

Accept a sign relation only if $|\hat\Delta_j|>t_s$ and both endpoint probabilities were observed as nonzero. On the simultaneous coverage event, accepted relations have the correct sign for the conditional state. The endpoint check is a heuristic guard, not a proof of nonzero underlying amplitude. With `CONFIDENCE = 0.99`, the guarantee concerns sign-edge errors due to finite sampling, **not** fidelity, hardware noise, QPE bias, or completeness of the reconstructed vector.

At fixed contrast the threshold implies a conservative accepted-shot scale proportional to $\ln(N/\alpha)/\Delta_j^2$. Weak amplitudes require many shots and postselection reduces the available sample size. If a contrast is below the threshold, the edge remains `NaN` rather than assigning an unreliable sign.

## 11. Graph-based sign propagation

**Code:** remaining loops in `recover_signs()`.

Let $s_j=\mathrm{sgn}(z_j)$ for nonzero amplitudes. For each accepted edge define $r_j=\mathrm{sgn}(\hat\Delta_j)$. Under the correct-sign event,

```math
r_j=s_js_{(j+1)\bmod N}.
```

Because $s_j^2=1$, either known endpoint determines the other: $s_{j+1}=r_js_j$ or $s_j=r_js_{j+1}$. Choosing the first observed component as positive fixes one arbitrary global sign. Along a path, the inferred sign is the product of its edge signs times the starting sign.

The code repeatedly traverses the cycle, skipping unknown edges. At most $N$ passes suffice to reach every vertex in the reference component: if any reachable vertex remains unknown after a pass, there must be a reliable edge from the known set to the unknown set, and propagation can expand that set. A BFS or DFS would perform the same task in $O(N)$ rather than the present $O(N^2)$ loop structure.

On a complete cycle, the edge product must be $+1$ because every vertex sign occurs twice. More generally, every closed path must have positive edge product. The final loop checks each reliable edge with two known endpoints and raises an error on contradiction. This checks only the component that was assigned signs, not disconnected components.

All nonzero amplitudes can be reconstructed up to one global sign if their reliable-edge graph is connected. A cycle with one missing edge can still be connected; multiple missing edges can disconnect it. A true zero amplitude also destroys adjacent sign information. The source leaves unknown signs as `NaN`; even zero estimated magnitudes multiplied by `NaN` remain `NaN` in NumPy. It does not fabricate a complete solution.

Finally,

```math
\hat z_j=s_j\sqrt{\hat p_Z(j)}.
```

If all required signs are known, $\sum_j\hat z_j^2=\sum_j\hat p_Z(j)=1$. This gives a normalized real estimate up to the arbitrary reference sign. For general complex states, these measurements reveal only real parts of neighbor coherences; extra phase-sensitive settings and a different reconstruction are required.

## 12. Benchmark and output

**Code:** final execution block, `draw_circuits()`, `plot_results()`.

The classical baseline is computed with `np.linalg.solve(A, b)`, which solves the system directly rather than forming an explicit matrix inverse. It is then normalized and aligned to the same sign convention. Neither the baseline nor its signs are used to reconstruct the quantum estimate.

For normalized pure vectors $u,v$, the fidelity is $F=|\langle u|v\rangle|^2$. Cauchy–Schwarz gives $0\le F\le1$, with $F=1$ exactly when the states differ by a global phase. The use of `np.vdot` conjugates the first argument. Fidelity compares normalized directions, not absolute classical scales or equation residuals. If unresolved entries remain `NaN`, the computed fidelity is also `NaN` and should not be interpreted numerically.

### Deterministic reference (no sampling)

The following values were computed independently with NumPy using the finite-precision filter derived in Section 6 (`verify_model.py`). They are **not measured AerSimulator results**.

| Quantity | Value |
| --- | ---: |
| Minimum eigenvalue | 6.563478 |
| Maximum eigenvalue | 13.120006 |
| Spectral condition number | 1.998941 |
| True eigenphase interval | [0.208922, 0.417623] |
| Joint postselection probability | 0.01389315 (1.3893%) |
| Exact-reciprocal ideal success probability | 0.01449638 |
| Expected accepted shots per 5 million | 69,466 |
| Hoeffding threshold at expected accepted count | 0.015244 |
| Smallest absolute edge contrast | 0.027202 |
| Noiseless finite-QPE state fidelity | 0.99929656 |

All expected absolute contrasts exceed the threshold evaluated at the expected accepted count; finite sampling can still change individual decisions. For this instance, the finite-QPE vector rounded to five decimals is

```text
[ 0.08958 -0.18691  0.29595 -0.11505
  0.34346 -0.23976  0.11611  0.47504
 -0.32692  0.07657  0.17763 -0.21511
  0.32305 -0.17395  0.10335  0.32520 ]
```

The actual sampled result should be compared against the finite-QPE model as well as the exact classical solution. This separates sampling deviations from intrinsic phase discretization bias. Exact numeric shot counts and sampled fidelity depend on the simulation and were not measured in the authoring environment.

The main script prints successful shot counts, relative signs, contrasts, reconstructed and classical amplitudes, and fidelity. When enabled, it draws the full HHL circuit plus compact readout circuits and four plots: Z probabilities, A interference probabilities, B interference probabilities, and the signed amplitude comparison. The `HHL` instruction in the compact drawing is a visualization of the common circuit prefix, not a replacement for the actual simulated operations.

## 13. Reimplement the project step by step

1. **Classical problem.** Build a small real symmetric matrix and use `np.linalg.eigh` to inspect its spectrum. Check that the diagonal and off-diagonal terms match the intended matrix. Verify that scaling preserves the solution.
2. **Unitary and amplitude preparation.** Compute `expm(1j*A*T)`, test `U.conj().T @ U` against the identity, and prepare a normalized input vector with positive and negative entries.
3. **QPE in isolation.** Start with a diagonal matrix whose eigenvalues lie exactly on the phase grid. Prepare one eigenstate and verify its measured bin. Repeat with an off-grid eigenvalue and compare the measured distribution with $|a_d|^2$.
4. **Reciprocal rotation.** Test individual phase bins with the ancilla initially zero. Verify ancilla-one probabilities $g_d^2$; to test the sign of a negative $g_d$, use a coherent interference experiment rather than only measuring the ancilla.
5. **HHL.** Compose QPE, rotation, and inverse QPE. Check postselection probability and the conditional target state against a classical solution first on an exact-grid example and then on the supplied 16-dimensional example.
6. **Readout in isolation.** Prepare the four-component state from Section 8, run the three settings, and verify all theoretical contrasts before integrating HHL.
7. **Reconstruction.** Implement the threshold and graph propagation. Deliberately remove one and then several reliable edges to observe the connectivity requirement; flip an edge of a fully reliable cycle to test contradiction detection.
8. **Integration and validation.** Decode the complete bit strings, normalize only accepted counts, recover signs, compare with the deterministic model and the classical reference, and vary shot count to study statistical uncertainty.

## 14. Limitations and possible extensions

- **Finite QPE precision:** the resolution is $2\pi/(MT)$ in eigenvalue units. More phase qubits give finer bins, but the explicit reciprocal lookup has $M-1$ rotations and may need a smaller $C$ to remain valid. Higher precision alone does not remove all approximation or implementation costs.
- **Postselection overhead:** the exact-grid success probability depends on the eigenvalue distribution and $C$; only about 1.39% of ideal shots pass joint postselection for this example. Amplitude amplification or better reciprocal scaling may be worth investigating.
- **Readout scalability:** three settings suffice for the chosen real-state cycle construction only when the reliable graph connects the relevant support. The number of outcomes, classical output size, and required samples can still scale with $N$. Three circuits do not mean three shots or constant total cost.
- **Conditioning:** small eigenvalues amplify inverse-solution sensitivity. A near-singular or indefinite problem requires an appropriate phase range, reciprocal cutoff and scaling constant. Changing `N_TARGET` also requires replacing the hard-coded matrix and vector dimensions.
- **Complex amplitudes:** add phase-sensitive interference (for example, a suitable phase gate before the Hadamard) to obtain imaginary coherences; sign propagation alone is insufficient.
- **Classical normalization:** on an exact-grid problem the norm of the classical solution is $\Vert b\Vert _2\sqrt{P_{\rm ideal}}/C$ for $C>0$. Substituting finite-QPE joint success probability instead gives the norm of the filtered approximation scaled by $\Vert b\Vert _2/C$, not necessarily the exact norm. A classical scalar sign convention is also necessary.
- **No speedup claim:** the dense matrix exponential, controlled-unitary synthesis, initialization of arbitrary amplitudes and full classical vector readout do not satisfy the efficient-access/output assumptions of the original HHL complexity result. The present code is a small pedagogical simulation, not hardware-ready or fault-tolerant.
- **Engineering improvements:** make the matrix and parameters configurable, add a `main()` guard and unit tests, use a graph traversal, report disconnected components explicitly, and separate visualization from numerical computation. The supplied `hhl.py` deliberately preserves the original implementation rather than introducing these behavioral changes.

## Repository contents

```text
.
├── README.md          # Mathematical derivation and implementation guide
├── hhl.py             # Original algorithm with English comments and docstrings
├── requirements.txt   # Suggested Python dependencies
└── verify_model.py    # Independent deterministic NumPy benchmark
```

## References

1. A. W. Harrow, A. Hassidim and S. Lloyd, *Quantum algorithm for linear systems of equations*, Physical Review Letters **103**, 150502 (2009). [arXiv:0811.3171](https://arxiv.org/abs/0811.3171).
2. W. Hoeffding, *Probability inequalities for sums of bounded random variables*, Journal of the American Statistical Association **58**, 13–30 (1963). [DOI:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830).
3. IBM Quantum documentation: [QFT](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.QFT), [Qiskit bit ordering](https://quantum.cloud.ibm.com/docs/en/guides/bit-ordering), and [QFT synthesis](https://quantum.cloud.ibm.com/docs/en/api/qiskit/synthesis).

The references cover the foundational algorithm, probability bound, and SDK conventions. The finite-precision and three-setting reconstruction derivations above follow directly from the operations in this repository; no novelty or priority claim is made for the reconstruction method.
