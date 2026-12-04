# Response to the reviewers

Paper #1571381269, "When Will Quantum Computers Beat Classical Simulation of a
Real Quantum Magnet? The Neutron Spectrum of α-RuCl3"

We thank both reviewers for their careful reading. Below, each comment is
followed by our response and the change made in the camera-ready version.

## Reviewer 1

**Factual errors and the India-only roadmap.** We agree that comparing only
with India's roadmap led to incorrect statements. Section V is now
"Crossover and hardware roadmaps" and compares our requirements with the
announced roadmaps of IBM (Starling, Blue Jay), Quantinuum (Apollo), Google,
IonQ and PsiQuantum, as well as India's National Quantum Mission and the
QpiAI-Indus system. Fig. 4 was redrawn: panel (a) shows physical qubits
against QpiAI-Indus, the NQM target and the million-qubit plans of Google,
PsiQuantum and IonQ; panel (b) shows the logical qubits and gates of one shot
at the crossover against IBM's and Quantinuum's announced specifications. We
also checked every factual sentence in the paper. We now state that one shot
of the crossover circuit (about 97 logical qubits, ~10^7 non-Clifford gates)
fits within the specifications announced for machines around 2029, and that
the bottleneck is the ~10^9 circuit executions.

**Plain-language summary.** The incorrect claim is replaced: the required
machine is far larger than any built so far but in line with the
million-qubit machines several companies plan for the next decade.

**Introduction and NMR reference.** The introduction was rewritten, and it
now cites Elenewski, Camara and Kalev (Phys. Rev. Research 8, 013315) as a
crossover study of Heisenberg-model dynamics for NMR spectroscopy.

**Grouped citations.** We now use the `cite` package, so groups read
[4]–[6].

**Notation and methods in Section II.** We define ⟨ij⟩_γ (nearest neighbors
on a γ bond) and ⟨⟨⟨ij⟩⟩⟩ (third-nearest neighbors), and state that the
Winter et al. set comes from ab initio calculations, the Ran et al. set from
a linear spin-wave fit, and the Laurell and Okamoto set from an
exact-diagonalization fit to the specific heat.

**Refs. [13] and [14].** We now cite each parameter set only to its original
paper and removed both secondary references, which also removes the entry
with the missing author list.

**Choice of ε = 5%.** We now state that ε is a working choice rather than a
value from a specific data set, that it is small compared with the
differences between the competing models (whose energy scales differ by
factors of two to three), and that varying it from 1% to 10% moves the
crossover by at most 6 spins (Table II).

**Krylov tolerance of 10^-9.** We explain that it keeps the error accumulated
over the ~10^3 steps of a run several orders of magnitude below the Trotter
and shot-noise tolerances.

**N = 16 faster than N = 14.** This is correct and now explained: the 14-site
cluster has a six-fold degenerate ground state, so it needs six sets of time
evolutions against one for the non-degenerate 16-site cluster.

**Undefined acronyms.** All acronyms are now defined (ED, INS, MPS, TDVP,
DMRG, PEPS).

**Trotter study.**
(i) We added a first-order (Lie-Trotter) scan (9 points at N = 14). Its
error scales as δt^1.17 against δt^2.00 for second order. At the crossover
size it needs 1071 steps against 396, and despite half the rotations per
step it still needs 4.9×10^5 rotations per circuit against 3.6×10^5. The
gap grows at tighter accuracy, which justifies the second-order choice.
(ii) We added a discussion of interaction-picture product formulas (Bosse
et al., Nat. Commun. 16, 2673): since K and Γ are of similar size for
α-RuCl3, no term dominates H and we do not expect a large gain, although
other parameter sets may benefit.
(iii) Eq. (3) now gives the splitting and the ordering of the terms.

**Magic-state cultivation and the choice of estimator.** We explain why we
use Microsoft's resource estimator (open source, models the full
surface-code stack including rotation synthesis and factories, scriptable
for sweeps) and that it uses 15-to-1 distillation. Magic-state cultivation
(Gidney, Shutty and Jones) would mainly reduce the factory footprint, so our
qubit counts are conservative in this respect.

**Notation clash.** The Trotter exponent is now ν, and we state that A is a
fitted prefactor; p denotes only the physical error rate.

**p = 10^-3 is conservative.** We added p = 5×10^-4, citing two-qubit errors
below 10^-3 on trapped-ion hardware, for both nanosecond and microsecond
gate times (Table I).

**Writing style of Sections V and VI and the AI statement.** Both sections
were rewritten. The acknowledgment now names the model version (Claude Opus
5.5) and how it was used.

**Parallelization.** We added a paragraph "Parallel hardware": with 10^3
machines on each side the crossover stays at N* = 38 and the times there
fall to about 40 days (quantum) and 88 days (classical); with a hundred
times more classical than quantum parallelism the crossover moves to
N* = 44.

## Reviewer 2

**1. Not a crossover against the best classical algorithm.** We agree. The
abstract, Sec. V and Sec. VI now state that the crossover is against exact
state-vector simulation and list the stronger classical methods not run.

**2. Robustness of existence versus location.** We adopted this framing in
the abstract and Sec. V: the existence of a crossover at a few dozen spins
is robust, while its location depends on extrapolated prefactors and on the
classical method.

**3. Ground-state preparation.** We now state explicitly that the classical
cost includes the ground-state calculation while the quantum cost does not,
so the comparison is not yet end to end, and we give the measured decay of
the product-state overlap.

**4. MPS evidence.** We softened the claim: our tests show that MPS is not
cheaper for these small systems, but they are too limited to rule out
tensor-network methods at larger sizes.

**5. Experiment-defined accuracy.** We softened "experiment-defined" to
"anchored to" the instrument resolution, state that the Gaussian resolution
is an idealization, and that ε is a working choice.
