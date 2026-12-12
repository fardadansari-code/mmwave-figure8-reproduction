# Stage 4 communication mathematics - verification report

Stage 4 has been reviewed and updated in the same `reproduce_figure8.ipynb`.
All 11 Stage 4 code cells executed locally; all 13 mathematical/native check
groups and 16 additional invalid-input cases passed. Nineteen approved current
Stage 2/3 code cells remain unchanged; s3-generation has only the two
subsequently approved parameter-copy/JSON substitutions. No Stage 5 architectures or training
were implemented. Notebook outputs remain empty; local evidence is separate.

**Approved correction applied:** `s3-generation` now copies parameters with
`CHANNEL_PARAMETERS.deepcopy()` and exports `CHANNEL_PARAMETERS.to_dict()`
before JSON encoding. The actual edited statements passed local regression
checks for all configuration values and independent nested copies. The
mathematics, dataset selection and preprocessing are unchanged. Full real-data
generation and target-runtime execution remain pending.

## Inspection of existing Stage 4 work

The previous 10 code cells already contained all six paper expressions,
reference Eq. (1)/(2)/(3) interfaces, index conversions, deterministic complex
math/codebook/gain/measurement/pooling tests and report generation. Those were
reused. The legacy-only native coordinate comparison and source/report notes
were outdated after the approved migration. They were updated to the current
4.0.5 public API, and one native TD compatibility cell was inserted. No duplicate
production codebook, amplitude, measurement, pooling or normalization helper
was introduced. One Stage 4 guard was tightened to reject invalid spacing even
for an empty reference channel.

## Original-paper review and implementation map

The supplied original PDF, Section II, printed page 9437 / PDF page 3, was
rendered again and visually checked directly. Eqs. (1)-(6) are retained in
notebook Markdown with variables, dimensions, physical interpretation,
implementation relationships, expected behavior and error instructions.
The paper SHA-256 is `8aa676b36dfa3d99b6d489fa0c517b6f078a1f8f03cd3ae545e86d37510aa68e`.

| Paper item | Meaning and dimensions | Notebook implementation / checks |
|---|---|---|
| Eq. (1) | Kx1 complex channel: LOS plus U NLOS clusters with L_u paths | Existing channel_eq1_reference; complex LOS/NLOS addition, NLOS-only propagation and coherent cancellation |
| Eq. (2) | Unit-norm Kx1 ULA response; positive spatial phase, d'=lambda/2 | Existing ula_steering_eq2; broadside, +/-30 degrees, endfire, conjugate symmetry, normalized and physical spacing |
| Eq. (3) | Complex scalar r=sqrt(Ps) h^H f x+n, unit-modulus x | Existing received_signal_eq3 reuses Stage 3 amplitudes; transpose/conjugation, pilot, noise cross term and power scaling tests |
| Eq. (4) | Unit codeword f_n, Kx1; F has K rows and NTx columns | Reuse build_paper_codebook; Eq. (2) equality, norm and constant-modulus checks at K=4 and 64 |
| Eq. (5) | NTx midpoint directions uniformly spaced in physical angle | Reuse returned codebook angles; independent midpoint oracle and 0/1-based conversions |
| Eq. (6) | One-based maximizing clean beam index; batched gains BxNTx | Reuse amplitudes and clean magnitude-square gains; independent scalar vdot/argmax, gain bound, ties and zero-channel policy |
| Branch 1 | 64 physical measured powers -> 32 -> 16 pooled features | Reuse average_pool_powers; two factor-two means versus direct factor-four means; power versus complex-amplitude averaging |

**Reported expressions:** the six displayed equations and half-wavelength
spacing come from the paper. **Derivations:** wavelength from c/f, gain bound,
noise-power expectation, effective direction cosine and Cartesian rotation
oracle explain/test those expressions. **Assumptions:** the numerical angular
span, global orientation, coherent TD reference and native-sequence-to-h mapping
remain the disclosed approved choices; fixture constants are not paper settings.

Two paper ambiguities are retained visibly. Eq. (1) prints lowercase l_u in a
denominator but defines uppercase L_u as the path count; every reference cluster
requires an explicit normalizer rather than silently equating them. The paper
calls its codebook DFT while specifying uniform physical-angle sampling. The
implemented printed equations need not yield an orthogonal FFT basis; no grid
replacement was made to force orthogonality.

## Locally executed mathematical checks

| Check group | Actual result |
|---|---|
| Eq. (2): complex steering, unit norm, half-wavelength and physical units | PASS |
| Eq. (1): LOS/NLOS complex sums and cancellation; undefined-normalizer rejection | PASS |
| Eq. (3): Hermitian versus ordinary transpose and scalar vdot | PASS |
| Eq. (3): signal, pilot, received power, noise scaling and seed replay | PASS |
| Eq. (4): shared codebook matches steering and constant unit-norm weights | PASS |
| Eq. (5): midpoint directions, indexing and non-orthogonality | PASS |
| Eq. (6): known winner, Cauchy-Schwarz bound, ties and excluded zero channels | PASS |
| Paper/Python beam and row index endpoints | PASS |
| 4.0.5 public steering, y-axis geometry and zenith/elevation conversion | PASS |
| Native TD shape, complex64, padding, path counts, LOS and coherent sum | PASS |
| Native nonzero rotation and static-TD delay/bookkeeping-bandwidth invariance | PASS |
| Native coefficients through shared gains/powers/labels and 64-to-16 pooling | PASS |
| Power-pooling arithmetic versus power of averaged complex amplitudes | PASS |

All additional invalid-input cases passed: nonfinite steering, invalid spacing,
negative path loss, empty-channel invalid spacing, missing l_u, mismatched
cluster vectors, nonunit pilot, wrong noise shape, negative transmit power,
nonfinite/negative/zero gains, out-of-range Python/paper indices, incompatible
pool length and nonfinite pooling values. Missing-native behavior was also
tested: native groups remain NOT_RUN when explicitly optional, and the default
required-native mode fails closed. Mathematical JSON writing/reading roundtripped.

Selected analytical fixture results are independently predictable: for
h=[1+j,2-j] and f=[1,j]/sqrt(2), h^H f=j/sqrt(2) and clean gain=1/2; the incorrect
transpose gives gain=13/2. The four-element matched beam has maximum gain 4,
Python label 2 and paper label 3. Arithmetic powers 1,...,64 pool to
2.5,6.5,...,62.5. These values are mathematical examples only.

The native compatibility cell uses three tiny artificial links with at most
two rays, checking K=4 and K=64 and one nonzero rotation. Native output shapes
were (3,1,4,2) and (3,1,64,2), complex64. Maximum coherent-sum absolute
reference error across these fixtures was **7.48199450625e-08**. This is a
floating-point unit-test error, not a measured channel statistic or prediction
accuracy. The single-ray 64-beam fixture correctly selected Python 42 / paper 43.
No fixture was used as a scenario substitute, training input or empirical plot.

## DeepMIMO 4.0.5 consistency and limits

The exact official 4.0.5 wheel source was consulted, alongside official current
generator documentation. Public `steering_vec` uses elevation for its theta
argument, whereas the stored ray `*_el` fields used by channel generation are
zenith angles. The comparison correctly converts elevation=90-zenith and tests
that passing zenith directly gives a different response. `[K,1]` has native
y-axis element progression, verified with x-broadside and y-endfire responses.

The native TD result has [B,Nrx,Ntx,P] axes. With one UE antenna, each native
path has an unnormalized BS response, equal to sqrt(K) times Eq. (2). The test
reuses that existing steering helper to form an independent complex path
reference, then sums P with complex128 accumulation and stores complex64 exactly
as Stage 3 does. Native power conversion and phase units, zero/padded paths and
native LOS codes are checked. A separate Cartesian local-frame rotation oracle
verifies Rx(-alpha)Ry(-beta)Rz(-gamma), not a copied generator implementation.

The declared Stage 3 native-positive-sequence-as-h mapping consistently uses one
conjugation in h^H f. There is no algebraic mismatch under that convention.
Treating the same coefficients as a native row H and computing direct Hf is a
different operation; no equivalence or recovery of the authors' unreported
adapter is claimed. The coherent TD sum is a narrowband reference assumption,
not a verified paper subcarrier/bandwidth choice. Actual `o1b_28` rays and
legacy/current numerical equality remain unverified.

## Discovered Stage 3 compatibility correction - approved and applied

The stronger native test reproduced these failures locally on the pinned package:

| Previous s3-generation operation | Reproduced failure | Applied correction |
|---|---|---|
| json.dumps(CHANNEL_PARAMETERS, default=tolist) | AttributeError: tolist | Export CHANNEL_PARAMETERS.to_dict() before JSON encoding |
| copy.deepcopy(CHANNEL_PARAMETERS) | RecursionError | Use the public CHANNEL_PARAMETERS.deepcopy() method |

`stage3_compatibility_findings.json` retains the original failure evidence and
records approval/application. The old proposed patch remains historical review
evidence. `stage3_parameter_fix_verification.json` records execution of the
actual edited Stage 3 parameter prefix and native-call statements. Complete
JSON values/type, native parameter type, no shared nested-array memory and
unchanged originals after clone mutations were verified. The native compute call
succeeds with the copied parameters on a small mathematical fixture.
No parameter, codebook, conjugation, beam label or pooling rule changes.

Both fixes were applied after explicit user approval. Only those two executable
Stage 3 substitutions were made; all parameter values and the other 19 Stage 2/3
code cells remain unchanged. This targeted correction does not certify a full
generation-cell run with actual rays; that still requires the original scenario
and eventual Kaggle execution.

## Execution limitations and pending checks

The local host uses Python 3.15.2 and NumPy
2.5.4. DeepMIMO 4.0.5 was imported from its isolated
official wheel extraction. Local NumPy violates the declared <2.3 dependency
bound. No globally installed package was changed. These passed source/API/math
checks do not certify supported installation, Kaggle behavior, performance or GPU
execution. The approved Stage 2 dependency guard is intact.

Pending after all implementation stages and eventual Kaggle transfer:

1. Obtain the complete official o1b_28 scenario and verify actual frequency,
   physical BS3/current IDs, user-row lattice, file metadata and ray arrays.
2. Run actual-ray reconstruction, received-power/gain/label/LOS audits, split
   leakage checks and illustrative real-sample plots.
3. Verify a supported dependency installation, PyTorch/CUDA/autograd,
   DataLoaders, CPU/GPU memory, timing and end-to-end notebook execution.
4. Complete separately approved later stages before training and comparing
   measured multi-seed curves with published Figure 8.

No dataset statistics, original channel measurements or experimental results
have been fabricated. Stage 5 awaits explicit approval; no intermediate Kaggle
execution is required for continued implementation review.

Actual current execution evidence: `stage4_current_local_verification.json`.
Historical `stage4_local_verification.json` and migration reports remain intact.
The checked notebook SHA-256 is `7eb04f0557412ac29d04458ff49b16ded56a6a7bf070e9011dcc1e85d65610fa`.
