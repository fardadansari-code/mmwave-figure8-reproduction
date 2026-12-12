# Stage 5 - Figure 8 architecture and verification report

Stage 5 is implemented in the existing `reproduce_figure8.ipynb`. Eight new
code cells define configuration, analytical accounting, CNN/Transformer/JCT
components, the complete Branch1 models/factory, executable unit tests and
runtime reporting. All 31 approved previous code cells are preserved exactly.
Only the central roadmap Markdown was updated among prior cells. No optimizer,
training loop, model fitting or accuracy curve was introduced.

**Verification boundary:** local PyTorch is unavailable. The new model code was
compiled and inspected statically; it was not instantiated or run. Forward
passes, gradients, actual trainable parameter enumeration, hook-based MACs,
adaptive weighting in PyTorch and Dataset/DataLoader/CUDA checks remain NOT_RUN.
Small NumPy equation fixtures test mathematics, not the PyTorch implementation.
No torch stubs or mock model outputs are represented as execution evidence.

## Original architecture review

The supplied PDF was visually reviewed: Fig.1/2 on p.9438, Section III-B and
Eqs.(7)-(16) on pp.9438-9439, Table I / Sections IV-A,C on p.9442, and Fig.8
with the continuing ablation description on p.9443. Its SHA-256 is
`8aa676b36dfa3d99b6d489fa0c517b6f078a1f8f03cd3ae545e86d37510aa68e`. No authors' source implementation was consulted.
Official PyTorch module documentation was consulted for framework interfaces;
the existing Kaggle PyTorch/CUDA stack is preserved and requirements.txt is unchanged.

The prose says Fig.8 evaluates MSN Branch1 and names JCT without CNN as
Transformer, and JCT without Transformer as CNN. We retain common Table I
components and remove only the corresponding feature path and its unnecessary
gate. Figure8 legend references do not by themselves specify separate external
CNN/ViT models. The generic Fig.10/Table II comparison is outside this stage.

Table I Branch1 is Conv(1,8,3)+BN+ReLU+AP(2), then Transformer(8)+Conv(8,8,3)
inside JCT, then Conv(8,8,1), GAP and FC(64). Section IV-A specifies X1 length
NTx/4 and NTx=64. Therefore the existing input (B,1,16) is consistent.
The shared stem's internal AP(2) creates eight feature positions; it is separate
from the approved external 64-to-16 power pooling and does not alter the number
of physical beam measurements. All modes return 64 raw logits using identical
input information, saved splits, target labels and evaluation signature.

## Reported values, derivations and assumptions

The full 25-row provenance table is in the notebook and
`architecture_parameter_table.csv`. Important distinctions are:

| Item | Evidence and implementation |
|---|---|
| Width8, heads4, stem/local/post kernels3/3/1, BN/ReLU/AP(2), GAP/FC64 | Explicitly reported in Table I / IV-C |
| Token count8, head width2 | Derived from the declared same-padding stem and hd=C concatenation |
| Q/K/V, scaled attention, concatenation/output projection | Eqs.(8)-(10); explicit separate Linear layers |
| FFN C->rC->C, GELU | Eq.(11); r is not numerically reported |
| r=1 default | Conditional working assumption: four CxC attention projections plus two MLP projections give (4+2r)LC^2+2L^2C; r=1 matches Eq.(16)'s coefficient6. This does not establish the authors' setting. |
| Gate GAP->C->gamma*C->2, ReLU/softmax, convex fusion | Eqs.(13)-(14) explicitly reported; gamma=1 is an unreported configured assumption |
| Residual/Norm layout | Fig.2 interpreted as U=Z+MSA(Z), T=U+MLP(LayerNorm(U)); equations alone omit the two skips and do not specify norm type. One LN before FFN, no second unshown norm. |
| Stride/padding | Unreported choices: stride1, pads1/1/0, dense non-dilated 1-D conv. Local equal length supports Eqs.(12)/(14)/(15). |
| Local/post activations | Identity; Table I explicitly lists BN/ReLU only in stem. No extra BN/ReLU/depth inserted. |
| Positional encoding/dropout | None / zero, unreported minimal assumptions; no CLS/patch token or extra encoder stack. |
| Bias/norm/init | All Conv/Linear biases enabled; affine BN/LN, eps1e-5, BN momentum0.1/running stats; float32 PyTorch defaults, seed42. These are explicit unreported choices. |
| Paired ablation initialization | Common weights match and JCT local/global start from corresponding baselines via value copies, with independent storage. This fairness/reproducibility policy is not reported. |
| Baseline gate removal | Surviving path is used unscaled, rather than attenuating it by a leftover two-path weight; disclosed ablation interpretation. |

Both r and gamma, biases/norm numerical settings, seeds and test/report paths
are exposed in `architecture_config.json`. Unsupported topology changes fail
rather than silently selecting a standard Transformer implementation. Baseline
accuracy equality, exact author parameter counts and recovery of unreported
details are not claimed. The paper's 20.4k parameter statement concerns Branch2;
it is not a Branch1 ablation count target, and no hidden layers were invented to
match it.

## Layer dimensions and analytical parameters

| Operation | Tensor shape including batch axis | Default trainable scalars |
|---|---|---|
| Input | B,1,16 | 0 |
| Shared Conv1d(1,8,3,pad1) | B,8,16 | 32 |
| Shared BN / ReLU | B,8,16 | 16 / 0 |
| Shared AP(2) | B,8,8 | 0 |
| Local Conv1d(8,8,3,pad1), CNN/JCT | B,8,8 | 200 |
| Global tokens; each Q/K/V, Transformer/JCT | B,8,8; B,4,8,2 | 216 combined |
| Attention weights/context/output projection | B,4,8,8; B,8,8; B,8,8 | 72 output projection |
| Attention residual U and LayerNorm | B,8,8 tokens | 16 LN |
| FFN8->8->8 / GELU / second residual | B,8,8 tokens -> B,8,8 feature map | 144 |
| JCT gate GAP/8->8->2/softmax | B,8 -> B,8 -> B,2 | 90 |
| Aligned core output / JCT convex fusion | B,8,8 | 0 additional |
| Shared post Conv1d(8,8,1) | B,8,8 | 72 |
| Shared spatial GAP / FC64 | B,8 -> B,64 logits | 0 / 576 |

These are declared/analytically derived shapes, **not observed runtime traces**.
No output softmax is applied before the future cross-entropy loss. Attention
softmax is over key positions; gate softmax is over its two feature paths.
The gate is a sample-level scalar pair broadcast across channels/positions.
There is no feature concatenation or learned alignment layer in Eq.(14).

| Model | Analytical trainable parameters | Dominant MACs/sample | Dominant multiply/add FLOPs/sample |
|---|---:|---:|---:|
| cnn | 896 | 2,944 | 5,888 |
| transformer | 1,144 | 5,504 | 11,008 |
| jct | 1,434 | 7,120 | 14,240 |

Parameter formulas: common stem/post/head=696; local=3C^2+C=200; global=
4(C^2+C)+2C+(rC^2+rC)+(rC^2+C)=448 for r=1; gate=gamma*C^2+3gamma*C+2=90.
Independent static formulas agree with each declared tensor blueprint. Runtime
tests must still compare these with actual `named_parameters()` and `p.numel()`.
BN running statistics and integer counters are buffers, not trainable parameters.

## FLOP convention and computational interpretation

The table counts Conv1d/Linear and QK/AV contractions only. One MAC is counted
as one multiplication plus one accumulation, hence two dominant arithmetic
FLOPs. The per-sample common MAC count is 384+512+512=1408; local adds1536;
global adds4LC^2+2L^2C+2rLC^2=4096; the JCT gate adds80. The global term
matches Eq.(16) when r=1 under this counting convention. The local convolution
matches Eq.(15). It is not necessary to multiply those MAC expressions by the
head count again because the total head width is C.

This is **not a complete hardware FLOP count**. Bias adds, BN/LN, ReLU/GELU,
softmax exp/division/reductions, AP/GAP, residual/fusion and validation operations
are excluded and disclosed separately in `architecture_analytical_spec.json`.
For example fusion adds2LC multiplies+LC additions; Transformer adds2LC residual
adds and hL softmax rows of lengthL. GELU/LN/softmax operation counts are listed
by elements/rows instead of assigning arbitrary hardware FLOPs to exp/erf/sqrt.
Do not directly compare these partial totals to Table II or a profiler using
another convention. No runtime latency or memory benchmark was performed.

## Local checks actually executed

- all_31_approved_previous_code_cells_and_other_prior_cells_except_roadmap_preserved: PASS.
- notebook_schema_39_code_cells_compile_empty_outputs_markdown_guides: PASS.
- pure_python_config_and_analytical_cells_executed_external_config_matches: PASS.
- ten_invalid_configuration_guards: PASS.
- analytical_shapes_parameter_tensor_sums_and_independent_MAC_formulas: PASS.
- AST_inspection_only_declared_layer_families_raw_logits_no_extra_PE_or_dropout_no_training: PASS.
- numpy_only_attention_head_concat_norm_gelu_gate_and_convex_fusion_equation_fixtures: PASS.

The configuration and analytical cells ran with standard Python. Ten invalid
configuration cases were rejected. NumPy fixtures verified attention score
scaling/row normalization, head concatenation, channel-normalization arithmetic,
GELU identity, sample-dependent normalized gate weights and convex feature-fusion
identities. They were small mathematical fixtures only, not a second ML dataset
or a PyTorch model execution. All 39 notebook code cells compiled and its schema,
unique cell IDs, empty outputs and per-code-cell Markdown guides passed checks.

## Executable tests prepared but NOT_RUN locally

The PyTorch verification cell will check actual model construction, every named
parameter shape/count, intermediate dimensions, finite raw logits, attention
score/context against an independent einsum reference, normalized weights and
the declared residual path. Conv/Linear forward hooks plus observed attention
shapes must reproduce the analytical dominant MAC count.

Gradient tests backpropagate one artificial cross-entropy loss without an
optimizer or parameter update. Every trainable tensor must have a connected
finite gradient, and JCT local/global/gate groups must receive a nonzero total
gradient. No requirement incorrectly forces every gradient element to be
nonzero. Parameter values are compared before/after; fixture BN buffers are
discarded and fresh model instances are produced afterward.

Controlled gate fixtures check neutral weights, input-dependent weights,
normalization/range, convex means and local/global one-hot endpoints. A B,8,5
Transformer-core fixture tests correct token/channel axes and permutation
equivariance without PE, avoiding the accidental L=C=8 ambiguity. The absence
of PE is an explicit potential limitation, not proof of recovered author design.

When the Stage3 Dataset class is defined, temporary artificial NumPy files
exercise that same Dataset/DataLoader class and model input contract; otherwise
the interface check is NOT_RUN. This does not replace real-scenario loader
checks. An optional CUDA smoke test compares fresh CPU/GPU fixture logits only
when CUDA is available. Optional statuses are separate from core test status.

None of those PyTorch checks, actual logits, adaptive weights, gradients or
training results has been executed/verified in the local environment. No
architecture runtime JSON is prepopulated. Local evidence is in
`stage5_local_verification.json`; future target-runtime reports are generated
only by successfully executing S5.7/S5.8.

## Pending review and later work

1. Review the stated unreported choices, especially r/gamma, no PE/dropout,
   one-Norm residual interpretation and local convolution depth/activation.
2. On eventual Kaggle execution, verify all PyTorch unit tests, runtime counts,
   Dataset/DataLoader and optional GPU statuses against the existing stack.
3. Obtain/run the real o1b_28 data pipeline; actual identity/rays/distributions,
   supported dependencies and full end-to-end execution remain pending.
4. Stage6 must be separately approved before adding the reported SGD/LR/batch/
   epoch/loss settings and independent validation/test protocol. No training or
   accuracy comparison with Figure8 has been attempted here.

The same notebook and approval workflow are preserved. No Ghost-JCT,
pretraining, classifier selection or full multi-stage network is implemented.

Checked notebook SHA-256: `62f5b135b294050d5453e21450ec40edd2c67c7d94e91d65550631fd3241b677`.
