# V2 diagnosis and proposed first controlled change

Date: 2026-12-12. These are executed diagnostics and a candidate for review.

**Follow-up approval:** the user approved the tail policy and one-seed,
three-architecture pilot. The approved implementation and execution instructions
are now in [../v2/README.md](../v2/README.md). The proposal below is retained as
the evidence reviewed; actual V2 GPU pilot results remain pending.
The approved notebook, data, V1 results/checkpoints, main branch and v1.0.0 tag
are preserved. Numerical reproduction of the paper is not established.

## BatchNorm is not the main explanation

The user's Colab diagnostic reproduced all 15 frozen epoch-30 validation
accuracies. Fitting only temporary BN buffers from training activations changed
the five-seed mean as follows:

| Architecture | Original validation | Recalibrated diagnostic | Change (pp) |
|---|---:|---:|---:|
| CNN | 57.9776% | 58.0230% | +0.0455 |
| Transformer | 59.2041% | 59.1179% | -0.0862 |
| JCT | 58.0296% | 58.4271% | +0.3975 |

These changes cannot explain the approximately 12.5-19.2 percentage-point gaps
against the paper's visually estimated final values. Recalibration is not adopted.
Original report bytes/provenance: `reports/v2_bn_audit_20261212T183536Z_fe31ece6/`.

## The saved inputs contain useful information

The user supplied a private ZIP of only the original inputs, labels and split
indices. All three hashes match frozen V1. Raw arrays/ZIP remain outside Git.
No different scenario, channel generation or preprocessing was introduced.

Exact Euclidean 1-nearest-neighbor classification using all 341,794 training
examples achieved **85.9497%** on the first fixed 16,384 validation indices.
Training-majority classification on that subset was 11.8896%; pooled argmax
matched the target four-beam group on 90.6067%. No exact duplicate training
feature vectors or zero-distance validation neighbors were found.

This is not a fair fourth neural architecture, a physical-label verification,
or a Bayes-ceiling estimate. Nearby users can cross this saved random split;
1-NN benefits from that setting. It shows useful information in the saved inputs
that the current networks do not fully exploit. No test examples or metrics
were used. See `input_information_audit.py` and
`reports/v2_input_information_audit.json`.

## A two-sample final minibatch can destabilize learned weights

341,794 training examples at batch size 32 and `drop_last=False` produce 10,681
full batches and a final batch of **two**. The approved CE correctly averages
within each minibatch. Each final-batch observation therefore has 16 times the
direct averaging coefficient of a full-batch observation, before accounting
for different activations and gradients. This is an implementation sensitivity,
not an incorrect CE formula.

Local CPU probes used frozen epoch-30 checkpoints, architectures CNN/Transformer/
JCT, initialization seeds 42/45, and exact saved order seeds for epochs 19/26/30.
Every probe began from an independent copy. The 36 SGD updates used the original
lr, optimizer and loss; evaluation used the fixed 16,384 validation examples.

For Transformer seed 42 with the epoch-19 tail, a parameter-only update reduced
validation by **48.175 pp**, while a BN-buffer-only update changed it by
**+0.806 pp**. Their combined update changed it by **-47.260 pp**. JCT seed 45
also showed large parameter-driven drops; CNN was much less sensitive.

The order seed was checked against the actual CSV. Native PyTorch DataLoader/
RandomSampler reproduced the order, including DataLoader base-seed consumption.
No source checkpoint was rewritten. See `tail_step_probe.py` and
`reports/v2_tail_step_probe.json`.

**Limit:** these are counterfactual updates to epoch-30 weights, not a replay
of historical epoch-19/26 states. They demonstrate a strong instability mechanism,
not the precise cause/magnitude of every historical drop or the entire CNN gap.

## Review candidate: rebalance only the last two minibatches

The candidate retains nominal batch size 32, the exact shuffled sample order,
every example once, and the number of optimizer updates. When a final remainder
is smaller than half the nominal batch size, repartition the final two batches
approximately equally. For this dataset, only **32+2 becomes 17+17**.

This is an **unreported implementation choice**, not a paper rule. Standalone
code `candidate_tail_sampler.py` is reviewable but not imported by the notebook.
Adoption requires user approval.

A matched probe compared 32+2 versus 17+17, with the same 34 ordered training
examples, same initial epoch-30 weights, and two original SGD updates per arm.
Across seeds 42/45 and order epochs 19/26, validation changes from baseline were:

| Architecture | Original 32+2 range (pp) | Candidate 17+17 range (pp) |
|---|---:|---:|
| CNN | -0.244 to +0.751 | -0.201 to +0.684 |
| Transformer | -41.980 to -19.348 | -1.538 to +1.581 |
| JCT | -39.478 to -0.159 | +0.092 to +8.362 |

This adds 48 temporary SGD steps: **84 bounded diagnostic updates total**, zero
complete epochs. It does not establish full-training stability, convergence,
final accuracy or successful reproduction. No production parameters changed.
See `tail_batch_candidate_probe.py` and
`reports/v2_tail_batch_candidate_probe.json`.

Index-only unit tests passed 15 sequential cases and six shuffled DataLoader
cases, invalid-configuration rejection, exact order/coverage without duplicates
or omissions, and unchanged update count, including training length 341,794.
See `test_candidate_tail_sampler.py` and
`reports/v2_candidate_sampler_unit_tests.json`.

## Additional architectural limitation remains unresolved

Artificial impulses at interior positions 4/6/8/10 produced the same predicted
class for each of the 15 frozen models, with maximum logit differences below
0.000029 in float32. These are unit fixtures, not physical measurements or
DeepMIMO samples; no labels are assigned to them.

This illustrates symmetry on a controlled family: local convolutions,
unpositioned attention and GAP can discard absolute location of translated
interior patterns. It is not a measured real-channel error ceiling. Table I
explicitly uses GAP; replacing it or adding positional encoding would require
a separate architectural assumption and approval. Neither is adopted or proposed
at this point. See `position_sensitivity_fixture.py` and its report.

## Recommended next action, pending approval

Adopt only the reviewed tail policy in a separately identified V2 protocol,
identically across architectures. Record actual batch sizes and per-epoch
maximum gradient norm, and verify sampler/resume behavior. Then run a single-seed
30-epoch validation pilot from scratch before authorizing another five-seed full
experiment. A three-epoch pilot would miss the later instability. Keep held-out
test evaluation disabled during diagnosis.

This addresses a demonstrated instability mechanism; it does not promise the
paper's accuracy. Unreported architecture/optimization choices, Figure 8 split
ambiguity and legacy/current scenario equivalence remain unresolved.
