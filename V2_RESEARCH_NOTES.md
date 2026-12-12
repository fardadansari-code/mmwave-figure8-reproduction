# Version-two investigation backlog — no changes implemented

Preserve v1.0.0 before any new experiment. Version-one execution succeeded, but
the epoch-30 validation means and JCT advantage differ from Figure 8. The cause
has not been established; do not describe any item below as a diagnosed fault.

1. Audit unreported architecture/tokenization/feature-fusion choices against the
   complete paper and its diagrams; retain a reported/derived/assumed table.
2. Recheck original Figure 8 split/metric ambiguity and current-versus-legacy
   scenario equivalence. Keep physical measurements distinct from pooled inputs.
3. Inspect per-seed train/validation loss, accuracy, normalization/BN behavior
   and the large episodic validation drops without using test results to tune.
4. Confirm paper optimizer/initialization/batching details. Do not change them
   merely because alternative hyperparameters increase accuracy.
5. Propose and obtain approval for significant scientific or architectural
   changes. Give every controlled experiment a new tag/configuration and retain
   paired seeds and the independent test policy.

The purpose is a more faithful, evidence-based reproduction. An exact numerical
match cannot be promised from an underspecified paper or a changed dataset
representation. Never manufacture or manually reshape the experimental curves.
