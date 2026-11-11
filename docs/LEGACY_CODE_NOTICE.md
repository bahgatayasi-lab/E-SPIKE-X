# Legacy scripts — DO NOT use as final experimental reproductions

The root `code/espikex_deterministic_7months_colab_journal.py`, `code/espikex_probabilistic_7months_colab.py`, and exported notebooks were written for the earlier ASOC/Measurement configurations. They reference earlier alignment, normalization, train/test divisions and experiment variants. The final paper instead uses the corrected common cohort, strict history/targets, independent new-month test, trained checkpoints, and locked controller.

These files are retained to support **historical provenance**, not because they reproduce v0.14/v0.15.1. Moving or deleting them may break old citations and audit trails. Before publishing refreshed runnable code, stage exact source files from the Drive archives, verify hashes against frozen runs, run historical reproduction tests, and document dependency versions and commands. Do not label unverified copies as the training code of the final manuscript.
