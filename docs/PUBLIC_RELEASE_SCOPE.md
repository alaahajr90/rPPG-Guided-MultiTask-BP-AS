# Public source release scope and privacy

This is a **code-only** public release. The user-supplied source archive is selectively imported; the archive itself and its logs, compiled bytecode, backups, generated results, medical labels, cache arrays and participant-level predictions are never committed.

### Safe source inclusion

- Stage 2: selected `stage2/` source `.py` (12 files, including runtime); no refit script.
- Stage 3: selected `stage3_paired_study/` P4 source `.py` (17 active/referenced files, including the transparent held-out evaluation source). `stage3/` and `stage3_E0_backup_*` from the archive are not used as P4.
- New documentation, provenance hashes, a data-free test suite and P4 execution wrappers.

### Not distributed

- Participant identifiers in split manifests, individual recordings or facial images, protected clinical labels, reference outcomes, individual predictions.
- Checkpoint tensors, HDF5, NumPy arrays, caches, run logs, `.pyc` files and archived ZIP contents.
- The completed test results or reference-labeled held-out CSVs. Numerical values shown in README are aggregate manuscript values.

### Security and rights caveats

- The original source contains historical absolute Linux paths and some identifiers/checksum literals; these are source artifacts, not runnable Mac paths. **Review them before making any other distribution**.
- Existing Git commit history remains public, even after a working-tree update. This patch does not rewrite history.
- No code license is granted by this patch. Select a license only after rights review; public GitHub visibility alone is not an open-source license.
- The user must inspect `git diff --cached --stat` and run source tests before pushing.
