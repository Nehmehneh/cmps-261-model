# Commit map: hashes before and after the 2026-11-15 history rewrite

On 2026-11-15 every commit message was rewritten to remove a `Co-Authored-By:` trailer
(`git filter-branch --msg-filter "sed '/^Co-Authored-By: Claude/d'" -- --all`), and the result was force-pushed.
This was a **message-only rewrite**: no file was added, removed or changed. Each rewritten commit has exactly the
same file tree as the commit it replaced (checked for all 32 commits; final tree
`462030114ef6960aad0717d83cb65b947aaa147e` before and after). Commit hashes changed only because a hash covers the
message.

The run records were **not** edited and still cite the original hashes. Use the table below to find the commit
with the same files today. The model SHA-256 hashes in `results/locked/manifest.json` are hashes of the files
themselves, so they are unaffected and still verify.

## Hashes cited in the records

| Original commit | Current commit | Commit | Cited in |
| --- | --- | --- | --- |
| `d3618575b9445434e8b0623c999e9acbc36c3cc9` | `1d33de5af8d8172c59d5794b9fb6aaa19a20d0bf` | Lock final models (approved); Phase 5 rerun and Phase 7 row for the locked set | `results/EVAL_UNLOCKED`; `results/final_eval/NOTES.md`; `results/final_eval/evaluation/summary.json` and `dryrun_tune/summary.json` (`git_commit`); notebook output (section 14) |
| `1eee1b93f10286e284fa6b81110cf8105c31d2c7` | `bc413641a70fb34779dba6918b0fb0b1bebda879` | Phase 3: ablations, limited fine-tuning, proposed locked models | `results/locked/manifest.json` (`git_commit_before_lock`) |
| `3e564f005e363c8c19786d86f2eb59c5250996f9` | `4df52eeeba83139ee7129f64982d0ff41f3f8109` | Phase 4 on real data: consensus boxes, Level 1 and Level 2 localizers | `results/phase4/NOTES.md`; `results/phase7/NOTES.md` |

## All commits (oldest first)

| Original | Current | Commit |
| --- | --- | --- |
| `06aab8a5` | `ba89385d` | Phase 0: common utilities, eval lock, reproduction and near-duplicate audit |
| `26a4ef4b` | `3735219f` | Phase 1: fair thresholds, calibration, bootstrap CIs |
| `329409db` | `42ae192c` | Environment update, split-match gate, Phase 2 label-target script |
| `8ebe24f8` | `3576eaf9` | Phase 4 localization scripts (synthetic tests only) + Phase 2 notes |
| `e73caf56` | `968d0081` | Phase 4: stop early without OOF probabilities; leakage notes; run order |
| `b6d8a5a1` | `ac28ca84` | Phase 5: failure analysis script (synthetic tests only) |
| `a472375b` | `e7d966bb` | Phase 6: split sensitivity script (synthetic tests only) |
| `e409d369` | `e662218c` | Phase 7: complexity benchmark script (synthetic tests only) |
| `32cb28e3` | `d49967b8` | Final report skeleton and results-driven LaTeX tables |
| `ceedaac3` | `ff651854` | Phase 0 on real data: rebuilt inputs, reproduction passed, near-duplicate audit |
| `63554556` | `05e95645` | Near-duplicate notes and r>=0.97 sensitivity check (Phases 1, 2, 4) |
| `38530a15` | `5c218ace` | Phase 1 on real data: OOF thresholds, calibration, bootstrap CIs |
| `52c23a65` | `9e9a659a` | Phase 2 on real data: majority / union / soft training targets |
| `3e564f00` | `4df52eee` | Phase 4 on real data: consensus boxes, Level 1 and Level 2 localizers |
| `00743889` | `90100e12` | Regenerate report tables after Phase 4 |
| `c198ce63` | `19cec9ad` | Phase 4 reference: location-prior baseline |
| `01a8602a` | `be3b37c2` | Fix localizer threshold-selection denominator; rerun Phase 4 |
| `41c52ec0` | `ba0eaf87` | Phase 5 mitigation: peak decoder on both localizers (before vs after) |
| `b987d0de` | `39a5a5d7` | Phase 5 on real data: failure analysis and decoder mitigation notes |
| `6e063e7e` | `b4e40f75` | Phase 5 notes: correct quoted AP range of other quality quintiles |
| `ae5a3f60` | `c738d91f` | Phase 6 on real data: split sensitivity (5 train/tune splits) |
| `8389d9fa` | `ba6f3e96` | Phase 7 on real data: complexity table (mains power) |
| `1eee1b93` | `bc413641` | Phase 3: ablations, limited fine-tuning, proposed locked models |
| `d3618575` | `1d33de5a` | Lock final models (approved); Phase 5 rerun and Phase 7 row for the locked set |
| `408107e6` | `74580dff` | Phase 8: final evaluation of the locked models (evaluation split, run once) |
| `411d4e25` | `cb4da286` | Report text: full prose in main.tex, new tables/macros, 4 figures |
| `07b52c79` | `a37bf50a` | Report: move ablation and decoder-selection tables to an appendix |
| `10731f0b` | `e18c0d94` | Notebook: rebuild in phase order, read from results/, executed top to bottom |
| `15ee3c91` | `b13a85ef` | README: final results (evaluation split), full reproduction order, folder guide, data terms, limitations |
| `e98480e1` | `05a2720c` | Add make_release.py: package the locked models (hash-checked) into dist/locked_models_v1.zip |
| `6d002561` | `114cfb92` | Fill in the GitHub repository URL (README, report \githuburl); regenerate tables |
| `4475d764` | `e43a06dd` | Fix download_data.py for the flat data/png512 + _meta.csv layout; add --check |
