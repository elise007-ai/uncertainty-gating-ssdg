# D36_PREREGISTRATION_S46.md — D-36: checkpoints chosen without test images, the threshold range, and every labeled domain. REGISTERED 2026-12-12 (S46)

The owner also allowed further experiments ("if you have to add more experiments you can consider adding them", 2026-12-12). D3 (no gate with the other Prostate labeled domains) and Stage M (boundary calibration of the saved teachers) are added on that basis.

Status: **REGISTERED on 2026-12-12, before any D-36 training.** The owner approved the scope: "CPU work + one server round" (2026-12-11) and "go with stage D as proposed" (2026-12-12). Both registration conditions now hold:
- the owner approved this text, with addenda A1, A2 (the factor-5 bound) and A3 ("1. yes", 2026-12-12);
- trainer v13 passed its CPU checks and the server identity check, rule 0.1 (addendum A3).

From here the text above is frozen. Any change is a dated addendum, written before the data it concerns.

Step 0 is an inventory and trains nothing, so it may run before registration. No D-36 number exists anywhere.

## Why (BSPC decision of 2026-12-09, Reviewer 1, second report)
The rejection rests on three general reasons: checkpoint selection on the test set, length, and hyperparameter effects that are not made clear. It also asks three questions. The questions that new runs can answer:
1. **Checkpoint.** Do the gate comparisons hold when the checkpoint is chosen without test images? The checkpoint is chosen on a labeled validation split of the labeled domain, and also read at the last iteration and with the final SWAD average.
2. **Threshold.** τ = 0.80 was fixed on all four benchmarks and never tuned. Does the threshold gate's result depend on that value? Tested at τ = 0.70 and 0.95.
3. **Acceptance curves.** For every gate, including no gate and the oracle: the share of pixels each gate accepts, per domain, and the share of accepted pixels whose pseudo-label is correct, logged through training.
4. **The labeled domain.** On every benchmark, our labeled domain is the one with which SynFoC's methods score highest (S45c, E-100). Three questions follow:
   - Does the evidential gate still match the threshold gate when the labeled domain gives a weaker teacher?
   - Does the oracle's gain grow there?
   - Does a target vendor's Dice follow its spectral distance from the labeled vendor? (This is the BIDMC question.)
5. **Boundary metrics.** HD95 and ASD at every evaluation. Boundary calibration is measured on the saved teachers (Stage M).

## Step 0 — inventory (no training, no GPU)
`inventory_s46.py` lists every training and test image of the four benchmarks as the dataloaders list them: `glob('*.png')`, sorted, with the BUSI pairing and its 80/20 order split. For each image and mask it records the byte size and sha256. It checks that the training counts equal the trainer's `domain_len`:
- Prostate [225, 305, 136, 373, 338, 133];
- Fundus [50, 99, 320, 320];
- M&Ms [1030, 1342, 525, 550];
- BUSI [350, 168].

It also reports the name patterns of each domain. It decodes no image. The server also reports the run-directory size and free disk (runbook S46a).

## Validation split (rule fixed now, before any name of Fundus, M&Ms or BUSI is seen here)
- **Where.** Every domain of every benchmark, since each one is labeled in some D-36 run. Only training folders are split. Test folders are untouched.
- **Group (subject key).**
  - Prostate: the name's prefix before the first `_`. S06 found that the slice names carry per-site sequential case numbers (`<case>_<slice>.png`).
  - BUSI: the image, with its masks. The dataset carries no subject key.
  - Fundus and M&Ms: the subject key is fixed from the Step 0 names before any training, as a dated addendum to this file. If the names carry none, the group is the image, and the text says the split is at image level.
- **Selection.** Order a domain's groups by sha256(`"12345:" + dataset + "/" + domain + "/" + group`), ascending. Here dataset is the trainer's `--dataset` value (prostate, fundus, MNMS, BUSI) and domain is the domain's folder name as the dataloader names it (for example RUNMC, Domain3, vendorD, malignant). Take groups in that order until they hold at least ceil(0.10 × n) of the domain's n training images. At least one group is always taken.
- **Use.** In a run whose labeled domain is domain k, the validation images of domain k leave both pools. The labeled indices are drawn by `select_labeled_idxs` (run seed) from the sorted list without them. The validation images of the other domains stay in the unlabeled pool, where no label of theirs is read.
- **Frozen** as `val_split_s46.json` (names and image sha256), built here from the inventory by a reader with assertions. It ships with the trainer, and its hash is recorded in the package record.
- **Disclosure.** The validation labels are labels of the labeled domain, used only to choose a checkpoint. The text gives their count per domain next to the labeled count.

## Trainer v13 (a copy of v12; with every new flag at its default it is v12)
- `--val_split <json>` (default off):
  - evaluates the validation images every `--num_eval_iter` iterations and logs `[val]` lines (Dice per class, HD95, ASD);
  - keeps `best_val.pth` (student and EMA teacher) at the first evaluation that reaches the highest mean validation Dice;
  - the validation loader gets its own `torch.Generator`, so it draws nothing from the global random stream.
- ASD is added to each test evaluation line. HD95 is already there. Both use medpy, with an empty prediction scored 100, as now.
- `--log_accept 1` (default 0) logs, per domain of the unlabeled images in each logging window:
  - the share of pixels the gate accepts, outside the pasted labeled box;
  - the share of accepted pixels whose hard pseudo-label equals the ground truth.

  This is for logging only. The oracle gate already reads these labels.
- `--conf_thresh τ` (default 0.80) replaces the constant 0.80 at its three uses in trainer v12 (sha256 915347736f4855da): lines 1432 and 1443 (the DEviS-threshold and softmax heads) and line 1554, the gate of `--method fixmatch`, which is the threshold gate of every D-36 run.
- Every other line is v12's. Trainer v13 is sha256 12170d835b687166 (2,295 lines). Its accept sums are float64. The package builder asserts, flag by flag against each held `run_config.json`, that a D-36 line equals the line of the matching v18 run, except for the flags named in the run list.

## Runs (162 trainings; every run uses `--val_split` and `--log_accept 1`)
Arguments for each run:
- the `make_jobs_rev.py` line of its benchmark (labeled counts: Prostate 20, Fundus 20, M&Ms 5, BUSI 64);
- the flags of its gate, as in D-35: `--method fixmatch`, `--method daep`, `--method percentile_gate --pg_keep_frac 1.0` or `--method oracle_gate`;
- `--resume off`;
- seed 1337, 42 or 2024;
- the flags of its stage, below.

Names: `v19<stage>_<ds>_<gate>[_tau<τ>]_lb<k>_s<seed>`.

| Stage | Labeled domain | Gates | Runs | Days* |
|---|---|---|---|---|
| A | ours (Prostate RUNMC, Fundus Domain3, M&Ms vendorD, BUSI malignant) | threshold, DAEP | 24 | 2.3 |
| B | ours, Prostate and Fundus | no gate, oracle | 12 | 1.3 |
| D1 | the 12 others (Prostate 5, Fundus 3, M&Ms 3, BUSI 1) | threshold, DAEP | 72 | 8.0 |
| D2 | the 5 other Prostate domains | oracle | 15 | 2.1 |
| C | ours | threshold at τ = 0.70 and τ = 0.95 | 24 | 2.3 |
| D3 | the 5 other Prostate domains | no gate | 15 | 2.1 |

\*Days at four runs at a time, from the measured median hours per run at four or five concurrent jobs: Prostate 13.2, Fundus 7.8, M&Ms 11.3, BUSI 4.9.

Total for A, B, D1, D2 and C (147 runs): 1,539.6 run-hours, that is 384.9 hours at four at a time, about 16.0 days. D3 adds 198.0 run-hours (2.1 days): 162 runs, 1,737.6 run-hours, about 18.1 days.

Order of launch, in two phases. The owner asked on 2026-12-12: "can we first run one run of seed to confirm the results then after analyzing we run the rest of the seeds".
- **Phase 1:** seed 1337 of every arm, in the order A, B, D1, D2, C, D3. That is 54 runs, 579.2 run-hours, about 6.0 days at four at a time.
- **Phase 2:** seeds 42 and 2024 of every arm, in the same order. That is 108 runs, 1,158.4 run-hours, about 12.1 days.
- The pause between the phases is the length of one analysis session.

**The Phase 1 analysis is a check of the runs, not a reading of the results.** Fixed now:
1. **What is checked, per run:**
   - rule 0: the v13 hash, no resume, no labeled index in the validation set, and the registered `val_split_s46.json` hash named in the `[val]` lines;
   - the `[val]`, `[accept]` and ASD lines present at every evaluation, with every share inside [0, 1];
   - the R-34 and non-finite flags;
   - the run time and the disk use, which re-estimate Phase 2.
2. **What is shown:** a one-seed table of test Dice at the validation-chosen checkpoint, the last iteration and the final SWAD average. It is labeled "seed 1337 only, descriptive". No reading rule is read on it.
3. **What decides Phase 2.** Phase 2 launches the Phase 1 lines unchanged, with only `--seed` and the name changed.
   - It is held back only for a **code fault**: a check of step 1 that fails because of the trainer, the job list or the split, and not because of what training produced.
   - A fault is fixed in a new trainer version and filed as an E. Every Phase 1 run that the fault touched is trained again under the fixed version in a fresh folder, and only then does Phase 2 launch.
   - A collapse (R-34) is a result, not a fault, unless a code fault caused it, so it does not hold back Phase 2.
4. **What the seed-1337 values can never do:** drop, add or change an arm, a flag, a seed or a reading rule. If the owner stops after Phase 1 for any other reason, such as server time, the text reports the 54 runs as one seed and descriptive, and reads no rule.
5. **If the server must stop early inside a phase,** stages are dropped from the end of that phase's order. The rules are read only on arms that have all three seeds.

**Stage M** (no training; GPU evaluation only). The measurement harness runs on the EMA teacher saved in `best_val.pth` of every finished run. It reports:
- band AUROC, as now;
- ECE over all pixels;
- ECE within the boundary band. The band is ground-truth distance ≤ 5 px; 15 equal-width bins; confidence is the maximum softmax; a pixel is correct when its argmax equals the ground truth; values are pooled over the test pixels of each vendor.

The text calls the last metric "boundary-band ECE". No definition of BA-ECE, SPACE or BUC could be found (S46 search), so none is computed under those names. The closest defined metric is the boundary ECE of Xiao et al. (arXiv:2508.08705, 2025), which restricts ECE to a band built from the ground truth.

## Integrity (rule 0)
1. **v13 equals v12 at its defaults.**
   - A CPU checker (`check_v13_diff_s46.py`) asserts that trainer v13 (sha256 12170d835b687166) minus its marked `# >v13` … `# <v13` regions, with the three `args.conf_thresh` uses set back to `0.80` and the one `elif` line of the labeled draw set back to `if`, equals v12 line for line. Each region may hold only definitions, imports, parser lines, new names and branches guarded by a new flag (S46: 22 regions, 278 lines).
   - On the server, the four-run identity smoke of addendum A2 (v12 twice, v13 at its defaults twice, interleaved, same seed), read by `check_runs_d36_s46.py identity` under the six conditions written there. It replaces the three-run check first written here, which S46b could not carry out (A2).
   - If either check fails, nothing is launched.
2. `run_config.json` shows the v13 hash and no `resume_events`. `split.json` shows no labeled index inside the validation set. The `[val]` lines name the registered `val_split_s46.json` hash.
3. **Failures.**
   - R-34 after 20 % of iterations means DEGENERATE.
   - More than 1 % non-finite iterations means UNSTABLE.
   - A run that does not finish is a failure, as in D-35. A relaunched run starts again from iteration 0 (R-96).
   - **Stages A, B and C.** An arm with a failed run is not read on that benchmark, and its pairs are reported per seed (the D-35 rule).
   - **Stage D.** With a weak labeled domain, a collapse may be the result itself. A DEGENERATE run is therefore kept at its measured Dice, and the count of such runs is reported per arm. Each Stage D rule is also read without the pairs that contain a DEGENERATE run, and both readings are stated. UNSTABLE and unfinished runs are left out of both readings and reported.

## Checkpoints
- **Primary: the validation-chosen checkpoint.** This is the student at the first evaluation that reaches the highest mean validation Dice. Its test Dice, HD95 and ASD come from the test evaluation line of the same iteration.
- Every rule is also read at the last iteration and with the final SWAD average.
- The test-chosen best checkpoint is reported only to link to the earlier tables, and never as a result.

## Reading rules (read exactly as written)
All rules use the criterion of §4.4, per benchmark, on Dice at the primary checkpoint:
- above iff paired t p < 0.05 and Δ ≥ +0.5;
- below iff p < 0.05 and Δ ≤ −0.5;
- otherwise within seed noise.

Each verdict carries Δ, p, the exact sign test, the 90 % CI, TOST at ±0.5, the MDE, and the Holm-adjusted p over the benchmarks of that rule. "Equivalent" is used only if TOST p < 0.05.

1. **A. DAEP minus threshold**, on our labeled domain, on four benchmarks, paired by seed (n = 3).
2. **B. Oracle minus threshold** and **no gate minus threshold**, on Prostate and Fundus (n = 3). The threshold runs are those of Stage A.
3. **D. DAEP minus threshold over every labeled domain**, paired by labeled domain and seed. This includes the Stage A runs. Pairs: Prostate n = 18, Fundus 12, M&Ms 12, BUSI 6. The Δ of each labeled domain (n = 3) is descriptive.
4. **D. Oracle minus threshold over the six Prostate labeled domains** (n = 18).
4b. **D. No gate minus threshold over the six Prostate labeled domains** (n = 18; the RUNMC pairs are those of Stage B).
5. **Transfer follows spectral distance (Prostate).**
   - For each ordered pair (labeled vendor i, target vendor j ≠ i), take the test Dice of the threshold gate on j, averaged over seeds. That gives 30 pairs.
   - Compare it with the S06 Fréchet distance on the low-frequency profile bins, `pairwise.frechet_low` in `spectral_distances.json`. That file is held, and nothing new is computed.
   - The statistic is Spearman ρ. Its p value comes from a Mantel permutation test that permutes the six vendor labels jointly, over all 720 permutations.
   - "Follows" iff ρ < 0 and p < 0.05.
6. **C. Threshold at τ minus threshold at 0.80**, for τ = 0.70 and for τ = 0.95, on four benchmarks (n = 3). Two quantities are descriptive:
   - the τ with the highest mean validation Dice on each benchmark, and its test Dice;
   - DAEP minus the threshold at that τ.
7. Descriptive only:
   - the acceptance curves (share accepted, and its precision) per domain and window, for every gate;
   - HD95, ASD and the Stage M values per arm;
   - best minus last, and validation-chosen minus last;
   - the table per labeled domain, next to the published SynFoC values for the same labeled domain;
   - the R-34 counts per arm;
   - the oracle gain (oracle minus threshold) against the accepted-pixel precision of the threshold teacher, over the six Prostate labeled domains (Spearman, n = 6).

## Expectation (R-68; an expectation, not a rule)
- **Rules 1 and 3:** within seed noise on every benchmark. Yardstick: Table 4 (DAEP minus threshold, test-chosen checkpoint, three seeds per benchmark), within seed noise on all four benchmarks.
- **Rule 2:** the oracle above the threshold on at least one benchmark, and no gate within seed noise on both. Yardstick: Table 6, three seeds each.
- **Rule 4:** no expectation of size or sign.
- **Rule 4b:** no expectation. With our labeled domain no gate is within seed noise of the threshold (Table 6, three seeds per benchmark), but a weaker teacher sends more wrong pixels through an ungated loss, and the sign of that effect is not known.
- **Rule 5:** ρ < 0. Yardstick: the published SynFoC FixMatch per Prostate labeled domain, one run per domain, from another codebase. Its average is 10.20 with BIDMC labeled and 81.69 with RUNMC labeled.
- **Rule 6:** no expectation. τ has never been varied in this testbed.
- An expectation that fails is filed as an E in the adjudicating turn.

## What each outcome means for the text (fixed now)
- **The tables.** The main tables move to the validation-chosen checkpoint, with last and SWAD next to it. The test-chosen values leave the main text.
- **Rules 1 and 3 within seed noise:** the null holds without test-set selection and over every labeled domain. The S45c scope sentence is replaced by the result under the full protocol.
- **Rule 3 above or below on a benchmark:** the gate result depends on the labeled domain there. It is reported per labeled domain, and the general claim is narrowed wherever it occurs.
- **Rule 4 above:** "gating can help" holds across labeled domains. **Within seed noise:** the gain of the oracle is scoped to the labeled domains where it was measured.
- **Rule 4b below** (no gate below the threshold): the threshold's removal pays when the teacher is weak; §5.3's "rests on convention" sentence reports the measured benefit, scoped to Prostate. **Above:** the removal costs Dice there, reported with its numbers. **Within seed noise:** reported; §5.3 unchanged.
- **Rule 5 met:** the BIDMC paragraph reports that transfer follows spectral distance from the labeled vendor. **Not met:** this is reported, and the paragraph says that spectral distance does not explain transfer.
- **Rule 6 above or below:** τ = 0.80 is not neutral there. The text reports the effect and states that τ was fixed a priori. **Within seed noise:** the result does not depend on τ over 0.70 to 0.95.
- **A comparison not read (rule 0):** it answers nothing on that benchmark. It is reported as such, with no replacement run.

## Abort / do not launch
- DISK LOW, a hash that differs, or a failed identity check (rule 0.1): do not launch.
- A smoke run that fails: stop before the launch.
- A run that fails: it is reported under rule 0.3, and the other runs continue.

## What enters the paper, and when
Nothing enters the paper until four things exist: the held sendback, a facts file, a reader whose assertions are written before the numbers are read, and an adjudication (N-62). The resubmission is a new manuscript. It is built as new layers over S45c and shortened to the length the target journal allows.

## Addendum A1 (2026-12-12, before any training): Step 0 results and the subject keys
Source: `BSPC_sendback_S46a_20261212.tgz` (sha256 ad8d2ddfaf6eb511). It was run with `inventory_s46.py` v1 (9aaf1455900c07b7), whose self-test passed on the server.
- **Counts.** All 16 domains equal the trainer's `domain_len`. All 15,786 image and mask files were hashed, with 0 problems.
- **Subject keys, fixed now:**
  - **Prostate:** the prefix before the first `_`.
    - The names restart at `00_` in each folder, so train and test reuse names.
    - The S06 volume match (`prostate_spacing_index.json`) shows the train and test volumes of every site are disjoint (0 shared).
    - It also shows that every training case maps to one volume.
  - **M&Ms:** the first three digits of the six-digit name.
    - Train and test never share them.
    - A group holds 5 to 27 slices.
    - Reading the three digits as a subject is an inference from this structure. The names carry no patient ID to check it against.
  - **Fundus and BUSI:** the image.
    - No Fundus subject key occurs twice in a training folder (Domain2 `G-12-L`: 99 keys, each once).
    - BUSI names carry no subject.
- **Byte-identical images found.** These come from the datasets as distributed, not from our code.
  - **BUSI:** `malignant (145).png` (malignant training, dataloader index 51) is byte-identical to `benign (433).png` (benign test). Their masks differ.
    - Every earlier BUSI run trained on this test image. It was a labeled image in seeds 1337 and 2024; the held `[seed_split]` lines list index 51. In seed 42 it was unlabeled.
    - It is 1 of the 87 benign test images.
  - **M&Ms vendorC:** five training slices, `010241`–`010245` and `011241`–`011245`, are byte-identical in pairs.
  - **M&Ms, between domains:** twelve vendorB training slices (`0110xx`, `0112xx`) equal vendorC training slices (`0360xx`, `0362xx`). These are training images only, and none is a test image.
  - There are no train/test duplicates within any other domain.
- **Two rules added** (`build_val_split_s46.py` v1, 8ccee2c129af8b14):
  - (a) A training image byte-identical to any test image leaves both pools of every D-36 run. This applies only to malignant index 51.
  - (b) Subject keys that share a byte-identical training image within a domain form one group. This applies only to vendorC `010`/`011`.
- **Split frozen:** `val_split_s46.json` (29270686ae2af93e). All its assertions hold. Validation shares are 10.0–16.9 %.
  - Prostate holds out whole patients. UCL's validation set is one patient (16 slices), and BIDMC's and HK's are two patients each.
  - Fundus Domain1's validation set is 5 images.
  - Every domain keeps at least 45 images for the pools, against the 5–64 labeled images it needs.
- **Added to Stage M:** BUSI benign test Dice with and without `benign (433).png`, on the saved teachers of the earlier BUSI runs and of D-36. Descriptive only. The text discloses the duplicate wherever an earlier BUSI number appears.

## Addendum A2 (2026-12-12, before any D-36 training): the S46b identity smoke, and rule 0.1 rewritten
**What arrived (S46b sendback, 25 parts, filed in `s46b/`).** Sections 0–2 of RUNBOOK S46b ran. Section 3 did not.
- The first line of section 0 printed `12170d835b687166` where the runbook expected the v12 hash and said to stop. Trainer v13 was already installed when section 0 started. The next line then kept that file as the "v12 copy".
- All three identity runs therefore ran trainer v13: each `run_config.json` records `script_sha256` 12170d835b687166. `check_runs_d36_s46.py identity` returned FAIL for that reason, and the runbook stopped as written. No D-36 run exists.
- Every other part-1 file matches its bracket: the 11 installed hashes, both compile checks, both self-tests and the ramp test.
- Both GPUs held memory before anything started (GPU 0 4,683 MiB, GPU 1 18,049 MiB), as they did at Step 0. `job_runner.py` refuses a GPU above 1,500 MiB, so section 3 and Phase 1 cannot start as written until that is settled.
- The sendback also carries `console_logs/E1`, a thesis experiment. It is not read for BSPC.

**What the three runs do show.** Three runs of one code (v13 at its defaults, Fundus, threshold gate, seed 43, `--deterministic 1`):
- the same `split.json` and the same arguments;
- the six schedule and gate-statistic fields of the iteration lines (`cw`, `w_mean`, `w_min`, `U_ale`, `U_epi`, `S_mean`) equal to the last digit;
- every other logged number differs between runs. The largest difference between any two runs is 0.0028 on the iteration-line losses, 0.0082 on a test Dice, 0.0024 on an epoch average Dice and 3.18 on an HD95. The GPU is not bit-exact under this code even with `--deterministic 1`.

These runs say nothing about v12 against v13. The S46b rule, which compared v13 with v12 run-to-run spread, cannot be read on them.

**Rule 0.1, rewritten before any v12-against-v13 run exists.**
- **Runs.** Four 20-iteration Fundus threshold-gate runs, seed 43, on GPU 0, in the order v12, v13, v12, v13 (`identity_D36.sh`). The v12 trainer is copied from the code folder of a held run, `v18J_fundus_fixmatch_ramp10_s1337`, whose copy has the v12 hash in the held S43 manifest. The script checks both hashes itself and exits before training if either is wrong.
- **PASS needs all six:**
  1. the trainer hashes;
  2. the same `split.json` in all four runs;
  3. the same arguments apart from the run name, with the three v13 flags at their defaults;
  4. the same logged numbers by name and count;
  5. the six fields above within one unit of their last printed digit in all four runs;
  6. per family, every v12–v13 difference at most five times the same-code maximum measured above: 0.014 for losses, 0.041 for Dice, 0.012 for epoch averages and 15.9 for HD95.
- **Why five.** A maximum taken from three runs underestimates the true spread, and the rule must not fail v13 for GPU noise. The factor is a judgment, fixed here before the data it is read on.
- **What it can and cannot detect.** It detects a changed split, changed arguments, a changed schedule, a crash and a large drift. It cannot detect a change smaller than GPU noise, such as one extra draw from the random stream. That is covered by the CPU proof (`check_v13_diff_s46.py`): v13 minus its marked regions equals v12 line for line, and no region runs code that draws a random number unless a new flag is set.
- **Self-test.** The checker fails each planted fault: a wrong hash, a moved split, a set flag, a moved exact field and drift above the bound. Replayed on the three real S46b runs in all six role orders, it returns PASS every time.

## Addendum A3 (2026-12-12, before any D-36 training): the S46c sendback
**Rule 0.1 holds.** The four identity runs ran the right trainers: the v12 copy hashed 915347736f4855da and v13 hashed 12170d835b687166. `check_runs_d36_s46.py identity` returned PASS on the server, and returned PASS again here on the returned folders. Largest differences, against the A2 bounds:

| Family | v12 vs v12 | v13 vs v13 | v12 vs v13 | Bound |
|---|---|---|---|---|
| Losses | 0.004 | 0.0012 | 0.005 | 0.014 |
| Test Dice | 0.0079 | 0.009 | 0.0077 | 0.041 |
| Epoch averages | 0.0022 | 0.0037 | 0.0034 | 0.012 |
| HD95 | 1.24 | 10.89 | 9.48 | 15.9 |

The 12 schedule and gate-statistic numbers were equal in all four runs. The v12 vs v13 differences are no larger than the same-code differences. The HD95 spread between two runs of the same code (10.89) is larger than in S46b (3.18). HD95 at 20 iterations is unstable, and no rule reads it at that stage.

**Feature smoke: 12/12 PASS, rule-0 checks ALL OK on the server.** Read again here from the returned logs:
- every run names split 29270686ae2af93e, draws its labeled count, and has no labeled index in the validation or excluded set;
- every `[val]` line counts the registered number of validation images of its labeled domain (Fundus Domain1 5, BUSI malignant 17, M&Ms vendorA 105, and so on);
- the BUSI run labeled on benign removed the one test duplicate from its unlabeled pool, as A1 requires;
- `[accept]` behaves as each gate must. The oracle's precision is 1.0000 on every domain. No gate accepts every pixel at share 1.000. The threshold gate accepts almost nothing after 20 iterations at either τ, because no teacher pixel is yet that confident. DAEP gives soft weights of 0.42–0.50.

**Two things the sendback does not carry.** `collect_sendback_rev.py` packs only `log.txt`, `run_config.json`, `split.json` and `code/*.py`. So `split_v13.json`, `best_val.pth` and the copy of `val_split_s46.json` stayed on the server. The server check read them. Here they were checked through the log lines instead. The Phase 1 collector must also pack `split_v13.json` and `code/val_split_s46.json`. `best_val.pth` stays on the server for Stage M.

**A runbook deviation.** In section 3, the runner's first preflight failed (GPU 0 held 4,683 MiB). The smoke was then relaunched on GPU 0 only, one job at a time, past the busy-GPU check. The runbook said to skip section 3 in that case. The smoke results stand: they test code, and a smoke run reads no result. The memory belongs to another user's two training processes (`train_context_accuracy.py`, environment `uavdet`): 4,674 MiB on GPU 0 for 7.5 h and 18,040 MiB on GPU 1 for 10 h. They are not ours to stop.

## Addendum A4 (2026-12-12, after registration, before any D-36 training): GPU probes for the placement
The owner asked to measure peak GPU memory per run before Phase 1, "so we can have a optimal run" (2026-12-12). Another user's jobs hold memory on both GPUs (A3), so Phase 1 cannot use the planned four slots on two empty GPUs.
- **What runs.** `probe_gpu_d36_s46.py` trains 12 probes of 600 iterations at seed 43, named `v19probe_…`. Each is its Phase 1 line with only `--max_iterations 600 --num_eval_iter 200 --swad_start_iter 100 --swad_update_every 100 --seed 43 --save_name` changed, so every memory path of a full run runs once (test, validation, best_val.pth, the SWAD average, BN recalibration, the SWAD evaluation). Eight probes run one at a time on GPU 0, one per benchmark × {FixMatch, DAEP}. Then Prostate DAEP probes run two and three at a time on GPU 0, plus one probe on GPU 1 while the two run.
- **What is read.** Only memory (nvidia-smi every 2 s), seconds per iteration and evaluation time. No Dice, HD95, ASD or acceptance number of a probe is read, tabulated or reported. Probes are not D-36 runs and never enter a table.
- **Safety for the other user.** A probe starts only when its measured peak plus 2 GiB is free. If free memory on a GPU falls below 1 GiB, our newest probe there is stopped. The other user's processes are only read.
- **What it decides.** The Phase 1 placement (jobs per GPU, by benchmark) and the duration estimate. It changes no run, flag or reading rule above.

## Addendum A5 (2026-12-13, before any D-36 training): Phase 1 placement and run order
The S46d probes (A4; `out/INTAKE_S46d.md`) measured the peak GPU memory per job: Prostate 8,828 MiB, Fundus 4,750, M&Ms 3,511, BUSI 4,649. Another user's job holds about 18 GB of GPU 1, so beside it only one M&Ms job fits there. The owner asked for a scheduler that adds jobs while there is room, at most two per GPU (2026-12-13), and approved it ("yes", 2026-12-13).
- **Runner.** Phase 1 runs under `sched_d36_s46.py`, not `job_runner.py`. Every trainer command is the registered `jobs_D36p1.txt` line, unchanged, plus `--gpu`.
- **Admission.** At most two of our jobs per GPU. A job starts on a GPU only if total − used − (for each of our jobs on that GPU, its benchmark peak minus its memory now) ≥ its benchmark peak + 2,048 MiB. `used` is read from nvidia-smi and so includes the other user's memory. The check runs every 5 minutes and after every job end. If one of our jobs exceeds its benchmark peak, that peak is raised for later admissions.
- **Run order (changes "in the order A, B, D1, D2, C, D3").** The list order is kept, with one exception. GPU 0 does not take an M&Ms job while a job of another benchmark is still waiting, so the M&Ms runs go to GPU 1, where nothing else fits. Every run is independent (its own seed, split and folder), so the order changes no number and no reading rule.
- **Failures.** A failed run is recorded FAIL and is not retried or resumed, under rule 0.3. The other runs continue. Three runs that fail within 2 minutes of launch stop all further launches. A run folder that exists but is not complete is not relaunched. Any relaunch is a separate decision with its own runbook, from iteration 0 (R-96).
- **The other user.** The scheduler only reads their processes and never stops any process.
- **Records.** Each run's own peak memory is logged (`peaks_jobs_D36p1.csv`), so the probe peaks are checked on full runs, not assumed. The collector `collect_d36_s46.py` adds `split_v13.json` and `code/val_split_s46.json` to each run folder in the sendback (A3). `best_val.pth` stays on the server for Stage M.
- **Planning estimate, not a rule.** From the median hours per run: GPU 0 about 9.7 days (Prostate, Fundus, BUSI, two at a time); GPU 1 about 4.7 days (M&Ms, one at a time). Shorter if the other user's GPU 1 job ends.

## Addendum A6 (2026-12-20, after Phase 1, before any Phase 2 training): Phase 2 is Stages A, B and D1, in two batches
**Decision.** After Phase 1 (54/54 PASS, no code fault; `out/INTAKE_S46e_PHASE1.md`), the owner limited Phase 2 for server time: "go with A+B+D1, but you start with A+B first then we can get that results first then we continue with D1" (2026-12-20).
- **What runs at seeds 42 and 2024.** Stages A, B and D1: 72 runs. Stages D2, C and D3 (36 runs) are not trained at these seeds. These are the last three stages of the registered order (A, B, D1, D2, C, D3), so the cut follows the "dropped from the end of that phase's order" rule above; no arm is chosen or left out by its seed-1337 value.
- **Disclosure.** The decision was taken after the seed-1337 values had been seen and discussed with the owner (descriptive table, and a conditional assessment of what A+B and D1 would add). That is stated wherever the cut is described.
- **Batch a:** `jobs/jobs_D36p2a.txt`, Stages A and B, 24 runs, sha256 4f042bc36baf07fa. **Batch b:** `jobs/jobs_D36p2b.txt`, Stage D1, 48 runs, sha256 d6624103bee1bb50. Both are copied unchanged, in file order, from the registered `jobs_D36p2.txt` (3c493bd037c0c13d) by `tools/make_jobs_p2ab_s46.py`, which asserts that each line is its Phase 1 line with only the seed and the name changed (`out/make_jobs_p2ab_s46.txt`).
- **Batch b is fixed now.** It launches unchanged after batch a, whatever the reading of batch a. It is held back only for a code fault, as in Phase 1 step 3. A batch-a result can never drop, add or change a D1 arm, flag, seed or rule.
- **Reading after batch a.** Rules 1 and 2 may be read once batch a is held, with the full reporting of the reading rules (Holm over the benchmarks of each rule). Rules 3 and 5 are read only after batch b is held. Neither reading enters the paper before the N-62 steps.
- **Not read.** Rules 4, 4b and 6, and the τ quantities of rule 6, have seed 1337 only. Their runs are reported as "seed 1337 only, descriptive", and no rule is read on them. The texts fixed above for those rules' outcomes are not used. The descriptive oracle-gain-versus-precision Spearman of item 7 also has seed 1337 only for five of its six domains, and it is reported as one seed.
- **Runner and placement.** Unchanged from A5 (`sched_d36_s46.py`, 0273f1df164f7c8f; collector `collect_d36_s46.py`, fc4a09a465921975). Batch a runs as session S46f.
- **Planning estimate, not a rule.** From the measured Phase 1 hours of the same arms: batch a 234.5 run-hours, batch b 491.5 run-hours. The calendar time depends on the other user's memory, which at the end of Phase 1 was up to 13.5 GB on GPU 0 and 19.9 GB on GPU 1.
