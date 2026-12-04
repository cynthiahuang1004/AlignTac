# AlignTac — RSS 2027 round 2 results

Working document for the Stage-1 extended abstract (due 2026-12-04 AoE). Every number below comes from a JSON under
`ablation/pilot_robosoft/` (file named per section); run names, configs and logs (`outputs/rss_logs/`) are listed per task.
Branch `rss-round2` (not pushed). Last update: 2026-11-13 (D8: the robot pose -> label conversion does not rotate the translation with the tool yaw; D9: corrected label roots for both sessions built and verified; no table re-run yet).

## Status

| Task | Status | Notes |
|---|---|---|
| §1 Sanity check after the outage | done | data roots, meshes, checkpoints intact after the hdd2 → hdd move; SITR encoder checkpoint was lost with `gsrl/`, rebuilt from run checkpoints and verified bit-exact on testA |
| P0-1 Optimization labels → student | done (ICP ×3, GD ×3, grid ×1) | student table in the T1 section |
| P0-2 Mean teacher | done (6 weights, 3 seeds at w = 1) | no gain over Labeled only; see T1 |
| P0-3 Conventional labels under drift | done | `rf_s2oldcal`, `rf_s2consal`, `rf_s2recal` evaluated on the session-2 test half (T2) |
| P0-4 New objects (LOO-3) | done | 9 students (3 label sources × 3 seeds), T3 below |
| P1-5 Confidence | done | analysis + 6 filter students (F1) |
| P1-6 Unlabeled quantity | done (1 seed) | F2 below |
| P1-7 Single-touch localization | done | T4 below |
| P2-8 Session-level consensus | Step A done, **gate not met** | see section |
| P2-9 Multi-touch reconstruction | not started | |

## P0-3 / T2 — label quality on session 2 (`rss2_fit_s2_k25.json`, `rss2_fit_s2_k100.json`, `rss2_s2_consensus_k*.json`)

**K = 25** (162 session-2 pool frames with a curated label)

| Label source | IoU | Contact MAE (mm) | Rot mean / median (°) | Rot sym. (°) | Trans (mm) |
|---|---|---|---|---|---|
| Recorded pose, session-1 calibration (conventional) | 0.352 | 0.504 | 4.9 / 2.5 | 4.9 | 1.91 |
| Teacher depth (self-training label) | 0.506 | 0.387 | 17.0 / 17.4 | 17.0 | 2.24 |
| Mesh at teacher pose | 0.291 | 0.548 | 17.0 / 17.4 | 17.0 | 2.24 |
| Local grid search on teacher depth | 0.484 | 0.404 | 9.1 / 5.1 | 9.1 | 1.84 |
| ICP on teacher depth | 0.494 | 0.425 | 8.8 / 3.0 | 8.8 | 1.98 |
| Gradient descent on teacher depth | 0.511 | 0.442 | 8.1 / 2.5 | 8.1 | 1.80 |
| **AlignTac** (teacher → aligner) | 0.580 | 0.326 | 8.6 / 2.7 | 8.6 | 1.41 |
| Global search (no initial pose) → aligner | 0.601 | 0.320 | 54.8 / 4.3 | 9.2 | 1.76 |
| Recorded pose → aligner (no teacher) | 0.564 | 0.353 | 4.2 / 2.4 | 4.2 | 1.24 |
| Run consensus → aligner (P2-8) | 0.591 | 0.326 | 4.3 / 2.0 | 4.3 | 1.24 |

**K = 100** (162 session-2 pool frames with a curated label)

| Label source | IoU | Contact MAE (mm) | Rot mean / median (°) | Rot sym. (°) | Trans (mm) |
|---|---|---|---|---|---|
| Recorded pose, session-1 calibration (conventional) | 0.352 | 0.504 | 4.9 / 2.5 | 4.9 | 1.91 |
| Teacher depth (self-training label) | 0.571 | 0.393 | 12.7 / 11.1 | 12.7 | 2.04 |
| Mesh at teacher pose | 0.349 | 0.512 | 12.7 / 11.1 | 12.7 | 2.04 |
| Local grid search on teacher depth | 0.531 | 0.385 | 6.3 / 3.1 | 6.2 | 1.74 |
| ICP on teacher depth | 0.498 | 0.445 | 5.9 / 3.8 | 5.9 | 1.78 |
| Gradient descent on teacher depth | 0.583 | 0.426 | 5.7 / 2.6 | 4.8 | 1.49 |
| **AlignTac** (teacher → aligner) | 0.628 | 0.300 | 4.4 / 2.0 | 4.3 | 1.31 |
| Global search (no initial pose) → aligner | 0.623 | 0.310 | 63.0 / 4.4 | 23.6 | 2.41 |
| Recorded pose → aligner (no teacher) | 0.626 | 0.306 | 2.7 / 2.0 | 2.7 | 1.06 |
| Run consensus → aligner (P2-8) | 0.646 | 0.287 | 2.6 / 1.9 | 2.6 | 1.11 |

Takeaway: labels from the recorded pose with the stale calibration lose most of their IoU (0.35) through translation drift
(1.9 mm); their rotation error (4.9°) is lower than AlignTac's mean (8.6°, median 2.7°), so the drift story must be told in
IoU / contact MAE / translation, not rotation. AlignTac beats every optimization-based registration of the teacher depth, and
the aligner also works when started from the stale recorded pose instead of the teacher (K = 100: IoU 0.626 vs 0.628).

**Students on the session-2 test half** (464 frames; `rss2_cross_session_results.json`, references from `cross_session_results.json`;
dense at `best_depth.pt`, pose at `best_pose.pt`):

| Student (K = 25) → session-2 test half | Contact MAE (mm) | IoU | Normal (°) | Rot (°) | Trans (mm) |
|---|---|---|---|---|---|
| Labeled only (session-1 labels only) | 0.341 | 0.621 | 30.6 | 14.8 | 1.78 |
| AlignTac, session-1 pseudo-labels only | 0.292 | 0.659 | 27.5 | 10.2 | 1.49 |
| AlignTac + session-2 pseudo-labels, teacher → aligner, recorded poses never used (paper's `rf_s2`) | 0.280 | 0.652 | 27.5 | 7.8 | 1.32 |
| AlignTac + session-2 labels at the recorded poses, stale calibration (conventional) | 0.447 | 0.481 | 28.0 | 5.5 | 1.58 |
| AlignTac + session-2 pseudo-labels from the recorded poses → aligner, no recalibration (`rf_s2recal`) | 0.295 | 0.659 | 27.5 | 5.4 | 1.21 |
| AlignTac + session-2 pseudo-labels from run consensus, **no recalibration** (`rf_s2consal`) | 0.292 | 0.667 | 27.4 | 5.5 | 1.18 |

Takeaway (P0-3): adding session-2 frames labeled at the recorded poses with the stale calibration makes the student *worse*
than not using session 2 at all (IoU 0.481 vs 0.659, contact MAE 0.447 vs 0.292); the student learns the drifted contact masks.
Its rotation improves (5.5° vs 7.8°) because the pose targets are correct up to a small offset; only the dense targets are wrong.
On session 1 (testA) the same student is unaffected (0.241 / 0.732 vs 0.233 / 0.737), so the damage is confined to the drifted session.
CORRECTION (2026-11-10 21:50): an earlier version of this table called the paper's `rf_s2` row "recalibrated". It is not: it is the
teacher → aligner labeling that never reads the recorded poses. No student trained on recalibrated session-2 labels exists (only 390 pool
frames have a curated label), so the table has no recalibration upper bound. All three AlignTac rows are recalibration-free and differ only
in the aligner's starting point (teacher / stale recorded pose / run consensus); they agree on dense metrics (0.280–0.295 / 0.652–0.667),
and starting from the recorded pose gives better pose accuracy (5.4–5.5° / 1.2 mm vs 7.8° / 1.32 mm).

## P0-1 / T1 (label part) — session 1, K = 25, all 3,897 unlabeled frames (`rss2_fit_s1_k25_full.json`)
| Label source | IoU | Contact MAE (mm) | Rot mean / median (°) | Rot sym. (°) | Trans (mm) |
|---|---|---|---|---|---|
| Teacher depth | 0.554 | 0.315 | 6.0 / 3.7 | 5.9 | 1.14 |
| Mesh at teacher pose | 0.471 | 0.400 | 6.0 / 3.7 | 5.9 | 1.14 |
| Local grid search | 0.630 | 0.298 | 3.0 / 1.5 | 2.9 | 0.91 |
| ICP | 0.608 | 0.340 | 3.1 / 1.5 | 3.0 | 0.99 |
| Gradient descent | 0.636 | 0.337 | 2.6 / 1.2 | 2.3 | 0.90 |
| **AlignTac** | 0.719 | 0.235 | 1.1 / 0.4 | 0.9 | 0.67 |

Basin of convergence (325 frames, start = GT state rotated by ±d plus a 0.5 mm shift; `fit_baselines_k25.json`):

| Initial rotation error | 5° | 10° | 15° | 20° | 25° | 30° |
|---|---|---|---|---|---|---|
| grid IoU | 0.64 | 0.64 | 0.64 | 0.55 | 0.42 | 0.32 |
| icp IoU | 0.66 | 0.62 | 0.55 | 0.49 | 0.46 | 0.43 |
| gd IoU | 0.64 | 0.64 | 0.62 | 0.58 | 0.53 | 0.46 |
| aligner IoU | 0.71 | 0.71 | 0.71 | 0.70 | 0.70 | 0.67 |

Takeaway: the optimization baselines cannot beat the depth they fit (GD reaches contact MAE 0.298 vs. the teacher depth's 0.315);
the aligner, which reads the image, does (0.235). Student rows (testA, 530 session-1 frames; dense metrics at `best_depth.pt`, pose at `best_pose.pt`, translation = mean |dx|,|dy| in mm;
`rss2_testA_results.json`, references from `testA_results.json`):

| Student (K = 25) | n | Depth MSE | Contact MAE (mm) | IoU | Normal (°) | Rot (°) | Trans (mm) |
|---|---|---|---|---|---|---|---|
| Labeled only | 3 | 0.0486 | 0.299 ± 0.009 | 0.675 ± 0.003 | 27.1 | 5.9 ± 0.2 | 1.09 ± 0.02 |
| Self-training (teacher labels) | 3 | 0.0464 | 0.300 ± 0.003 | 0.627 ± 0.013 | 25.9 | 8.5 ± 0.1 | 1.50 ± 0.02 |
| Self-training, teacher pose + mesh | 3 | 0.0467 | 0.302 ± 0.005 | 0.624 ± 0.004 | 26.0 | 5.5 ± 0.0 | 1.10 ± 0.01 |
| Local grid search labels | 1 | 0.0471 | 0.294 | 0.684 | 26.0 | 4.0 | 0.96 |
| ICP labels | 3 | 0.0610 | 0.309 ± 0.011 | 0.469 ± 0.101 | 27.4 | 4.0 ± 0.0 | 1.00 ± 0.01 |
| Gradient-descent labels | 3 | 0.0465 | 0.322 ± 0.004 | 0.689 ± 0.003 | 25.7 | 3.8 ± 0.0 | 0.94 ± 0.01 |
| Mean teacher w=0 (strong aug only) | 1 | 0.0460 | 0.288 | 0.669 | 26.2 | 5.9 | 1.05 |
| Mean teacher w=0.01 | 1 | 0.0486 | 0.298 | 0.680 | 26.4 | 5.8 | 1.07 |
| Mean teacher w=0.1 | 1 | 0.0474 | 0.293 | 0.687 | 25.9 | 5.6 | 1.06 |
| Mean teacher w=1 | 3 | 0.0480 | 0.287 ± 0.008 | 0.675 ± 0.019 | 27.6 | 5.8 ± 0.1 | 1.07 ± 0.02 |
| Mean teacher w=10 | 1 | 0.0790 | 0.282 | 0.350 | 29.4 | 5.8 | 1.07 |
| Mean teacher w=50 | 1 | 0.1940 | 0.298 | 0.224 | 30.2 | 5.7 | 1.09 |
| AlignTac (paper run + 2 seeds) | 3 | 0.0376 | 0.235 ± 0.003 | 0.736 ± 0.001 | 23.2 | 3.2 ± 0.0 | 0.87 ± 0.01 |
| AlignTac + session-2 old-calibration labels | 1 | 0.0370 | 0.241 | 0.732 | 23.2 | 3.1 | 0.88 |

Notes: Labeled only / self-training = the paper's T run + `rss2_T_k25_{realonly,semipm}_seed{1,2}`. The grid-search student (0.294 / 0.684) is the best optimization-based student on contact MAE but still 0.06 mm behind AlignTac. ICP labels are unstable across seeds (IoU 0.38–0.58):
the ICP label set has the worst label IoU of the three optimizers (0.608) and its students lose most of the contact-mask accuracy
although their pose error is fine. GD labels give the best optimization-based student (IoU 0.688, +0.012 over Labeled only) but
contact MAE 0.322 is *worse* than Labeled only (0.291): the fitted mesh is placed well but the depth it provides is not better than
what the student already learns from 25 labels. Only the AlignTac labels improve every metric (0.233 / 0.737).
Mean teacher: consistency weights 10 and 50 collapse the contact mask (IoU 0.35 / 0.22); w = 1 gives 0.295 / 0.684, i.e. the
Labeled only numbers (0.291 / 0.676) within seed noise; w = 0.1 / 0.01 / 0 give 0.293 / 0.687, 0.298 / 0.680 and 0.288 / 0.669,
all within the same band (validation depth MSE 0.052–0.055 for every w ≤ 1; w = 0 is the same pipeline with the strong augmentation
only, so the whole semi-supervised branch is worth nothing at K = 25). Weight chosen by validation:
**w = 1**; 3 seeds: 0.287 ± 0.008 / 0.675 ± 0.019 vs Labeled only 0.299 ± 0.009 / 0.675 ± 0.003. Conclusion for the paper: consistency regularization on the unlabeled
pool does not substitute for geometric labels at K = 25.

## P0-4 / T3 — new objects from the mesh only (LOO-3; `loo3_results.json`, `loo3_test_frames.json`)

Held-out objects: pattern_04_3_lines_angle_2, pattern_31_rod, pattern_33 (sensor A, session 1). Odd frame index = unlabeled pool
(1,118 frames, pseudo-labeled; no real label of these objects is ever used), even frame index = test (635 frames). Teacher =
`pilot150_A_bgcondloo` (trained on the 9 seen objects, all their labels, with GAN-LOO sim), aligner = `outputs/aligner_loo9`
(9 seen objects only). Students start from scratch on 9-object labels + the pseudo-labeled pool, 150 epochs, 3 seeds.

Label quality on the 1,118 pool frames (round 1):

| Label source for the 3 new objects | IoU | Contact MAE (mm) | Rot (°) |
|---|---|---|---|
| Teacher depth (self-training) | 0.575 | 0.322 | 4.9 |
| Mesh at teacher pose | 0.409 | 0.472 | 4.9 |
| Mesh at aligner pose (**AlignTac**) | 0.594 | 0.331 | 1.4 |

Students on the 635 test frames (dense at `best_depth.pt`, pose at `best_pose.pt`; mean ± std over 3 seeds):

| Student | Depth MSE | Contact MAE (mm) | IoU | Normal (°) | Rot (°) | Trans (mm) |
|---|---|---|---|---|---|---|
| Labeled only, 9 objects (lower bound; never saw the 3 objects) | | 0.363 | 0.578 | 30.9 | 53.6 | 3.91 |
| Teacher itself (`A_bgcondloo`, 9 objects + GAN-LOO sim) | | 0.327 | 0.631 | 29.4 | 4.6 | 1.55 |
| Mesh at teacher pose (self-training, teacher pose + mesh) | 0.1051 | 0.426 ± 0.005 | 0.486 ± 0.005 | 33.9 | 4.5 ± 0.1 | 1.70 ± 0.01 |
| **AlignTac** (mesh at aligner pose) | 0.0651 | 0.332 ± 0.001 | 0.622 ± 0.003 | 29.9 | 3.2 ± 0.0 | 1.56 ± 0.02 |
| Oracle (curated labels of the pool; upper bound) | 0.0353 | 0.233 ± 0.002 | 0.725 ± 0.002 | 21.8 | 3.0 ± 0.0 | 1.38 ± 0.04 |

Honest reading: on the new objects the AlignTac student confirms the claim for **pose** (rot 53.6° → 3.2°, better than the
teacher's 4.6°) and beats the self-training student by a wide margin (0.332 / 0.622 vs 0.426 / 0.486), but it does **not** improve
dense accuracy over the teacher it was distilled from (0.332 / 0.622 vs 0.327 / 0.631). The aligned labels themselves are only at
teacher-depth level on contact MAE (0.331 vs 0.322), so the student cannot exceed it; the oracle row (0.233 / 0.725) shows the
headroom is in label accuracy, not in the student. Framing for the paper: "a new object can be labeled from its mesh alone to the
accuracy of a teacher that saw it, with 3× lower rotation error"; the dense gain over the teacher that the within-object setting
shows (0.291 → 0.233) does not transfer to objects the aligner never saw. Seed variance is tiny (≤ 0.005), so the ranking is solid.

## P1-5 / F1 — pseudo-label confidence (`rss2_confidence_s1_k25.json`, `rss2_confidence_s2_k25.json`)
| Signal | ρ vs MAE (S1) | ρ vs 1−IoU (S1) | ρ vs rot (S1) | ρ vs MAE (S2) | ρ vs 1−IoU (S2) | ρ vs rot (S2) |
|---|---|---|---|---|---|---|
| c_last | 0.28 | 0.28 | 0.12 | 0.38 | 0.54 | 0.55 |
| agree_jit | -0.24 | -0.24 | -0.19 | -0.51 | -0.62 | -0.44 |
| agree_glob | -0.26 | -0.26 | -0.17 | -0.30 | -0.45 | -0.56 |
| teach_iou | -0.30 | -0.27 | -0.19 | -0.37 | -0.57 | -0.65 |
| render_err | 0.44 | 0.45 | 0.12 | 0.20 | 0.23 | 0.23 |
| conf | -0.36 | -0.34 | -0.21 | -0.44 | -0.60 | -0.62 |

`conf` = mean rank percentile of multi-start agreement (jittered starts), global-start agreement, teacher-depth agreement and
(1 − last-correction magnitude). Label quality of the kept fraction, session 1:

| Kept fraction | conf IoU / MAE | random IoU / MAE | oracle IoU / MAE |
|---|---|---|---|
| 1.0 | 0.719 / 0.235 | 0.719 / 0.235 | 0.719 / 0.235 |
| 0.9 | 0.739 / 0.220 | 0.720 / 0.234 | 0.758 / 0.200 |
| 0.75 | 0.751 / 0.210 | 0.721 / 0.233 | 0.803 / 0.166 |
| 0.5 | 0.772 / 0.193 | 0.719 / 0.235 | 0.863 / 0.122 |

Session 2 (162 frames): conf 75 % keeps IoU 0.658 / MAE 0.280 / rot 2.3° (all: 0.580 / 0.326 / 8.6°); random 75 %: 0.582 / 0.321 / 9.1°.
Students `rss2_T_k25_rf_{conf,rand,oracle}{75,50}` are queued.

**Filtering students** (testA; AlignTac labels, K = 25; kept fraction of the 3,897 pseudo-labels; 1 seed):

| Kept | by confidence | random | by true error (oracle) |
|---|---|---|---|
| 100 % | 0.233 / 0.737 / 3.2° | — | — |
| 75 % | 0.244 / 0.730 / 3.1° | 0.242 / 0.721 / 3.0° | 0.230 / 0.741 / 3.1° |
| 50 % | 0.239 / 0.731 / 3.4° | 0.251 / 0.722 / 3.3° | 0.237 / 0.735 / 3.9° |

(contact MAE / IoU / rot). Keeping the 50 % most confident labels costs almost nothing (0.239 vs 0.233); the oracle-75 % row shows the
ceiling of filtering is small too (0.230), i.e. the aligned labels are already good enough that dropping the worst quarter barely matters
on session 1. At 50 % kept, confidence (0.239 / 0.731) beats random (0.251 / 0.722) and is within 0.002 of the oracle (0.237 / 0.735); at 75 % the
three are within 0.014 (conf 0.244, random 0.242, oracle 0.230). So the score does pick the useful half, but every point of the curve
lies within 0.02 mm of using all labels (0.233): on session 1 the filtering curve is flat and F1 is a robustness statement, not a headline; its value is on session 2 (ρ 0.44–0.62, two-line patterns) where no student
has been trained yet.

## P2-8 / T5 — session-level consensus (`rss2_s2_consensus_k25.json`, `_k100.json`)
Reference per run = median of (curated label − recorded pose) over the run's curated frames (38 runs). Recorded-pose drift by that
reference: mean 3.4° / 3.0 mm, median 1.4° / 1.4 mm per run. Run consensus from the aligner started at the recorded pose:
rotation median 1.12° (mean 2.85°), translation median 1.61 mm (mean 2.36 mm);
21 % of runs within 2° / 1 mm. More presses barely help (20 presses: 1.1° / 1.4 mm).
**Gate (median < 2° and < 0.5 mm) not met**: the per-run offset is not rigid enough — curated-minus-recorded varies by ~0.8 mm (sd)
within a run. Consensus → aligner gives +0.02 IoU at K = 100 (0.646 vs 0.628) and nothing at K = 25. Recommendation: report as an
analysis, do not adopt as a method component.

## P1-6 / F2 — unlabeled-data quantity (`rss2_T_k25_{rf,semipm}_u{25,50}`, 1 seed, testA)

| Unlabeled pool used | AlignTac: cMAE / IoU / rot | Self-training: cMAE / IoU / rot |
|---|---|---|
| 0 % (Labeled only) | 0.300 / 0.677 / 5.8° | 0.300 / 0.677 / 5.8° |
| 25 % (974 frames) | 0.247 / 0.720 / 3.8° | 0.308 / 0.646 / 6.5° |
| 50 % (1,949 frames) | 0.244 / 0.726 / 3.5° | 0.294 / 0.624 / 7.0° |
| 100 % (3,897 frames) | 0.233 / 0.737 / 3.2° | 0.301 / 0.641 / 8.6° |

AlignTac improves monotonically with more unlabeled frames and already gets most of the gain from a quarter of the pool; self-training
stays flat at the Labeled only level on contact MAE and loses IoU and rotation as more teacher labels are added.

## P1-7 / T4 — single-touch localization (`rss2_localize.json`)
One press, known mesh; rotation is symmetry-aware (modulo the mesh's rotational period), translation = mean(|dx|, |dy|). Global
search = exhaustive (3°, 0.5 mm) fit of the mesh to the student's predicted depth within ±7 mm of the sensor centre (local
localization, not whole-object). Session 1 = 530 held-out frames, session 2 = 464 curated frames of the held-out half.

| Student | Method | S1 rot mean / median (°) | S1 trans (mm) | S1 succ 2°/0.5 mm | S1 succ 5°/1 mm | S2 rot mean / median (°) | S2 trans (mm) | S2 succ 2°/0.5 mm | S2 succ 5°/1 mm |
|---|---|---|---|---|---|---|---|---|---|
| Labeled only K=25 | pose head | 5.67 / 3.52 | 1.09 | 16 % | 45 % | 14.84 / 12.06 | 1.78 | 2 % | 12 % |
| Labeled only K=25 | pose head + alignment | 0.82 / 0.42 | 0.65 | 69 % | 85 % | 5.49 / 1.29 | 1.29 | 35 % | 69 % |
| Labeled only K=25 | global search on predicted depth | 4.81 / 1.70 | 0.98 | 32 % | 73 % | 6.46 / 2.87 | 1.81 | 15 % | 52 % |
| Labeled only K=25 | global search + alignment | 3.22 / 0.43 | 0.86 | 66 % | 82 % | 4.98 / 1.35 | 1.61 | 36 % | 69 % |
| AlignTac K=25 (3 seeds) | pose head | 3.09 / 1.80 | 0.87 | 33 % | 66 % | 10.28 / 6.66 | 1.51 | 7 % | 25 % |
| AlignTac K=25 (3 seeds) | pose head + alignment | 0.64 / 0.40 | 0.64 | 69 % | 87 % | 5.10 / 1.27 | 1.27 | 35 % | 69 % |
| AlignTac K=25 (3 seeds) | global search on predicted depth | 3.90 / 1.18 | 0.88 | 49 % | 81 % | 5.18 / 1.88 | 1.64 | 28 % | 59 % |
| AlignTac K=25 (3 seeds) | global search + alignment | 3.11 / 0.41 | 0.90 | 66 % | 83 % | 4.33 / 1.31 | 1.42 | 35 % | 70 % |
| Labeled only K=100 | pose head | 3.25 / 1.92 | 0.63 | 34 % | 67 % | 11.66 / 9.49 | 1.64 | 2 % | 12 % |
| Labeled only K=100 | pose head + alignment | 0.29 / 0.21 | 0.28 | 86 % | 94 % | 4.79 / 1.27 | 1.30 | 39 % | 68 % |
| Labeled only K=100 | global search on predicted depth | 4.42 / 1.52 | 0.92 | 48 % | 80 % | 12.87 / 2.83 | 1.92 | 23 % | 54 % |
| Labeled only K=100 | global search + alignment | 2.69 / 0.21 | 0.78 | 81 % | 85 % | 11.57 / 1.38 | 1.86 | 36 % | 62 % |
| AlignTac K=100 | pose head | 2.82 / 1.82 | 0.62 | 39 % | 73 % | 9.40 / 5.96 | 1.54 | 5 % | 24 % |
| AlignTac K=100 | pose head + alignment | 0.28 / 0.21 | 0.28 | 85 % | 93 % | 3.91 / 1.20 | 1.23 | 37 % | 66 % |
| AlignTac K=100 | global search on predicted depth | 4.04 / 1.22 | 0.84 | 60 % | 83 % | 5.23 / 1.94 | 1.51 | 34 % | 62 % |
| AlignTac K=100 | global search + alignment | 2.95 / 0.22 | 0.84 | 80 % | 86 % | 3.63 / 1.24 | 1.43 | 37 % | 70 % |

Takeaways: (i) the AlignTac student's own pose head localizes better than Labeled only (session 1: 3.1° vs 5.7°, success 33 % vs 16 %;
session 2: 10° vs 15°); (ii) test-time alignment is the larger lever and nearly equalizes the two students (0.6–0.8° and 69 %
success on session 1 at K=25; 0.3° and 86 % at K=100); (iii) global search on the predicted depth followed by alignment reaches
the same accuracy without any pose head (66–67 % vs 69 %), i.e. the aligner alone localizes a single touch; (iv) on session 2 all
methods plateau at ~35 % strict success (translation ~1.2–1.4 mm), consistent with the label-quality ceiling there.

## Side study — two-line patterns and the aligner's training range (`rss2_multistart_s2_k25.json`, `rss2_fit_s{1,2}_k25_range2.json`)
On session 2 the three two-line patterns (31 of the 162 curated frames) stay at IoU 0.40 with the paper's aligner (session 1: 0.60–0.68),
because the teacher's initial pose is 15–25° off after re-placement.

| Variant | all 162: IoU / MAE / rot | two-line 31: IoU / MAE |
|---|---|---|
| teacher start → aligner (paper) | 0.580 / 0.326 / 8.6° | 0.396 / 0.421 |
| global-search start → aligner | 0.601 / 0.320 / 9.2° | 0.427 / 0.449 |
| 4 starts, pick by residual correction (label-free) | 0.607 / 0.307 / 6.3° | 0.434 / 0.406 |
| 4 starts, oracle pick | 0.617 / 0.300 / 7.3° | 0.473 / 0.380 |
| aligner trained with 2× perturbation range (±16°) | 0.589 / 0.323 / 5.8° | mixed (0.44 / 0.29 / 0.44 per object) |

The 2× range aligner (same recipe otherwise) also improves session 1 (IoU 0.721 vs 0.712, MAE 0.231 vs 0.241) and holds the basin
to 30° (IoU 0.715 vs 0.668). Not adopted as the default for round 2 (all 3-seed students use the paper's aligner); proposed as a
robustness ablation. Even the oracle choice among four starts leaves the two-line patterns at 0.47, so confidence filtering remains
the mechanism that keeps them out of training; the per-object student table must show it.

## Round 2b (2026-11-10 evening) — controlled drift, unseen-object diagnosis, run-level fusion

### D1. Controlled drift on session 1 (`rss2_drift_s1.py`, `rss2_drift_s1_k25.json`; K = 25, pool frames, registered labels as reference)

One constant offset per object is added to the registered (θ, x, y) of all its pool frames (translation of length T in a random direction,
rotation ±R). This is exactly how a stale calibration acts in this setup (`robot_to_gt`: the calibration is additive in state space).
"Stale" = mesh at the drifted pose; "aligner" = K = 25 aligner started from the drifted pose (no teacher, no recalibration).

| T (mm) | stale IoU, R = 0° | R = 2° | R = 5° | R = 10° | aligner from the stale pose (R = 0°): IoU / cMAE / trans (mm) |
|---|---|---|---|---|---|
| 0 | 0.94 | 0.81 | 0.62 | 0.38 | 0.725 / 0.231 / 0.38 |
| 0.25 | 0.84 | 0.81 | 0.63 | 0.40 | 0.725 / 0.231 / 0.38 |
| 0.5 | 0.74 | 0.74 | 0.63 | 0.41 | 0.725 / 0.232 / 0.39 |
| 0.75 | 0.65 | 0.66 | 0.60 | 0.41 | 0.725 / 0.232 / 0.40 |
| 1 | 0.56 | 0.58 | 0.55 | 0.41 | 0.725 / 0.232 / 0.41 |
| 1.5 | 0.42 | 0.43 | 0.44 | 0.38 | 0.725 / 0.232 / 0.43 |
| 2 | 0.30 | 0.32 | 0.34 | 0.33 | 0.725 / 0.232 / 0.45 |
| 3 | 0.19 | 0.19 | 0.21 | 0.23 | 0.724 / 0.232 / 0.50 |
| 4 | 0.14 | 0.14 | 0.15 | 0.16 | 0.724 / 0.232 / 0.56 |

A 1 mm offset already costs 40 % of the label IoU (0.94 → 0.56) and 2 mm leaves 0.30, the level of the real session-2 stale labels (0.35 at
1.9 mm). The aligner returns to the same fixed point (0.725 / 0.232) from every start up to 4 mm, so its output is independent of the drift.
Honest crossover: below ≈ 0.5 mm of drift the stale labels are better than the aligner's (0.74 vs 0.725), because the aligner's own per-touch
accuracy is ≈ 0.4 mm.

**Students under controlled drift** (`rss2_T_k25_dr{05,10,20,30}_{stale,al}`, 3 seeds each, R = 2°; testA, 530 frames; dense at
`best_depth.pt`, pose at `best_pose.pt`; `rss2_testA_results.json`; finished 2026-11-12). The 25 labels are untouched; only the labels of
the 3,897 pool frames differ.

| Drift T (mm) | Pool labels | Depth MSE | Contact MAE (mm) | IoU | Normal (°) | Rot (°) | Trans (mm) |
|---|---|---|---|---|---|---|---|
| 0.5 | mesh at the stale pose | 0.0347 | 0.228 ± 0.004 | 0.730 ± 0.007 | 23.4 | 3.3 ± 0.1 | 0.69 ± 0.01 |
| 0.5 | aligner from the stale pose | 0.0378 | 0.231 ± 0.003 | 0.742 ± 0.002 | 23.1 | 2.9 ± 0.1 | 0.68 ± 0.01 |
| 1 | mesh at the stale pose | 0.0564 | 0.330 ± 0.018 | 0.548 ± 0.044 | 29.1 | 3.3 ± 0.0 | 0.90 ± 0.01 |
| 1 | aligner from the stale pose | 0.0378 | 0.231 ± 0.003 | 0.741 ± 0.003 | 23.1 | 2.9 ± 0.0 | 0.69 ± 0.01 |
| 2 | mesh at the stale pose | 0.0866 | 0.439 ± 0.016 | 0.426 ± 0.019 | 31.9 | 3.4 ± 0.1 | 1.44 ± 0.01 |
| 2 | aligner from the stale pose | 0.0383 | 0.232 ± 0.003 | 0.740 ± 0.003 | 23.3 | 2.9 ± 0.0 | 0.72 ± 0.00 |
| 3 | mesh at the stale pose | 0.1063 | 0.494 ± 0.010 | 0.353 ± 0.017 | 32.4 | 3.4 ± 0.0 | 2.04 ± 0.00 |
| 3 | aligner from the stale pose | 0.0380 | 0.231 ± 0.001 | 0.741 ± 0.001 | 23.2 | 2.9 ± 0.1 | 0.75 ± 0.01 |

References on the same test set: Labeled only 0.299 / 0.675 / 5.9° / 1.09 mm; AlignTac from the teacher 0.235 / 0.736 / 3.2° / 0.87 mm.
Reading: (1) the aligner students are flat in every dense metric from 0.5 to 3 mm (0.231–0.232 / 0.740–0.742); only their translation error
creeps up (0.68 → 0.75 mm), following the label translation error (0.39 → 0.50 mm). (2) The stale students degrade monotonically, and from
1 mm on they are worse than Labeled only (0.330 / 0.548 vs 0.299 / 0.675): drifted labels are worse than no pseudo-labels. Their translation
error grows with the offset (2.04 mm at 3 mm: the student learns the drift), their rotation does not (R is only 2°). (3) Honest crossover,
as predicted by the label table: at 0.5 mm the two students are equal within seed noise on contact MAE (0.228 vs 0.231) and differ by 0.012
in IoU. The claim is "independent of drift", not "better at any drift". (4) Starting the aligner from a recorded pose gives slightly better
pose accuracy than starting from the teacher (2.9° / 0.68 mm vs 3.2° / 0.87 mm), as on session 2 (T2).

### D2. Why unseen objects look bad (`rss2_loo3_diag.py`, `rss2_loo3_diag_{unseen,seen_k25}.json`)

| Check | Unseen (aligner_loo9, 1,118 frames) | Seen (K = 25 aligner, 1,299 frames) |
|---|---|---|
| Aligner started from the teacher (pipeline): IoU / cMAE / rot / trans | 0.594 / 0.331 / 1.4° / 1.20 mm | 0.718 / 0.236 / 1.1° / 0.69 mm |
| Aligner started from the TRUE state | 0.614 / 0.317 / 0.7° / 0.55 mm | 0.725 / 0.231 / 0.6° / 0.38 mm |
| Pipeline result with the TRUE rotation swapped in | 0.594 | 0.725 |
| Pipeline result with the TRUE press swapped in | 0.605 | 0.718 |
| Pipeline result with the TRUE translation swapped in | 0.816 | 0.902 |

Per object (teacher-depth IoU → aligner IoU, translation error; std of the translation error along its minor / major axis):

| Object | Seen, K = 25 | Unseen |
|---|---|---|
| pattern_33 (non-line) | 0.539 → 0.767, 0.25 mm; 0.29 / 0.36 mm | 0.644 → 0.736, 0.23 mm; 0.19 / 0.37 mm |
| pattern_31_rod | 0.488 → 0.619, 2.04 mm; 0.62 / 4.16 mm | 0.562 → 0.569, 1.61 mm; 0.71 / 2.90 mm |
| pattern_04_3_lines_angle_2 | 0.529 → 0.686, 0.79 mm; 0.70 / 2.84 mm | 0.517 → 0.467, 1.60 mm; 0.90 / 3.64 mm |
| other non-line objects (32, 35, 36, 37) | → 0.79–0.83, 0.2 mm | — |
| other line objects (2 / 3 / 5 lines) | → 0.59–0.70, 0.4–1.5 mm | — |

Findings: (1) rotation and press are solved; the label error is translation only. (2) The translation error is strongly anisotropic on
every line / rod object, seen or unseen (3–4 mm along one axis, < 1 mm across): a single touch cannot observe the translation along an
extruded ridge (aperture problem), and periodic lines add a one-period ambiguity. (3) Even from the TRUE state the aligner moves away
(IoU 0.94 → 0.725 seen / 0.614 unseen): label accuracy is bounded by the aligner's per-touch fixed point, not by the initialization.
(4) Two of the three held-out objects are line / rod objects, the hardest class even when seen; the non-line held-out object generalizes
(0.736 vs 0.767 seen). The only real generalization failure is the three-line pattern (0.467 vs 0.686). The oracle student (0.233)
shows that neither the student nor the teacher architecture is the limit.

### D3. Run-level fusion of per-touch alignments (`rss2_run_consensus_s1.py`, `rss2_runfusion_*.json`)

A label state is the robot reading plus one constant (dθ, dx, dy, dpress) per placement, and the robot knows the relative motion between
touches. Estimating that constant as the median over all touches of a run of (aligned state − robot reading) and re-labeling every touch
with it removes the per-touch ambiguity. No label of the evaluated frames is used.

| Per-touch method | Per-touch IoU / cMAE / rot / trans | After run fusion | Placement error from 10 touches |
|---|---|---|---|
| Seen objects (3,897 pool frames, K = 25) | | | |
| Teacher pose head | 0.471 / 0.400 / 6.0° / 1.14 mm | 0.793 / 0.169 / 1.2° / 0.25 mm | 2.3° / 0.40 mm |
| Grid search on teacher depth | 0.630 / 0.298 / 3.0° / 0.91 mm | 0.854 / 0.123 / 0.8° / 0.19 mm | 1.0° / 0.26 mm |
| ICP | 0.608 / 0.340 / 3.1° / 0.99 mm | 0.851 / 0.147 / 0.7° / 0.16 mm | 1.0° / 0.29 mm |
| Gradient descent | 0.636 / 0.337 / 2.6° / 0.90 mm | 0.854 / 0.208 / 0.8° / 0.18 mm | 0.9° / 0.26 mm |
| **Aligner** | 0.719 / 0.235 / 1.1° / 0.67 mm | **0.901 / 0.082 / 0.08° / 0.10 mm** | 0.2° / 0.18 mm |
| Unseen objects (1,118 frames, aligner_loo9) | | | |
| Teacher pose head | 0.409 / 0.472 / 4.9° / 1.54 mm | 0.578 / 0.357 / 1.3° / 0.49 mm | 1.8° / 0.68 mm |
| **Aligner** | 0.594 / 0.331 / 1.4° / 1.20 mm | 0.663 / 0.284 / 0.5° / 0.37 mm | 0.5° / 0.55 mm |

Caveats: (a) session-1 registered labels were built with exactly this rigid model, so fusion is exact by construction here; on a real new
placement it holds as far as the fixture is rigid, the same assumption a manual recalibration makes. (b) Fusion helps every per-touch
method, so the aligner's margin shrinks in IoU (0.90 vs 0.85) but stays large in contact MAE (0.082 vs 0.123–0.208), rotation (0.08° vs
0.7–1.2°) and number of touches needed. (c) It uses the robot's readings of the unlabeled frames, which the current paper never uses;
it changes the premise from "pose-free per frame" to "uncalibrated robot + mesh, self-calibrated per run". (d) On unseen line / rod objects
the fused placement keeps a 0.6–1.0 mm bias: the aligner's errors are not zero-mean on shapes it never saw (aligners trained with synthetic
frames of the new meshes are being tested: `outputs/aligner_loo9_{syn3,syn3_r2,r2}`).

### D4. New objects: observability-aware fusion and mesh-only aligner onboarding (`rss2_obs_fusion.py`, `rss2_obsfusion_loo3_*.json`, 2026-11-11)

Two changes, neither uses a real label of the new objects:
1. **Onboarding from the mesh.** The aligner is trained on the 9 seen objects plus synthetic-only frames of the 3 new meshes (learned
   renderer; pose ranges taken from the teacher's predictions on the unlabeled frames; `train_aligner.py --synth-ranges`), 2× perturbation range.
2. **Observability-aware fusion.** For every touch the mesh gives the information matrix W = JᵀJ, J = ∂(mesh depth)/∂(θ, x, y) at the aligned
   state (a structure tensor: rank-deficient along an extruded ridge). The placement constant is estimated per run with rotation by the
   median and translation in information form, c = (Σ sᵢWᵢ)⁻¹ Σ sᵢWᵢeᵢ (Cauchy weights sᵢ), so each touch contributes only what it can see.

Label quality on the 1,118 pool frames of the three held-out objects (IoU / contact MAE / rot / trans):

| Aligner | Per touch | + median fusion | + observability-aware fusion |
|---|---|---|---|
| Teacher depth (self-training label) | 0.575 / 0.322 / 4.9° / 1.54 mm | | |
| 9 seen objects (round 1) | 0.594 / 0.331 / 1.4° / 1.20 mm | 0.663 / 0.284 / 0.5° / 0.37 mm | 0.735 / 0.207 / 0.5° / 0.27 mm |
| + 2× range only | 0.574 / 0.354 / 0.8° / 1.19 mm | 0.622 / 0.326 | 0.678 / 0.268 |
| + synthetic frames of the new meshes | 0.612 / 0.318 / 1.3° / 1.13 mm | 0.686 / 0.263 | 0.757 / 0.187 |
| + synthetic frames of the new meshes, 2× range | 0.624 / 0.312 / 0.8° / 0.99 mm | 0.718 / 0.232 | **0.769 / 0.177 / 0.6° / 0.22 mm** |

For reference, per-touch labels of SEEN objects at K = 25 are 0.719 / 0.235. Observability as a label-free confidence: Spearman between the
weakest translation eigenvalue ratio and the true per-touch translation error is 0.60–0.69 on unseen objects (quartile means 2.4–3.0 mm →
0.6 mm) and 0.27 on seen objects (worst quartile 2.2 mm vs 0.6–0.8 mm). On seen objects information weighting equals the median
(0.896 vs 0.901): per-touch errors are zero-mean there; the weighting matters when the aligner is biased along unobservable directions.
With 10 touches the placement translation error on unseen objects is 0.43 mm (median fusion 0.51 mm); 20 touches 0.33 mm (0.46 mm).

**Students** (9 seen objects with labels + pool frames of the 3 new objects with these labels, 150 epochs; 635 test frames of the new
objects; dense at `best_depth.pt`, pose at `best_pose.pt`; `loo3_results.json`; finished 2026-11-12):

| Labels for the 3 new objects | n | Depth MSE | Contact MAE (mm) | IoU | Normal (°) | Rot (°) | Trans (mm) |
|---|---|---|---|---|---|---|---|
| Teacher itself (reference, from T3) | 1 | 0.0588 | 0.327 | 0.631 | 29.4 | 4.6 | 1.55 |
| AlignTac per touch, 9-object aligner (T3) | 3 | 0.0651 | 0.332 ± 0.001 | 0.622 ± 0.003 | 29.9 | 3.2 ± 0.0 | 1.56 ± 0.02 |
| + mesh-only onboarding, per touch (`loo3_syn`) | 3 | 0.0588 | 0.315 ± 0.000 | 0.644 ± 0.001 | 28.8 | 3.1 ± 0.1 | 1.50 ± 0.02 |
| 9-object aligner + observability-aware fusion (`loo3_obsf9`) | 1 | 0.0488 | 0.285 | 0.672 | 26.6 | 3.0 | 1.42 |
| + mesh-only onboarding + observability-aware fusion (`loo3_obsf`) | 3 | 0.0472 | 0.276 ± 0.003 | 0.688 ± 0.001 | 25.3 | 3.0 ± 0.1 | 1.39 ± 0.03 |
| Oracle (curated labels of the pool; T3) | 3 | 0.0353 | 0.233 ± 0.002 | 0.725 ± 0.002 | 21.8 | 3.0 ± 0.0 | 1.38 ± 0.04 |

Reading: (1) the label gains carry over to the students in the same order. (2) With onboarding alone the method keeps its pose-free,
per-frame premise and now beats the teacher on dense accuracy (0.315 / 0.644 vs 0.327 / 0.631); the margin is small but the seed spread
is < 0.001, and in round 1 this comparison was a tie-to-loss (0.332 / 0.622). (3) Fusion adds most of the gain: the full student closes
54 % of the teacher → oracle gap in contact MAE (0.327 → 0.276, oracle 0.233) and 61 % in IoU, and reaches the oracle's pose accuracy
(3.0° / 1.39 mm vs 3.0° / 1.38 mm). (4) Caveat unchanged from D3 / D6: fusion assumes a rigid placement and uses the robot readings; the
session-1 reference is rigid by construction, and fusion has not been shown to help after a real re-placement. (5) Student accuracy lags
label accuracy (labels 0.769 / 0.177 → student 0.688 / 0.276; oracle labels → 0.725 / 0.233): about half of the remaining gap to the
oracle is label error, the rest is what a student reaches on these three objects with ~370 pseudo-labeled frames each.
Extra seeds of the fusion-only row (`rss2_A_loo3_obsf9_seed{1,2}`) started 2026-11-12.

**Per object** (`rss2_eval_per_object.py`, `rss2_loo3_per_object.json`; same checkpoints, the "all" rows reproduce the table above; contact
MAE / IoU at `best_depth.pt`; rot mean / trans / trans along the two pose axes |dx|, |dy| in mm at `best_pose.pt`; 3 seeds unless marked):

| Student | pattern_33 (non-line, 179 frames) | pattern_31_rod (302) | pattern_04_3_lines_angle_2 (154) |
|---|---|---|---|
| Labeled only, 9 objects (1 seed) | 0.182 / 0.781; 58.7°, 3.17 (3.1, 3.2) | 0.424 / 0.513; 16.6°, 4.73 (8.1, 1.4) | 0.469 / 0.469; 157°, 4.05 (3.7, 4.4) |
| Teacher (1 seed) | 0.179 / 0.795; 4.3°, 0.92 (0.8, 1.1) | 0.366 / 0.588; 3.8°, 1.47 (2.1, 0.9) | 0.429 / 0.525; 6.7°, 2.44 (3.9, 1.0) |
| Mesh at teacher pose | 0.383 / 0.530; 4.2°, 0.99 | 0.412 / 0.511; 3.4°, 1.59 | 0.492 / 0.386; 7.0°, 2.76 |
| AlignTac per touch | 0.201 / 0.787; 2.7°, 0.59 (0.6, 0.6) | 0.353 / 0.590; 1.8°, 1.59 (2.3, 0.9) | 0.445 / 0.495; 6.5°, 2.67 (4.0, 1.3) |
| + mesh-only onboarding | 0.185 / 0.800; 2.6°, 0.58 | 0.332 / 0.612; 1.9°, 1.50 (2.2, 0.8) | 0.430 / 0.527; 5.9°, 2.57 (3.9, 1.3) |
| Fusion only (1 seed) | 0.169 / 0.830; 2.7°, 0.62 | 0.358 / 0.583; 1.9°, 1.40 | 0.306 / 0.661; 5.7°, 2.37 |
| + onboarding + fusion | 0.136 / 0.872; 2.5°, 0.56 (0.6, 0.6) | 0.353 / 0.593; 1.8°, 1.34 (2.1, 0.6) | 0.318 / 0.660; 5.9°, 2.44 (3.7, 1.2) |
| Oracle | 0.102 / 0.882; 2.6°, 0.55 (0.6, 0.5) | 0.349 / 0.614; 1.7°, 1.34 (2.1, 0.6) | 0.211 / 0.760; 6.0°, 2.45 (3.8, 1.1) |

Seen-object reference (K = 25 AlignTac student on testA, `rss2_testA_per_object.json`, 3 seeds): pattern_33 0.197 / 0.789, 1.9°, 0.27 mm;
rod 0.302 / 0.660, 1.5°, 2.06 mm (3.3, 0.8); 3-lines angle 2 0.237 / 0.749, 2.9°, 1.00 mm (1.5, 0.6); non-line objects 32 / 35 / 36:
0.15–0.20 / 0.78–0.84, 0.3 mm; other line objects 0.20–0.33 / 0.61–0.72, 0.4–1.5 mm.

Reading (corrects the summary above): (1) **Pose is solved on every object.** Every pseudo-labeled student equals the oracle per object
(e.g. full: 2.5° / 0.56, 1.8° / 1.34, 5.9° / 2.44 mm vs oracle 2.6° / 0.55, 1.7° / 1.34, 6.0° / 2.45 mm). The remaining translation error of
the rod and the 3-line pattern sits on one pose axis (2.1–3.8 mm vs 0.6–1.1 mm), for the oracle too, and for the rod also when it is a seen
object: it is the single-touch ambiguity along the ridge, not label error. (2) **Dense accuracy differs by object.** Rod: the oracle itself
reaches only 0.349 / 0.614, all AlignTac variants are at that ceiling (0.332–0.358). Non-line object: per-touch labels only match the teacher
(0.185 / 0.800 vs 0.179 / 0.795; even the student that never saw the object gets 0.182 / 0.781 on dense, its failure is pose); fusion brings it
to 0.136 / 0.872, IoU within 0.01 of the oracle. 3-line pattern: per-touch labels equal the teacher (0.430 / 0.527 vs 0.429 / 0.525); fusion
closes half of the gap to the oracle (0.318 / 0.660 vs 0.211 / 0.760); this object is the real generalization gap. (3) Therefore the
aggregate "onboarding alone beats the teacher" (0.315 vs 0.327) comes from the rod only; without fusion the dense value of the labels is
"teacher level", and the dense gains on new objects come from fusion (with its rigidity caveat). (4) With one object per shape class the
split cannot support class-level statements: a second fold (pattern_01_2_lines_angle_1_2, pattern_32, pattern_35) is running, see below.
Note on protocol (both folds): the placement constant of the fusion is estimated from all train-split frames of a held-out object (1,118 in
fold 1), which include test-half images but never a label; 10–20 touches already suffice (D4 label table).

### D7. Second held-out fold (started 2026-11-13; `rss2_make_fold.py`, `rss2_fold.sh`, results in `f2_results.json`, tag `f2test`)

Held out: pattern_01_2_lines_angle_1_2 (2 lines), pattern_32, pattern_35 (non-line): 1,373 frames, odd index = pool (681), even = test (692).
Selection rule, fixed before any result: two non-line objects and one line object so that the two folds together hold 3 line / rod and 3
non-line objects; within a class the object with the most frames not in fold 1; the line object from a pattern family not held out in fold 1.
Identical pipeline with everything re-trained without the three objects: renderers `outputs/tactile_gan{,_bgcond}_loo_f2`, sim renderings
`samples_bc_loo_f2`, teacher `rss2_A_f2_teacher`, aligners `outputs/aligner_f2_{loo9,syn3_r2}`, label roots `real_pseudo_f2_*`, students
`rss2_A_f2_{tp,al,syn,obsf9,obsf,oracle}` (3 seeds for al / syn / obsf / oracle) and the lower bound `rss2_A_f2_realonly`. Results pending.

### D8. Robot pose -> label conversion: the translation is not rotated with the tool yaw (2026-11-13; `rss2_recapture/`)

Found while testing the analysis script for the planned re-capture (`rss2_recapture/rss2_recapture_check.py`: ridge maps of two
presses are registered image to image, no mesh and no network, and compared with the motion the robot reports).
**Not yet acted on: no label, root or result was changed.** Scripts and pair data: `rss2_recapture/kinematics_check/`.

Label model everywhere (`scripts/build_real_filtered_new.py: robot_to_gt`, and the session-1 pose files): an object point m appears at
`w = R(theta) m + c` with `theta = yaw + object offset` and `c = swap(ee_xy - C) + object offset`, i.e. the end-effector displacement
is used as the image-plane translation **without rotating it by the tool yaw**. Tested alternative: `c = R(yaw) (swap(ee_xy - C) + k)`.

| Check (non-line objects 32, 33, 35, 36) | Current conversion | Translation rotated with the yaw |
|---|---|---|
| Session 2, press pairs inside a run (125 pairs, 15 runs; commanded shift 3.1 mm median, yaw -20 .. -50 deg): unexplained image shift, median / p90 | 1.84 / 3.34 mm (1.81 with a free offset per object) | **0.19 / 0.39 mm with no free parameter**; fitted 2x2 matrix is a reflection with singular values 1.00 / 1.00, lever arm 0.2 mm |
| Session 1 (`real_filtered`), 480 frame pairs, label-implied motion vs image | 1.07 / 2.19 mm (0.57 mm for pairs < 5 deg apart, 1.4 mm for > 30 deg) | 0.24 / 0.56 mm |
| Session 1, ridge-mask IoU of the mesh on held-out frames, best constant per object | 0.368 / 0.371 / 0.405 / 0.334 | 0.411 / 0.475 / 0.473 / 0.403 |
| Session 2 (`real_filtered_new`), same | 0.219 / 0.176 / 0.253 / 0.211 | 0.257 / 0.246 / 0.327 / 0.310 |

Session-1 quality filter (`gs_blender/filter_real_data.py`, IoU >= 0.30 against the image) versus the error the alternative predicts
for each frame, `|(R(yaw) - I) c|`, computed from the pose file alone (patterns 35, 33, 32; `real_data` vs `real_filtered`):

| Predicted error | Frames | Kept by the filter |
|---|---|---|
| < 0.5 mm | 337 | 100 % |
| 0.5 - 1 mm | 285 | 93 - 100 % |
| 1 - 2 mm | 333 | 60 - 80 % |
| 2 - 4 mm | 228 | 3 - 20 % |
| > 4 mm | 17 | 0 % |

Kept frames: predicted error median 0.57 - 0.70 mm, p90 1.35 - 1.66 mm; deleted frames: median 2.3 - 2.4 mm.

Reading. (1) The imprint is rigid: with the right kinematics two presses of a run agree to about 0.2 mm, so the press-to-press scatter
of about 1 mm in D6 was the conversion, not the gel. (2) The registered session-1 labels (training and test labels of every table)
carry a deterministic translation error of about 0.6 - 0.7 mm (median) that the filter bounded by deleting the worst third of the frames.
(3) In session 2 the yaw is 20 - 50 deg away from the session-1 centre, so the same conversion is off by about 1.8 mm: a large part of
what T2 and the paper call re-placement drift is this conversion, not the re-installation. The true re-installation offset is the
constant k (plus a rotation constant) per object and session and has to be re-measured after the correction.
Not checked yet: line / rod objects (image registration is ambiguous along the lines), the rotation labels (pairwise rotation
residual 1.0 - 1.5 deg, may be registration noise), a rotation constant and lever arm per session.
**Source confirmed (2026-11-13, later).** The session-1 conversion is `/media/hdd2/xiangdong/gelslim_depth/scripts/data_scripts/render_gt_blender_ortho.py`
(lines 228-237: `theta = -2 atan2(qx, qy) + theta_offset`, `mesh_x = dy + bias_x`, `mesh_y = dx + bias_y`, `sample_x = mesh_x`, `sample_y = -mesh_y`;
no rotation of the translation). Re-computing it from the raw capture in that folder reproduces all 4,669 stored labels of `real_filtered` exactly
(difference 0 in theta, x, y; images identical on 194 / 194 checked frames; same object centre and the same per-object constants as `OBJ_MAP`).
On the raw data, all pressed samples including those the filter deleted (600 pairs, 4 objects, yaw -44 .. 44 deg): old formula 2.13 mm median
unexplained shift, new formula 0.30 mm with no free parameter, flat over the yaw (`kinematics_check/s1_raw_check.py`). The raw folder holds
696 - 1,017 pressed samples per object (4,669 survive in `real_filtered`), so the deleted frames can be recovered from it.
Pose-head targets: for real data the loader uses `(sx, sy) / half` unrotated (`dataset.py: _load_pose`), i.e. the same un-rotated value as the
depth maps: pose targets and depth maps are consistent with each other and displaced together. (An earlier line here said the loader rotates
them; that is the sim branch only.) The teammate's notes (`data/calibration_experiments_summary.md`) record an unexplained offset between the
GT depth and the tactile image whose preferred sign differed from object to object.

### D9. Corrected labels for both sessions: built and verified (2026-11-13; `rss2_recapture/rss2_relabel.py`, `fits_s{1,2}.json`, `relabel_check.json`)

Model: `theta = yaw + object offset + dtheta`, `c = R(yaw + eps) (c_L + k) - lever`. Sensor constants per session from the mesh-free
press pairs of D8 (session 1: eps 1.71 +- 0.17 deg, lever (-0.27, -0.15) mm; session 2: eps 1.81 +- 0.20 deg, lever (-0.19, 0.20) mm; image
scale 0.997 / 1.001 of the nominal 17.502 mm). Object constants `dtheta, k` (3 numbers per object and session, **nothing per frame**) fitted
to the image ridges (normalized correlation, NCC, of the black-hat ridge map and the mesh map). No trained model is involved anywhere.
Rasterization: exact z-buffer (reproduces the stored session-1 depth maps at IoU 0.99; per-face minimum only 0.87).

New roots (nothing overwritten; same frames, indices and images as the roots they mirror; `label_v1` in every pose file keeps the old values):

| Root | Mirrors | Frames |
|---|---|---|
| `gs_blender/real_filtered_kin` | `real_filtered` (session 1, 12 objects) | 4,669 |
| `gs_blender/real_filtered_kin_testA` | `real_filtered_testA` (`rss2_mirror_kin.py`) | 530 |
| `gs_blender/real_s2_kin_curated854` | `real_filtered_new_curated_pred_r2_fv` (session 2, 11 objects) | 854 |

Verification (held-out = constants fitted on the other half of the presses; overlays in `rss2_recapture/figs/overlay_s{1,2}.jpg`):

| | Session 1 (12 objects) | Session 2 (11 objects) |
|---|---|---|
| Held-out NCC, corrected labels (mean; range) | **0.779** (0.62 - 0.88) | **0.776** (0.63 - 0.86) |
| Held-out NCC, stored labels | 0.598 (0.50 - 0.71) registered | 0.574 (0.44 - 0.69) curated per-frame fits; 0.316 recorded pose |
| Objects where corrected > stored | 12 / 12 (line and rod objects included) | 11 / 11 |
| Split-half stability of the constants (median) | 0.11 deg, 0.05 mm | 0.53 deg, 0.15 mm |
| Corrected - stored label, per-object median (range) | 0.84 mm (0.67 - 1.50), p90 1.5 - 2.7 mm | 1.17 mm (0.59 - 2.40; rod 6.9 mm along the rod) |
| Rotation constant dtheta | +2.2 .. +3.4 deg on every object | +1.9 .. +4.5 deg (pattern_06_5: +21.0) |

On the 530 test frames the stored and corrected depth masks overlap with IoU 0.617 and the pose targets differ by 0.74 / 0.65 mm (x / y).
The stored label is a deterministic function of the true pose, so a network can learn it: the existing students (IoU 0.736 against the stored
test labels) have learnt the displaced convention, and the curated session-2 labels, which were fitted to the predicted depth of such a
model, inherit it. Scoring existing students against the corrected labels is therefore not a validation (`eval_existing_students_*.json`,
for reference only).

**What the re-installation between the sessions really changed** (session-2 frames labelled with the session-1 constants and the correct
kinematics; assumes the stored session-1 labels used the object constants of `OBJ_MAP`):

| Quantity | Value |
|---|---|
| Plate position, session 2 - session 1, per object | 0.15 - 0.87 mm, median 0.37 mm; mean over objects (-0.11, +0.07) +- (0.38, 0.18) mm: no common shift |
| Plate rotation | median 0.31 deg, at most 1.2 deg; **pattern_06_5: +18.0 deg** (mounted differently) |
| Sensor: lever arm / yaw offset | (-0.27, -0.15) -> (-0.19, 0.20) mm (0.36 mm); 1.71 -> 1.81 deg |
| Label error of the stale (session-1) constants on session 2 | median 0.38 mm (per object 0.12 - 1.08 mm) |
| NCC with the image: fresh constants / stale constants / curated per-frame / recorded pose with the old conversion | 0.63 - 0.86 / 0.59 - 0.85 (pattern_06_5: 0.30) / 0.44 - 0.69 / 0.08 - 0.62 |

Consequences. (1) Session 2 now has a calibration-based reference that agrees with the images better than the per-frame fits; pose errors
can be reported to a few tenths of a millimetre (split-half 0.15 mm). The re-capture is not needed for this. (2) The drift the paper
motivates with (1.4 - 3 mm; "11.4 deg / 1.6 mm") was mostly the conversion. The real re-installation moved the contact by about 0.4 mm and
under 1.2 deg, which is at the crossover of the controlled-drift study (D1: stale labels equal AlignTac at 0.5 mm), with one exception:
one of 11 plates came back 18 deg rotated and its stale labels are useless. (3) Every table was trained and scored on the displaced
labels; sim data has correctly aligned labels, so real and sim supervision disagreed. All numbers have to be re-run on the corrected
roots before any claim is kept (open question 11c).
Not done: frames the session-1 filter deleted (the unfiltered source `real_data` covers 10 objects and is not a superset of
`real_filtered`); the full session-2 pool (all contact frames) as a corrected root; corrected versions of the derived training roots.

### D10. All captured presses with the corrected labels (2026-11-13; `rss2_recapture/rss2_relabel_full.py`, `full_scan.json`)

Sources: session 1 raw capture `/media/hdd2/xiangdong/gelslim_depth/data` (every pressed sample), session 2 `new_real_test` (every contact frame,
stride 3 inside a press). A frame is usable when the image shows a ridge (ridge pixels >= 2 %), the corrected label has contact (>= 1 %) and the
two agree (NCC >= 0.45); the NCC of each frame is stored in its pose file (`label_ncc`) so stricter subsets can be drawn.

| | Captured | In the old roots | Usable with the corrected labels | Newly usable |
|---|---|---|---|---|
| Session 1 (12 objects) | 9,738 | 4,669 | 9,605 (98.6 %) | 4,964 |
| Session 2 (12 objects, 48 runs) | 2,167 | 854 (curated) | 1,813 | 967 |

Session 1: 133 presses rejected (NCC), 28 of them inside the old root. Session 2: 354 rejected, all by NCC; the sampled ones are presses where
the gel shows no ridge although the robot was below the contact height (background frames). pattern_04_3_lines_angle_2 was missing from the
curated session-2 set. Its first fit (dtheta -30.4 deg, NCC 0.63) was a symmetric wrong optimum, caught by the user on the contact sheet
(one branch of the label had no ridge in the image); a search over the full rotation (`rss2_refit_rotation.py`) gives dtheta -177.0 deg,
k (1.81, -0.45) mm, held-out NCC 0.84, in line with the other plates (105 usable frames; the wrong labels are kept aside in
`gs_blender/real_s2_kin_all__wrong_rotation_pattern_04_3_lines_angle_2`). Random recovered frames of every object were checked by the
user on `figs/recovered_s{1,2}.jpg` (2026-11-13): all other objects correct.
Roots: `gs_blender/real_filtered_kin_plus` (session_000 = link to `real_filtered_kin`, same indices, so existing splits and label subsets stay
valid; session_001 = the 4,964 recovered presses) and `gs_blender/real_s2_kin_all` (one session per run, 1,813 frames, `in_curated854` flag;
`kin_manifest.json` in both). The loader reads 9,503 and 1,813 frames (130 session-1 frames are skipped by the loader, cause not looked at).

### D5. Session-2 reference labels: what others do and what we can do

| Work | How the real reference pose is obtained |
|---|---|
| Tac2Pose (Bauza et al., IJRR 2023) | objects mounted at known poses; overhead camera, then refined until the simulated contact shape matches the observed one (same kind of image-based refinement as ours) |
| MidasTouch / YCB-Slide (Suresh et al., CoRL 2022) | OptiTrack markers on sensor and object, trajectories post-processed onto the mesh surface |
| YOTO (2026) | motion capture instead of arm forward kinematics |
| 3D Cal (2025) | a 3D printer as an automated prober: machine kinematics give the label |
| T-LESS / BOP | state the accuracy of the reference poses; BOP re-annotated its datasets; rule: reference error must be well below the method error |
| BOP-Distrib (Meden et al., WACV 2026) | per-image pose *distributions* under visual ambiguity; re-evaluation changes the ranking of methods |

Options for session 2: (a) replace the per-frame fits by one rigid correction per run estimated from all frames (no per-frame fitting, no manual
selection) and report its uncertainty by split-half agreement; (b) report session 2 with ambiguity-invariant quantities (dense depth metrics,
pose error only along observable directions), as BOP-Distrib argues; (c) state the reference accuracy in the paper (two refinements differ by
3.1° / 0.84 mm; within-run scatter 0.8 mm); (d) for the full paper, a short re-capture with a fiducial object in the same placement
(independent of the image evidence) or motion capture.

### D6. Session-2 reference: can it be made objective? and fusion on the real second session (2026-11-11)

**Rigid re-fit tested and rejected** (`rss2_s2_rigid_gt.py`, `rss2_s2_rigid_gt.json`, `rss2_s2_reference_precision.json`; 854 curated frames, 42 runs).
One correction per run (reference = recorded pose + run constant, leave-one-press-out) does not reproduce the curated labels:

| Check | Result |
|---|---|
| Re-rendering the stored reference from its pose | exact (1e-7 mm) |
| Residual of (curated − recorded) about a run constant | median 0.63 mm; adding one sensor-frame offset shared by all runs: 0.55 mm (no TCP-offset explanation) |
| Same press, different depths (repeatability of the per-frame fit) | 0.37 mm std |
| Press-to-press within a run | 1.02 mm std of press means; linear drift over a run 1.1 mm end to end |
| Split-half agreement of the run correction (32 runs) | median 0.94° / 1.09 mm, p90 3.4° / 2.8 mm |
| Agreement with the image (black-hat ridge mask IoU, 853 frames) | per-frame curated 0.307, rigid per run 0.240, recorded pose 0.171 |
| Curated vs rigid reference | depth-mask IoU 0.564; 0.75° / 0.99 mm (medians) |
| Deviation vs fit quality | Spearman −0.39 with the refined IoU; by object 0.07–0.12 mm (patterns 35, 37) up to 1.1–1.3 mm (2-lines 1_2, rod) |

So a rigid per-run reference would be *worse* by the only image evidence available, and it cannot be told from this data whether the
press-to-press deviations (≈ 1 mm) are imprint shifts on the gel or errors of the per-frame fits. Handling adopted: keep the curated labels
as the session-2 reference for **dense** metrics (the review checked contour overlays, i.e. exactly the directions the depth maps are
sensitive to; sliding along a ridge or by one period does not change the depth map), state its precision (0.4 mm within a press, ≈ 1 mm
press to press against a rigid model), and do not report session-2 pose errors below ≈ 1 mm / 2°. Quantitative claims rest on session 1.

**Session 1 predicts session 2.** Splitting the 162 scored pool frames by how far the recorded poses are from the reference:

| Session-2 subset | Stale-label translation error | Stale-label IoU | Controlled drift on session 1 (D1) | AlignTac labels IoU |
|---|---|---|---|---|
| patterns 01_3, 32, 35, 36 (n = 62) | 1.23 mm | 0.565 | 0.56 at 1 mm | 0.611 |
| other seven objects (n = 100) | 2.34 mm | 0.220 | 0.30 at 2 mm, 0.19 at 3 mm | 0.560 |

**Run-level fusion on the real second session** (`rss2_s2_fusion.py`, `rss2_s2_fusion_k25_{recal,teacher}.json`; K = 25, 1,066 pool frames, 45 runs,
scored on 162 frames against the curated reference; IoU / contact MAE):

| Labels | Aligner started from the recorded pose | from the teacher |
|---|---|---|
| Recorded pose, stale calibration | 0.352 / 0.504 | |
| Per touch (aligner) | 0.564 / 0.353 | 0.580 / 0.326 |
| Rigid run fusion, median | 0.478 / 0.418 | 0.466 / 0.415 |
| Rigid run fusion, observability-aware | 0.515 / 0.391 | 0.471 / 0.414 |
| Touch evidence where observable + run estimate elsewhere (MAP, ρ = 4) | 0.579 / 0.346 | 0.547 / 0.354 |
| Same with the rigidity estimated per run (adaptive) | 0.550 / 0.365 | 0.538 / 0.355 |

Against this reference a rigid run estimate is worse than the per-touch labels, and the combination is at best equal. The reference is
itself a per-frame image fit, so it favours per-touch methods and cannot settle whether fusion helps after a real re-placement.
On session 1 the adaptive estimator gives 0.824 / 0.144 on seen objects (rigid 0.898, per touch 0.719) and 0.683 / 0.261 on the unseen
objects (rigid 0.769, per touch 0.624): it does not separate aligner noise from non-rigidity well enough to match the rigid estimate
where the run is rigid. **Status of fusion: demonstrated on session 1 (whose reference is rigid by construction), not demonstrated on a
real re-placement.** Settling this needs an independent reference (open question 10).

## Open questions
1. **Drift number.** The paper's "per-run corrections averaged 11.4° / 1.6 mm" comes from `pose_calibration_new.json` (grid search on
   contact masks), which does not agree with the curated labels. Curated − recorded is 3.4° / 3.0 mm (means), 1.4° / 1.4 mm (medians).
   Which number goes into the abstract / Fig. 1? (Suggestion: the curated-based one, phrased as "re-placement moved the contact by
   1–3 mm and a few degrees", with the conventional-label row of T2 as the consequence.)
2. **SITR checkpoint.** The original under `gsrl/` is gone; the rebuilt copy reproduces stored numbers exactly. If you still have the
   original file, drop it into `VisTacFusion/weights/`.
3. **LOO-3 run dirs.** `runs/pilot150_A_loo3_{al,tp,oracle}` held 5-epoch fragments of the interrupted 11-01 runs and were
   retrained from scratch in place (rule 1 technically violated; no results were lost).
7. **T3 framing.** On unseen objects AlignTac matches the teacher on dense metrics and only wins on pose. Present as "mesh-only
   labeling of new objects reaches teacher accuracy" (defensible) rather than as an improvement; or invest in an aligner
   that generalizes better across objects (more seen objects / synthetic frames of the new mesh) before the RSS deadline?
4. **P2-8**: stop here (recommended) or try a per-press offset model?
5. Two-line patterns stay at IoU ≈ 0.4 for every method on session 2; confidence filtering will mostly drop them.
6. **Mean teacher** gives nothing over Labeled only at K = 25 (T1). Keep it in T1 as the semi-supervised baseline (3 seeds at w = 1)
   or drop it from the paper and mention it in the text only?
8. **Session-2 reference labels are fitted, not calibrated.** They come from a per-frame mask-IoU refinement against the predicted depth of an
   earlier model, then visual review (details in PAPER_NOTES 2026-11-10). Two independent refinements of the same 28 frames differ by a median
   of 3.1° / 0.84 mm, so session-2 pose errors below about 2–3° / 1 mm are inside the reference noise. Options: (a) state this in the paper and
   report session 2 mainly with dense metrics; (b) hand-annotate ridge keypoints on ~100 session-2 frames as an independent reference;
   (c) run the drift study as a controlled experiment on session 1, whose labels are calibration-based.
9. **Method premise.** Run-level fusion (D3) lifts label IoU from 0.72 to 0.90 on session 1 and explains the unseen-object and session-2
   weaknesses, but it uses the robot readings of the unlabeled frames. Adopt it as the core of the RSS version ("self-calibrating labeling
   from an uncalibrated robot and a mesh") or keep the pose-free per-frame method and report fusion as an extension?
10. **Independent reference for a real re-placement.** Neither the session-2 pose accuracy nor the value of run-level fusion after a real
    re-placement can be decided with image-fitted references. A short capture would settle both: in each new placement (a) press an
    isotropic pattern (35 or 37; their fits are self-consistent to 0.1 mm) to obtain the placement independently, (b) repeat a few presses at
    identical commanded poses to measure press-to-press repeatability of the imprint. About one hour on the robot. Do it before the full paper?
11. **Label conversion (D8).** The real labels of both sessions place the mesh with an un-rotated end-effector translation; with the
    translation rotated by the tool yaw, presses agree with each other to 0.2 mm instead of 1.1 - 1.8 mm. Proposed: (a) rebuild corrected
    label roots for both sessions under new names (per object and session: one translation constant, one rotation constant, lever arm;
    all frames, including the third the filter deleted), (b) verify on held-out frames and on the line objects, (c) re-run the main
    tables on the corrected labels. This replaces the re-capture as the first step (rigidity is answered; session 2 gets a
    calibration-based reference from existing data). It changes every number and the size of the drift the paper motivates with, and
    the ICRA VisTacFusion real-data labels come from the same conversion. Go ahead with (a) and (b)? Is the original session-1 conversion
    script (`reorganize_to_sim_format.py`, not on this server) available?
    **Update 2026-11-13:** (a) and (b) done on the user's go-ahead (D9). Open: (c) re-run the main tables on the corrected roots, and how to
    frame the paper now that the real re-installation offset is about 0.4 mm / under 1.2 deg (one plate 18 deg) instead of millimetres.
    **Update 2026-11-14:** (c) done for the K = 25 minimal set (D11). With correct GT, AlignTac's in-session margin over Labeled only is
    IoU +0.004 (old labels: +0.066). Most paper tables (`B_`, `T_`, `P4_` families) still use the old `real_filtered` labels.
12. **Recovered presses.** `rfp` is worse than `rf` on dense metrics (session 2 IoU 0.820 vs 0.853). Keep them out of the pool, or switch
    to one unified session-1 pool with an even-interval train / val / test split (needs a full chain re-run, D11 "Split facts")?
    The user prefers no artificial session_000 / session_001 distinction; decision on the re-split pending.
13. **Where the method has headroom.** In-session K = 25 is near saturation (Labeled only 0.909, oracle 0.934). Candidates: AlignTac at
    K = 10 / 50 on the corrected labels (Labeled-only teachers `kin_k{10,50}_realonly` exist), and session-2 adaptation (14).
14. **Cross-session.** The session-2 rotation gap is a yaw-coverage part plus a larger real session shift (D12, corrected with
    `best_pose.pt`). Report with a yaw-matched session-1 control and Rot calib. The session-2 adaptation re-run (K = 25) was started on
    the user's go-ahead (D14), with the paper's press split. K = 100 block: user (2026-11-14) wants the K = 25 result first, then decides.
    **Update 2026-11-15:** K = 25 adaptation done (D14): rotation 10.97° -> 7.51°, translation −28 %, IoU −0.027. K = 100: user (2026-11-15) said run it; queued, D16. Pose-only session-2 adaptation (to keep the IoU) queued too, D16.
15. **Paper claim after the label fix.** With correct GT, AlignTac's dense gain over Labeled only is gone (zero-shot 854 frames IoU
    0.874 vs 0.876); its pose gain stays (rot 16.8° → 11.9° zero-shot, 5.65° → 3.12° in-session, trans −30 %). Controls point to the
    aligner's corrected poses as the cause (`rf0` 5.69°, `st` 7.69°). Reframe around few-label pose and cross-session pose? K = 10
    (`kin_k10_realonly` exists) would show whether a dense gain reappears with fewer labels. User raised the question; undecided.
    **Update 2026-11-15:** K = 10 done (D15): no dense gain (AlignTac dense is worse); pose gain larger (9.8° → 4.4°, −55 %). AlignTac K = 25 rotation = Labeled only K = 100.

## D11. Re-run on the corrected labels (started 2026-11-13 17:51, in progress)

Decision (user, 2026-11-13): use the corrected labels; the 4,964 recovered session-1 presses are **unlabeled pool only for now**
(test set = the same 530 testA frames, K=25 labeled frames unchanged). **After the minimal set finishes, ask the user whether later
runs keep this allocation.** The 14 old-label fold-2 jobs were stopped (their run dirs are kept, unfinished).

Pipeline `ablation/pilot_robosoft/rss2_kin_chain.sh` (same steps/arguments as the paper's K=25 chain; log `outputs/rss_logs/rss2_kin_chain.log`),
queue `outputs/rss_logs/rss2_jobs_kin.tsv` (GPUs 1-3, 3 per GPU; chain steps on GPU 0), evaluation mode `kin` of `rss2_train.sh`:
`rss2_kin_testA_results.json` (530 testA frames, corrected labels) and `rss2_kin_s2_results.json` (session 2, 1,813 frames, corrected labels).

| Run (`rss2_` + name, seeds 0-2) | Training data |
|---|---|
| `kin_k25_realonly` | Labeled only (300 frames, `real_filtered_kin`); seed 0 = teacher |
| `kin_k25_st` | + teacher labels on the pool (`real_pseudo_kin_k25_ng`) |
| `kin_k25_rf0` | + mesh at the teacher pose (`real_pseudo_kin_k25_tp0`) |
| `kin_k25_rf` | AlignTac, same pool as before (`real_pseudo_kin_k25_al`) |
| `kin_k25_rfp` | AlignTac, pool + recovered presses (`real_merge_kin_k25_rfp`) |
| `kin_k{10,50,100}_realonly`, `kin_all_oracle` (seed 0) | Labeled only at other K (teachers for later chains); all 3,667 pool labels (upper bound) |

Renderer `outputs/rss2_tactile_gan_kin_k25`, aligner `outputs/rss2_aligner_kin_k25`. Pool note: the teacher config excludes the testA
frames, so the pseudo-labeled pool is 3,367 frames (the old chain labeled 3,897 and excluded the test frames at student time; the
student training set is the same).

**Results (2026-11-14; all runs finished, 3 seeds mean ± std unless noted).** Rot calib = rotation error after removing a per-object
constant offset (circular median), as computed by `eval_cross_session.py`. Trans L1 is in normalized units.
CORRECTION (2026-11-14, later the same day): the two tables below take **every** column from `best_depth.pt`. The paper reports pose
from `best_pose.pt` (keys `*_bp`). Pose from `best_pose.pt`:

| Pose at `best_pose.pt` | testA Rot (°) | testA Rot calib | testA Trans | s2 Rot (°) | s2 Rot calib | s2 Trans |
|---|---|---|---|---|---|---|
| All labels (oracle, 1 seed) | 2.83 | 2.76 | 0.030 | 12.65 | 7.00 | 0.083 |
| Labeled only | 5.65 ± 0.03 | 5.51 ± 0.02 | 0.055 | 18.95 ± 0.40 | 7.29 ± 0.16 | 0.099 |
| Teacher-label self-training (`st`) | 7.69 ± 0.07 | 7.53 ± 0.12 | 0.073 | 22.96 ± 1.37 | 8.02 ± 0.96 | 0.111 |
| Mesh at teacher pose (`rf0`) | 5.69 ± 0.03 | 5.54 ± 0.06 | 0.056 | 18.70 ± 0.36 | 6.96 ± 0.35 | 0.096 |
| **AlignTac (`rf`)** | **3.12 ± 0.03** | 3.06 ± 0.04 | 0.039 | **13.40 ± 0.21** | 7.12 ± 0.11 | 0.087 |
| AlignTac + recovered pool (`rfp`) | 2.76 ± 0.03 | 2.72 ± 0.03 | 0.038 | 13.02 ± 0.07 | 8.55 ± 0.16 | 0.084 |

At the pose checkpoint the seed spread is small (≤ 0.4°) and AlignTac's rotation gain is large and clean: testA 5.65° → 3.12°
(oracle 2.83°, about 90 % of the gap), session 2 18.95° → 13.40°.

Pseudo-label quality (`--eval-gt`, chain log): original pool 3,367 frames, mesh IoU 0.897 / cMAE 0.097 / rot 0.95°; recovered pool
4,345 frames, mesh IoU 0.765 / cMAE 0.186 / rot 6.72° (teacher alone: 0.641 / 0.151 / 14.74°).

testA (530 frames)

| Method | IoU | cMAE | Rot (°) | Rot calib (°) | Trans L1 |
|---|---|---|---|---|---|
| All labels (oracle, 1 seed) | 0.934 | 0.040 | 3.65 | 3.27 | 0.036 |
| Labeled only | 0.909 ± 0.000 | 0.084 ± 0.000 | 7.55 ± 0.36 | 6.75 ± 0.35 | 0.070 ± 0.003 |
| Teacher-label self-training (`st`) | 0.767 ± 0.001 | 0.096 ± 0.001 | 12.67 ± 1.31 | 12.02 ± 1.14 | 0.098 ± 0.009 |
| Mesh at teacher pose (`rf0`) | 0.543 ± 0.036 | 0.243 ± 0.006 | 13.52 ± 1.08 | 12.69 ± 0.85 | 0.108 ± 0.007 |
| **AlignTac (`rf`)** | 0.913 ± 0.001 | 0.085 ± 0.004 | 6.91 ± 1.72 | 5.77 ± 1.02 | 0.062 ± 0.010 |
| AlignTac + recovered pool (`rfp`) | 0.901 ± 0.005 | 0.090 ± 0.004 | 6.58 ± 2.15 | 5.45 ± 1.44 | 0.060 ± 0.013 |

session 2 (1,813 frames, never trained on)

| Method | IoU | cMAE | Rot (°) | Rot calib (°) | Trans L1 |
|---|---|---|---|---|---|
| All labels (oracle, 1 seed) | 0.855 | 0.130 | 14.66 | 6.55 | 0.086 |
| Labeled only | 0.845 ± 0.001 | 0.140 ± 0.001 | 21.06 ± 0.30 | 6.52 ± 0.20 | 0.113 ± 0.000 |
| Teacher-label self-training (`st`) | 0.740 ± 0.004 | 0.143 ± 0.003 | 30.50 ± 3.03 | 6.27 ± 0.18 | 0.139 ± 0.018 |
| Mesh at teacher pose (`rf0`) | 0.497 ± 0.057 | 0.291 ± 0.007 | 31.65 ± 2.43 | 6.43 ± 0.04 | 0.150 ± 0.005 |
| **AlignTac (`rf`)** | 0.853 ± 0.001 | 0.135 ± 0.005 | 18.58 ± 2.15 | 5.98 ± 0.39 | 0.111 ± 0.015 |
| AlignTac + recovered pool (`rfp`) | 0.820 ± 0.019 | 0.145 ± 0.004 | 17.27 ± 2.65 | 7.04 ± 1.15 | 0.098 ± 0.009 |

Reading:
- The corrected labels remove most of AlignTac's old **dense** margin. Old labels (testA): Labeled only → AlignTac IoU 0.674 → 0.739
  (+0.066). Corrected labels: 0.909 → 0.913 (+0.004). The pose margin stays: corrected labels at `best_pose.pt` 5.65° → 3.12°. The old Labeled-only depth was poor because its GT
  was misplaced; with correct GT, 300 labels already reach IoU 0.909 (oracle 0.934), so there is little in-session headroom at K = 25.
- Dense: `rf`'s gain over Labeled only is small but clean (IoU in-session +0.004, session 2 +0.008, std ≤ 0.001).
  Pose (at `best_pose.pt`, table above): large and clean (testA rot 5.65° → 3.12°, trans 0.055 → 0.039; session 2 18.95° → 13.40°).
  (An earlier version of this bullet said the rotation gains were inside the seed spread; that came from `best_depth.pt`.)
- `rfp` (recovered presses as extra unlabeled pool) is **worse** than `rf` on dense metrics, most clearly on session 2
  (IoU 0.820 ± 0.019 vs 0.853 ± 0.001; seed 0 alone 0.797). At `best_pose.pt` its pose is slightly better than `rf` in session 1
  (rot 2.76° vs 3.12°) and on session 2 raw (13.02° vs 13.40°), but its calibrated session-2 rotation is worse (8.55° vs 7.12°).
  So `rfp` trades dense accuracy for a little in-session pose. The recovered pool's pseudo-labels are worse (mesh IoU 0.765 vs 0.897).
  CORRECTION: on 2026-11-14 the assistant first reported rfp from two finished seeds as "depth only slightly worse, pose better";
  the third seed changed this.
- Split facts (for the allocation decision): the recovered presses are the same capture as `session_000` (identical `session.json`,
  manifest `session: s1`; both keep `original_sample_id`, 9,633 presses, no id collisions). In `rfp`, the 501 recovered presses with
  index % 10 == 0 never entered training (pseudo_label.py skips the val slot and the chain did not pass `--link-val`). A unified
  even-interval split by capture order (rank % 10 in {5, 8} test, rank % 10 == 0 val) would give 6,741 pool / 968 val / 1,924 test,
  but needs the whole chain re-run (new K = 25 frames, new test set).

## D12. Session 2 with the corrected labels: labels are right, the rotation gap is yaw coverage + a real session shift (2026-11-14)

Scripts in the session scratchpad (`s2_label_check.py`, `yaw_bias.py`, `subsess.py`, `dist.py`, `eval_sym.py`, `offset.py`,
`inrange.py`, `sameband.py`, `sameband_rf.py`, figures `s1_vs_s2_page{1,2}.png`, `s2_label_pairs_page{1,2}.png`); not committed.

1. **The session-2 labels match the tactile images.** Mesh-at-label vs stored GT depth: IoU 0.951 (s1) / 0.941 (s2), but this is
   circular (both come from the same kinematic model). The independent test: sweep a yaw offset and find the offset that best aligns
   the mesh footprint with the measured contact (image minus background). s1: median +1.0°, mean |offset| 1.50°, 93 % within ±3°;
   s2: median +1.0°, mean |offset| 3.18°, 78 % within ±3°. No systematic bias; session 2 is about twice as noisy. Per sub-session,
   `session_007` is off (+29° to +50°, inconsistent between frames) but has only 12 frames. Visual check of 24 random s2 frames
   (label outline over contact): aligned except two frames a few degrees off and one press mostly outside the gel. The −177° and +21°
   fitted dθ of `pattern_04_3_lines_angle_2` / `pattern_06_5_lines_angle_1` in `real_s2_kin_all/kin_manifest.json` are 360°-wrap /
   absorbed-constant artifacts; their labels align with the images (median offset +2° / +1°).
2. **Not a symmetry artifact.** Six objects are rotationally symmetric (k = 2: the three two-line patterns and 31_rod; k = 3:
   04_3_lines_angle_1; k = 5: 06_5_lines_angle_1). Folding the model's rotation error by the object's symmetry changes nothing
   (all errors are below half the period).
3. **The model has a per-object constant yaw bias on session 2 only.** Labeled only (seed 0), signed circular-median error per object:
   testA −7.3° … +4.0°; session 2 +4.0° … +38.8° (session-wide +20.6°, except 31_rod +4.0° and 32 −10.4°). Removing it leaves
   2.8–10.8° on session 2, the same range as testA (4.5–13°). This is why Rot (21.06°) and Rot calib (6.52°) differ so much.
4. **Session 2 covers a narrow yaw band at one edge of session 1's range.** Per object, s1 spans about 90° of yaw, s2 about 25°,
   placed at the low end of the s1 range (e.g. 01_2_lines_angle_1_2: s1 −39.5° … +47.8°, s2 −44.7° … −21.2°). 81 % of s2 frames lie
   inside the s1 range. Restricting session 2 to those frames barely helps (Labeled only 21.06° → 20.24°, bias +20.3° → +19.9°), so
   evaluating on the overlap is **not** a fix.
   NOTE: items 3–5 were computed with `best_depth.pt`. Item 5 was re-run with `best_pose.pt` (the paper's pose checkpoint),
   which changes the conclusion; see the CORRECTED table at the end of item 5. Items 3–4 were not re-run.
5. **Decomposition with a yaw-matched session-1 control.** Session-1 frames that fall inside each object's s2 yaw band and were never
   trained on by either model (testA + val slots, 110 frames), 3 seeds:

   | Model | s1 outside band: bias / rot | **s1 inside s2 band**: bias / rot | s2: bias / rot | session part of the bias |
   |---|---|---|---|---|
   | Labeled only | −0.5° / 7.06° | +8.7° ± 1.2 / 11.27° | +20.3° ± 1.2 / 21.06° | ≈ +11.6° |
   | AlignTac (`rf`) | −0.8° / 6.34° | +4.9° ± 3.0 / 9.33° | +16.4° ± 3.4 / 18.58° | ≈ +11.5° |

   (With 474 band frames unseen by Labeled only, its band bias is +9.4° / 12.76°.) About half of the session-2 rotation bias appears on
   session 1 at the same yaw: the band is at the edge of the training distribution, where K = 25 gives each object only a few labels.
   AlignTac roughly halves this edge part (pseudo-labels cover the whole pool), which is all of its session-2 rotation gain; the
   remaining ≈ +11.5° is a genuine session shift that no session-1-only training touches. The all-labels oracle still has
   14.66° raw / 6.55° calibrated on session 2.

   **CORRECTED with `best_pose.pt`** (same frames, same seeds; `sameband_rf_bp.py`):

   | Model | s1 outside band: bias / rot | s1 inside s2 band: bias / rot | s2: bias / rot | session part of the bias |
   |---|---|---|---|---|
   | Labeled only | −0.7° / 5.19° | +3.8° ± 0.1 / 8.18° | +16.1° ± 0.8 / 18.95° | ≈ +12.3° |
   | AlignTac (`rf`) | 0.0° / 2.89° | +0.9° ± 0.1 / 4.04° | +8.5° ± 0.8 / 13.40° | ≈ +7.6° |

   At the pose checkpoint the yaw-edge part is smaller (+3.8°, about a quarter of Labeled only's session-2 bias) and AlignTac nearly
   removes it (+0.9°). The session shift is the larger part, and AlignTac **also** reduces it (+12.3° → +7.6°). The statements above
   ("halves the edge part", "the remaining ≈ +11.5° ... no session-1-only training touches") hold only for `best_depth.pt` and are
   superseded.
6. **Reporting.** Session-2 rotation should be reported next to the yaw-matched session-1 control (same objects, same yaw band) and
   with Rot calib; otherwise "cross-session" mixes a yaw-coverage effect with the session shift. Old-label P0-3 (top of this file)
   already showed the method's answer to the session part: AlignTac labels on unlabeled session-2 frames, no recalibration
   (rot 10.2° → 5.4–7.8° on the old session-2 test half). That experiment has not been re-run on the corrected labels.
   **Update:** re-run started 2026-11-14 on the user's go-ahead, see D14.

## D13. Zero-shot cross-session: old-label vs corrected-label students on the same frames (2026-11-14)

`rss2_zeroshot_c854.json` (the paper's 854 zero-shot frames, corrected GT `real_s2_kin_curated854`) and
`rss2_zeroshot_oldlabels_s2kin.json` (old-label students on all 1,813 frames; corrected-label students from `rss2_kin_s2_results.json`).
K = 25, 3 seeds each. Old-label students: `pilot150_T_k25_realonly` + `rss2_T_k25_realonly_seed{1,2}`, `pilot150_T_k25_semipm` +
`rss2_T_k25_semipm_seed{1,2}`, `pilot150_T_k25_rf{,_seed1,_seed2}`. Dense metrics at `best_depth.pt`, pose at `best_pose.pt`.

Same 854 frames as the paper, corrected GT

| Method | labels | cMAE | IoU | Normal (°) | Rot (°) | Rot calib (°) |
|---|---|---|---|---|---|---|
| Labeled only | old | 0.310 | 0.670 | 28.2 | 15.0 | 5.9 |
| Labeled only | corrected | **0.125** | **0.874** | **11.8** | 16.8 | 6.0 |
| Self-training | old | 0.277 | 0.610 | 24.1 | 17.7 | 5.8 |
| Self-training | corrected | **0.126** | **0.757** | **11.5** | 20.0 | 6.1 |
| AlignTac | old | 0.263 | 0.700 | 25.2 | 10.9 | 6.0 |
| AlignTac | corrected | **0.123** | **0.876** | **11.9** | 11.9 | 6.1 |

All 1,813 session-2 frames, corrected GT

| Method | labels | cMAE | IoU | Normal (°) | Rot (°) | Rot calib (°) |
|---|---|---|---|---|---|---|
| Labeled only | old | 0.329 | 0.669 | 28.3 | 17.0 | 7.2 |
| Labeled only | corrected | **0.140** | **0.845** | **13.0** | 19.0 | 7.3 |
| Self-training | old | 0.294 | 0.630 | 23.9 | 20.9 | 7.5 |
| Self-training | corrected | **0.143** | **0.740** | **12.7** | 23.0 | 8.0 |
| AlignTac | old | 0.279 | 0.698 | 25.4 | 12.5 | 7.0 |
| AlignTac | corrected | **0.135** | **0.853** | **12.8** | 13.4 | 7.1 |

For reference, the old-label students scored against the old session-2 GT (854 frames, `cross_session_fv`, seed 0):
Labeled only 0.344 / 0.608 / 31.3° / rot 16.2°; self-training 0.330 / 0.588 / 28.0° / 18.7°; AlignTac 0.295 / 0.650 / 27.6° / 10.9°.

Reading: on the same frames, judged by the corrected GT (which matches the tactile images better than the old one, D9 / D12), the
corrected-label students are far better on every dense metric (contact MAE more than halved, IoU +0.17–0.20, normal error halved).
Rotation is about the same: raw 1–2° worse, calibrated identical (≈ 6° / 7°), so the raw difference sits in the per-object constant
offset (possibly related: the old label convention carried a dθ of about +2.8° on every object, D9; not tested). AlignTac beats Labeled only on rotation with both
label sets (corrected: 11.9° vs 16.8° on the 854 frames).

## D14. Label-free cross-session adaptation re-run on the corrected labels (started 2026-11-14 20:51, done 2026-11-15)

Paper Table "second session" (rows "+ session 2"), K = 25. Same procedure and arguments as the paper's chain
(`rss2_build_roots.sh`, `real_pseudo_s2_k25_{ng,al}`, `real_merge_k25_{rf,semipm}_s2`), with the corrected-label teacher
(`rss2_kin_k25_realonly`), renderer (`rss2_tactile_gan_kin_k25`) and aligner (`rss2_aligner_kin_k25`).
Chain `ablation/pilot_robosoft/rss2_kin_s2adapt.sh` (log `outputs/rss_logs/rss2_kin_s2adapt.log`), split `rss2_kin_s2_split.py`.

- Split: the paper's press split (`s2_pool_presses.json`, presses alternated per object) applied to the corrected session-2 frames.
  `real_s2_kin_pool` 909 frames (98 presses; images only, poses discarded; 798 pseudo-labeled after the val slots), test
  `real_s2_kin_testhalf` 904 frames (90 presses) and `real_s2_kin_testhalf_c464` 464 frames (= the paper's 464 test-half frames, curated).
  Pool and test presses are disjoint; one curated test press has no frame in `real_s2_kin_all` (dropped as background / no ridge).
  The old pool had 1,208 frames because it still contained the background / no-contact frames dropped on 2026-11-13.
- Session-2 pool label quality against the corrected GT: teacher IoU 0.637 / cMAE 0.160 / rot 20.09°; aligned mesh IoU 0.740 /
  cMAE 0.201 / rot 8.94° (798 frames).
- Students `rss2_kin_k25_{rf,st}_s2{,_seed1,_seed2}` (merged roots `real_merge_kin_k25_{rf,st}_s2`, 4,937 label files each;
  configs `data_kin_k25_{rf,st}_s2.yaml`), eval mode `kins2` of `rss2_train.sh` -> testA (`rss2_kin_testA_results.json`) and
  `s2test` / `s2half` (`rss2_kin_s2adapt_results.json`). The zero-shot rows (`kin_k25_{realonly,st,rf}`, 3 seeds) are evaluated on
  the same test frames by the chain. `rss2_finisher.sh` updated so `kin_*_s2*` runs are evaluated on the test presses only.
- Not done: the K = 100 block of the paper table (needs a corrected-label K = 100 chain: renderer, aligner, session-1 pool labels).

**Results** (3 seeds, mean ± std; dense at `best_depth.pt`, pose at `best_pose.pt`; Rot calib is diagnostic only).

Test half, curated (`s2half`, 464 frames = the paper's test half):

| Row | IoU | cMAE | Normal ° | Rot ° | Rot calib ° | Trans |
|---|---|---|---|---|---|---|
| Labeled only | 0.878 ± 0.001 | 0.124 ± 0.001 | 11.86 | 15.34 ± 0.81 | 5.04 | 0.087 |
| Self-training | 0.760 ± 0.003 | 0.127 ± 0.003 | 11.67 | 18.91 ± 0.63 | 4.97 | 0.092 |
| + session 2 | 0.723 ± 0.012 | 0.130 ± 0.004 | 11.70 | 18.39 ± 0.77 | 4.68 | 0.093 |
| AlignTac | 0.877 ± 0.003 | 0.124 ± 0.007 | 11.98 | 10.97 ± 0.21 | 5.39 | 0.076 |
| + session 2 | 0.850 ± 0.009 | 0.126 ± 0.004 | 12.40 | **7.51 ± 0.20** | 5.45 | **0.055** |

Test presses, all usable frames (`s2test`, 904 frames):

| Row | IoU | cMAE | Normal ° | Rot ° | Rot calib ° | Trans |
|---|---|---|---|---|---|---|
| Labeled only | 0.851 ± 0.000 | 0.141 ± 0.001 | 13.00 | 18.21 ± 0.57 | 6.76 | 0.094 |
| Self-training | 0.747 ± 0.003 | 0.145 ± 0.004 | 12.69 | 21.76 ± 1.07 | 6.70 | 0.106 |
| + session 2 | 0.717 ± 0.011 | 0.148 ± 0.004 | 12.69 | 20.93 ± 0.42 | 5.87 | 0.108 |
| AlignTac | 0.857 ± 0.002 | 0.137 ± 0.006 | 12.80 | 12.83 ± 0.22 | 6.09 | 0.083 |
| + session 2 | 0.830 ± 0.007 | 0.139 ± 0.005 | 13.31 | **10.06 ± 0.21** | 7.43 | **0.060** |

Session-1 testA side effect of adding the session-2 pool: none (AlignTac 0.913 / 3.12° / 0.039 -> 0.911 / 3.12° / 0.039;
Self-training 0.767 / 7.69° -> 0.771 / 7.66°).

Reading:
- The paper's adaptation claim holds on the corrected labels and is a bit stronger: rotation 10.97° -> 7.51° (paper 10.4° -> 7.9°),
  translation −28 % (0.076 -> 0.055). Seed std ≤ 0.2°, so the gain is far outside noise. Labeled only -> AlignTac -> + session 2:
  15.3° -> 11.0° -> 7.5°.
- The gain is in the per-object constant offset (raw rotation drops, Rot calib does not), i.e. the session bias of D12 — the part the
  zero-shot model could not remove.
- Cost: dense metrics drop (IoU 0.877 -> 0.850, normal +0.4°; the paper's old drop was 0.661 -> 0.650). The session-2 pool mesh labels
  have IoU 0.740 against the corrected GT, below the model's own 0.877, so they pull the dense heads down. Not tested: using the
  session-2 pool for the pose loss only (dense loss masked on those frames).
- Self-training does not adapt (rotation 18.9° -> 18.4°, IoU drops further).

## D15. K = 10 on the corrected labels (queued 2026-11-14 21:33; done 2026-11-15 09:26)

Question 15: does a dense gain reappear with fewer labels? Chain `ablation/pilot_robosoft/rss2_kin_chain_k.sh 10` (log
`outputs/rss_logs/rss2_kin_chain_k10.log`) waits until the six D14 students have finished, then runs on the GPU with most free memory:
renderer `rss2_tactile_gan_kin_k10` (`--per-object 10 --min-steps 30000`, the K = 25 recipe; the old K = 10 renderer's arguments are
not recorded), aligner `rss2_aligner_kin_k10` (8,000 steps, real only, as the old `aligner_k10_realonly` log shows), teacher
`rss2_kin_k10_realonly` (trained 2026-11-13), labels `real_pseudo_kin_k10_{ng,al}`, students `kin_k10_realonly_seed{1,2}`,
`kin_k10_{st,rf}{,_seed1,_seed2}` (eval mode `kin`: testA + session 2).

**Results (done 2026-11-15 09:26; 3 seeds; dense at `best_depth.pt`, pose at `best_pose.pt`).** Session 2 = `s2kin` (1,813 frames).
K = 10 aligned-mesh labels on the session-1 pool: IoU 0.841 / cMAE 0.143 / rot 3.05° (teacher 0.610 / 0.135 / 9.88°; 3,547 frames).

| Run | testA IoU | cMAE | Normal ° | Rot ° | Trans | s2 IoU | s2 cMAE | s2 Rot ° | s2 Rot calib ° |
|---|---|---|---|---|---|---|---|---|---|
| K=10 Labeled only | 0.895 | 0.110 | 10.43 | 9.81 ± 0.11 | 0.084 | 0.829 | 0.150 | 26.00 | 7.69 |
| K=10 Self-training | 0.712 | 0.116 | 11.30 | 12.46 | 0.089 | 0.704 | 0.149 | 27.62 | 8.07 |
| K=10 AlignTac | 0.873 ± 0.006 | 0.119 | 11.76 | **4.38 ± 0.05** | **0.048** | 0.801 | 0.157 | **19.87** | 8.66 |
| K=25 Labeled only | 0.909 | 0.084 | 8.83 | 5.66 | 0.055 | 0.845 | 0.140 | 18.95 | 7.29 |
| K=25 AlignTac | 0.913 | 0.085 | 9.31 | 3.12 | 0.039 | 0.853 | 0.135 | 13.40 | 7.12 |
| K=50 Labeled only (1 seed) | 0.921 | 0.068 | 7.55 | 4.40 | 0.038 | 0.853 | 0.131 | 17.27 | 7.68 |
| K=100 Labeled only (1 seed) | 0.927 | 0.054 | 6.47 | 3.15 | 0.032 | 0.849 | 0.135 | 15.56 | 8.71 |
| All labels (oracle) | 0.934 | 0.040 | 5.39 | 2.83 | | | | | |

Reading (answers question 15):
- No dense gain at K = 10. AlignTac is worse than Labeled only on every dense metric (IoU −0.022, cMAE +0.009, normal +1.3°).
  The aligned-mesh depth labels (cMAE 0.143) are worse than the K = 10 Labeled-only model's own depth on testA (0.110), so they cannot teach it depth.
- The pose gain grows as labels get fewer: rotation 9.81° → 4.38° (−55 %), translation −43 %. AlignTac at K = 10 matches Labeled only at K = 50
  (4.40°). AlignTac at K = 25 (3.12°) matches Labeled only at K = 100 (3.15°), i.e. the same rotation with 4× fewer labels.
- Session 2 (zero-shot): rotation 26.0° → 19.9°; Rot calib does not improve. The gain is in the per-object offset, as at K = 25.
- Not tested: a session-1 variant that keeps the dense loss on true labels only and takes the pose from the aligned mesh labels.
  The new `pose_only_src` flag works per unit, not per frame, so it cannot do this yet.

## D16. K = 100 adaptation block and pose-only session-2 adaptation (queued 2026-11-15 06:45; user: run both when the GPUs are free)

**K = 100 (paper Table "second session", K = 100 block).**
- `rss2_kin_chain_k.sh 100` (log `outputs/rss_logs/rss2_kin_chain_k100.log`): renderer `rss2_tactile_gan_kin_k100`, aligner
  `rss2_aligner_kin_k100`, teacher `rss2_kin_k100_realonly` (exists), labels `real_pseudo_kin_k100_{ng,al}`, students
  `kin_k100_realonly_seed{1,2}`, `kin_k100_{st,rf}{,_seed1,_seed2}`. Same recipe as K = 10 / 25.
  The chain script now also waits until one GPU has ≥ 16 GB free before it starts (`MINFREE`), because the GPUs are shared.
- `rss2_kin_s2adapt_k.sh 100` (new; same steps as `rss2_kin_s2adapt.sh`, log `rss2_kin_s2adapt_k100.log`): waits for the K = 100
  chain's labels, then labels the session-2 pool (`real_pseudo_kin_s2_k100_{ng,al}`), builds `real_merge_kin_k100_{rf,st}_s2`, queues
  `kin_k100_{rf,st}_s2{,_seed1,_seed2}` (eval `kins2`). Once the K = 100 zero-shot students have finished, it evaluates them on the same
  test presses. Results go to `rss2_kin_s2adapt_results.json`.

**Pose-only session-2 adaptation (`kin_k25_rfpo_s2`, 3 seeds).** Question from D14: the session-2 pool mesh labels (IoU 0.740)
cost about 0.027 IoU. Same as `kin_k25_rf_s2` (same merged root, same 798 session-2 pool frames), except that the session-2 pool
frames get no depth / normal loss. They train the pose head only.
- Code: data key `real.pose_only_src` (substring of the unit's resolved path; here `/real_pseudo_kin_s2_`). Matching frames get
  `dense_valid = 0`, and `MultiTaskLoss` masks them out of depth / normal (and the mask BCE). The dense uncertainty term is gated
  the same way the pose term already was (`has_dense`).
- If no frame is pose-only, the old code path runs unchanged. Tested: identical loss when every frame is valid; the masked loss
  equals the loss on the valid subset; the flag marks exactly the 798 session-2 pool frames of the merged root.
- Config `data_kin_k25_rfpo_s2.yaml` (= `data_kin_k25_rf_s2.yaml` + `pose_only_src`); eval mode `kins2`.
  Started 06:45 on GPUs 0–2.
- **Results (done 2026-11-15 11:26; 3 seeds; dense at `best_depth.pt`, pose at `best_pose.pt`):**

| Run | s2half IoU | cMAE | Normal ° | Rot ° | Trans | s2test IoU | Rot ° | testA IoU / Rot ° |
|---|---|---|---|---|---|---|---|---|
| AlignTac (zero-shot) | 0.877 ± 0.003 | 0.124 | 11.98 | 10.97 | 0.076 | 0.857 | 12.83 | 0.913 / 3.12 |
| + session 2 | 0.850 ± 0.009 | 0.126 | 12.40 | 7.51 ± 0.20 | 0.055 | 0.830 | 10.06 | 0.911 / 3.12 |
| + session 2, pose only | **0.873 ± 0.006** | **0.121** | **11.90** | **7.55 ± 0.14** | **0.054** | **0.855** | **10.11** | 0.915 / 3.13 |

  Pose-only adaptation keeps the whole pose gain (7.55° vs 7.51°, translation the same). It also recovers the dense metrics to the
  zero-shot level (IoU 0.873 vs 0.877; cMAE and normal slightly better), with no side effect on session 1. It is the better
  "+ session 2" row. Whether the paper uses it is the user's call.
- Note: `vistacfusion/data/dataset.py` is git-ignored in this repo (the `.gitignore` rule `data`), so the dataset half of
  this change is not under version control (nor is the rest of the file).

## D17. Paper switches to pose-only session-2 adaptation; session-1 pose-only (dense on true labels only) (2026-11-15 18:30)

User (2026-11-15): use the pose-only adaptation in the paper, and try the same idea on session 1.

- **Session 1, `kin_k{10,25,100}_rfpo` (3 seeds each).** Same as `kin_k*_rf` (same root `real_pseudo_kin_k*_al`), except that only
  the K true labels train depth / normal; every pseudo-labeled frame (pose json `"rc"` = aligned mesh or `"pseudo"` = teacher) trains
  the pose only. New data key `real.dense_true_only` (per frame; `pose_only_src` stays per unit). Default off.
  Checked counts: K = 10 has 120 dense frames and 3,547 pose-only; K = 25 has 300 and 3,367; `data_kin_k25_rfpo_s2` is unchanged (798 pose-only).
  Configs `data_kin_k{10,25}_rfpo.yaml`. K = 100 config written by `rss2_kin_rfpo_k.sh 100` (waited for `data_kin_k100_rf.yaml`).
  Eval mode `kin` (testA + `s2kin`). K = 10 started 18:33 on GPUs 0–2.
- **Session-1 pose-only results (2026-11-16 00:45; 3 seeds, K = 100 rfpo 2 seeds so far; dense at `best_depth.pt`, pose at `best_pose.pt`;
  session 2 = `s2kin`, 1,813 frames):**

| K | Run | testA IoU | cMAE | Normal ° | Rot ° | Trans | s2 IoU | s2 cMAE | s2 Rot ° |
|---|---|---|---|---|---|---|---|---|---|
| 10 | Labeled only | 0.895 | 0.110 | 10.43 | 9.81 | 0.084 | 0.829 | 0.150 | 26.00 |
| 10 | AlignTac (rf) | 0.873 | 0.119 | 11.76 | 4.38 | 0.048 | 0.801 | 0.157 | 19.87 |
| 10 | AlignTac, pose only (rfpo) | **0.898** | **0.102** | **10.13** | 4.39 | 0.048 | **0.838** | **0.148** | **19.62** |
| 25 | Labeled only | 0.909 | 0.084 | 8.83 | 5.66 | 0.055 | 0.845 | 0.140 | 18.95 |
| 25 | AlignTac (rf) | 0.913 | 0.085 | 9.31 | 3.12 | 0.039 | 0.853 | 0.135 | 13.40 |
| 25 | AlignTac, pose only (rfpo) | 0.911 | **0.078** | **8.45** | 3.19 | 0.039 | 0.849 | 0.140 | 13.55 |
| 100 | Labeled only | 0.927 | 0.055 | 6.58 | 3.21 | 0.032 | 0.849 | 0.135 | 15.17 |
| 100 | AlignTac (rf) | 0.931 | 0.056 | 7.01 | 2.84 | 0.032 | 0.855 | 0.134 | 13.00 |
| 100 | AlignTac, pose only (rfpo) | 0.928 | **0.051** | **6.25** | 2.83 | 0.032 | 0.851 | 0.135 | 12.46 (1 seed) |
| | All labels (oracle) | 0.934 | 0.040 | 5.39 | 2.83 | | | | |

  Seed std ≤ 0.001 IoU / 0.001 cMAE / 0.09° normal / 0.05° rot for rfpo.
  Reading: pose-only keeps all of AlignTac's pose gain at every K, and it removes the dense cost. It also beats Labeled only on
  the dense metrics at every K: cMAE −7 % (0.110 → 0.102, 0.084 → 0.078, 0.055 → 0.051) and normal −0.3 to −0.4°, while the depth
  and normal heads see only the same K true labels as Labeled only. So the aligned poses of the unlabeled frames also help depth
  through the shared trunk. At K = 100, rotation reaches the all-label oracle (2.83°).
- **K = 100 session-2 pose-only adaptation**, `kin_k100_rfpo_s2` x 3 (`data_kin_k100_rfpo_s2.yaml` = `rf_s2` + `pose_only_src`),
  queued 18:40, for the paper table's K = 100 block. The K = 100 chain finished at 12:03 (aligned-mesh labels IoU 0.920 / cMAE 0.074 /
  rot 0.42°, 2,467 frames). The K = 100 `rf_s2` / `st_s2` adaptation students are training.
- **Paper.** The paper's Table "Second-session results" and all other tables still use the old labels. Pose-only runs exist only on
  the corrected labels. Plan: once the K = 100 pose-only seeds are in, rebuild the adaptation block of that table (both K) on the
  corrected labels with the pose-only "+ session 2" rows. Rewrite its caption and the "Label-free cross-session adaptation" paragraph.
  Flag that the rest of the paper is still on the old labels (open question 11c). No Overleaf push.
- Saved the paper as of 2026-10-30 (Overleaf commit `bf8b2b4`, 2026-10-28 20:39 UTC; no Overleaf or local paper commits on
  10-29 / 10-30): `paper/versions/AlignTac_2026-10-30.pdf` (8 pages) and `paper/versions/AlignTac_2026-10-30_long.pdf` (19 pages),
  compiled from that commit.

## D18. K = 50 chain and sensor-B pose-only runs (queued 2026-11-16 03:18; user: run everything)

- **K = 50, sensor A, corrected labels:** `rss2_kin_chain_k.sh 50` (renderer → aligner → labels → `kin_k50_realonly_seed{1,2}`,
  `kin_k50_{st,rf}` x 3) and `rss2_kin_rfpo_k.sh 50` (`kin_k50_rfpo` x 3 once `data_kin_k50_rf.yaml` exists). Gives the full
  K = 10 / 25 / 50 / 100 curve on the corrected labels.
- **Sensor B (GelSlim 4.0), pose-only:** `rss2_S_k{10,25,50,100}_maplnrpo_m` x 3 seeds = the paper's sensor-B AlignTac runs
  `pilot_S_k*_maplnr_m` (same label roots `real_pseudo_S_k*_m_al`, same 50-epoch recipe `train_pilot_e50_pm[_seedN].yaml`) +
  `real.dense_true_only`. Dense frames: K = 10 has 120 of 3,240; K = 100 has 1,200 of 3,240. Sensor-B labels are not affected by the
  session-1 label-conversion fix, so the existing Labeled-only and AlignTac sensor-B runs stay valid as baselines.
- Eval: new mode `sb` in `rss2_train.sh` (and an `S_*` rule in `rss2_finisher.sh`). Both run `eval_cross_session.py --root
  real_gelslim40_test_mesh --fixed-crop 1.0`, tags `sensorB_mesh` / `sensorB_mesh_bp`, into `sensorB_results.json`. The eval
  command was checked by re-evaluating `pilot_S_k25_maplnr_m`: it reproduced the stored entry exactly (IoU 0.9113, cMAE 0.0806, 1,620 frames).
- **K = 100 pose-only session-2 adaptation, first seed:** session-2 IoU 0.711 (s2half) vs 0.876 for `rf_s2`; session-1 testA normal
  (0.932). Unlike K = 25 (0.873). Waiting for seeds 1–2 before reading it; possibly the shared trunk adapts to session-2 images
  while the dense head gets no session-2 dense targets.
- **Session-1 pose-only models, zero-shot on the session-2 test presses** (2026-11-16; 3 seeds; s2half 464 frames):
  K = 25 `kin_k25_rfpo` IoU 0.883 / cMAE 0.124 / normal 11.64° / rot 11.17° / trans 0.077 (Labeled only 0.878 / 15.34°,
  rf 0.877 / 10.97°). K = 100 `kin_k100_rfpo` 0.884 / 0.121 / 11.20° / 10.87° (Labeled only 0.880 / 13.69°, rf 0.884 / 10.73°).
  So zero-shot, pose-only ties or slightly beats Labeled only on dense and keeps the rotation gain. Same picture on s2test (904).

## D19. What limits the aligned-mesh depth labels on sensor A (2026-11-16, label-level, no training)

`ablation/pilot_robosoft/diag/rss2_aligned_label_error_split.py K` (every 3rd aligned frame of `real_pseudo_kin_k<K>_al` vs the
corrected GT; mesh depth re-rendered with `B.VIEW = 0.017502`, which reproduces the stored labels exactly and the GT to 0.012 mm):

| K | rot err | trans err (mm) | press err (mm) | label cMAE / IoU | + GT press | + GT rot and xy |
|---|---|---|---|---|---|---|
| 10 | 2.89° | 0.80 | 0.064 | 0.146 / 0.838 | 0.122 / 0.835 | 0.084 / 0.953 |
| 100 | 0.45° | 0.32 | 0.028 | 0.074 / 0.920 | 0.066 / 0.921 | 0.061 / 0.949 |

The in-plane pose (mostly translation, 0.8 mm at K = 10) is the main limit, the press depth is the smaller one. So the aligned
labels' depth on sensor A is capped by the aligner's translation accuracy. To make the mesh depth labels useful there, the aligner's
translation would have to improve. That is a method change, not a quick fix.

## D20. Paper items re-run on the corrected labels: evaluation-only (A) and method-independent baselines (B, D) (started 2026-11-16 04:30)

User (2026-11-16): do A now; queue B, C, D. Items that depend on the AlignTac recipe (rf vs pose-only, pending the sensor-B pose-only
result) wait: `+ learned synth.`, the L1-search student (Table II), Fig. 6.

- **A, `rss2_kin_evalA.sh`** (log `rss2_kin_evalA.log`), K = 25 unless noted:
  1. L1-search labels `real_pseudo_kin_k25_rcp` (render-and-compare search without the aligner, keep 1/2, `--pose-all`,
     as the paper's `real_pseudo_k25_rcp`).
  2. Label pose errors of the Table II roots (`tp0`, `rcp`, `al`; teacher pose from `rc_fits.json`) → `rss2_kin_label_pose_errors.json`.
  3. Aligner convergence and basin (Fig. 7) on the 530 test frames → `rss2_kin_aligner_convergence.json`.
  4. Test-time refinement (Fig. 8), K = 10 / 25 / 100, Labeled only / rf / rfpo → `rss2_kin_pose_refine_results.json`
     (testA + `real_s2_kin_curated854`).
  5. Optimization baselines + basin sweep (session 1, `rss2_kin_fit_baselines_k25.json`) and on the session-2 pool
     (`rss2_kin_fit_baselines_s2_k25.json`).
  Scripts got path options with the old values as defaults: `aligner_convergence.py --prefix`, `eval_pose_refine.py --aligner-fmt
  --s2-root`, `label_pose_errors.py --roots --out`. Both corrected GT roots use the full gel view (`B.VIEW = 0.017502`): the
  re-render error is 0.01–0.02 mm, against 0.07–0.17 mm at the 0.816 crop.
- **B, `rss2_kin_baselines.sh`** (log `rss2_kin_baselines.log`): Table I / Fig. 4 rows, K = 10 / 25 / 50 / 100, 3 seeds, eval `kin`.
  Configs = `data_T_k<K>_<v>.yaml` with the real root set to `real_filtered_kin` (no other change):
  - `kin_k<K>_blender`: PBR.
  - `kin_k<K>_gank`: learned renderer (K). Sim images `samples_gkin_k<K>` come from the chain's K-shot renderer
    `rss2_tactile_gan_kin_k<K>`, trained with `--min-steps 30000`; the paper's K renderers trained about 70 epochs.
    None of its K-shot pairs is a testA frame (checked: 0 of 120 / 300 / 600 / 1,200).
  - `kin_k<K>_ganfull`: learned renderer (full). Renderer `rss2_tactile_gan_kinT` on every training pair, `--exclude-frames testA`,
    as `tactile_ganT`; sim images `samples_gkinT`.
- **D, `rss2_kin_loo.sh`** (log `rss2_kin_loo.log`): Table IV, held-out objects pattern_04_3_lines_angle_2 / pattern_31_rod /
  pattern_33. Students `kinloo_{realonly,blender,ganloo,ganloo_9obj,bgcondloo,ganfull}` x 3 seeds = `data_A_<v>.yaml` with the
  real root set to `real_filtered_kin`. Renderers `rss2_tactile_gan_kin{loo,bcloo,all}` → `samples_{gkin_loo,bckin_loo,gkin_all}`.
  New eval mode `loo` (`eval_masked.py` TEST split → `rss2_kinloo_masked.json`; pose from history.json), and a matching finisher rule.
  Dataset check: train 9,237 / val 346 / TEST 1,244 frames.
- New sim subdirs are written next to the existing ones in `renders_v3`; nothing existing is overwritten.

## D21. K = 100 pose-only session-2 adaptation: all three seeds (2026-11-16 05:40)

`kin_k100_rfpo_s2` s2half IoU 0.711 / 0.804 / 0.813 (mean 0.776) vs `rf_s2` 0.876 ± 0.002 and zero-shot 0.884. cMAE 0.116–0.120 (fine), full-image
MSE 0.009–0.016 (`rf_s2` 0.009), rotation at best_pose 5.92 / 6.08 / 6.14° (`rf_s2` 5.93°), session-1 testA IoU 0.932–0.933 (normal).
So the IoU drop is real at K = 100 (false depth outside the contact on session-2 images), while at K = 25 pose-only kept the IoU
(0.873 vs 0.850). Per recipe, IoU change vs zero-shot: rf_s2 −0.027 (K = 25) / −0.008 (K = 100); rfpo_s2 −0.004 / −0.108.
`rf_s2` (session-2 pool frames keep their mesh depth labels) is the more robust adaptation recipe; rotation is the same either way.
Decision on the paper's adaptation rows: together with the sensor-B pose-only result (user).

## D22. Sensor B (GelSlim 4.0): pose-only AlignTac vs original AlignTac (2026-11-16 07:10)

Runs `rss2_S_k{10,25,50,100}_maplnrpo_m` x 3 seeds (`data_S_k*_maplnrpo_m.yaml` = maplnr_m + `dense_true_only: true`), 50-epoch recipe,
eval `eval_cross_session.py --root real_gelslim40_test_mesh --fixed-crop 1.0` (1,620 frames), dense at best_depth, pose at best_pose (`_bp`),
translation in mm = trans_l1 * 20.5. Mean of 3 seeds (IoU std <= 0.006, rot std <= 0.16 deg).

| K | Run | IoU | cMAE | normal deg | rot deg | trans mm |
|---|---|---|---|---|---|---|
| 10 | Labeled only | 0.780 | 0.181 | 22.61 | 11.41 | 1.43 |
| 10 | AlignTac (original) | **0.855** | **0.121** | **19.70** | 8.72 | 1.13 |
| 10 | AlignTac pose-only | 0.805 | 0.158 | 21.42 | 8.71 | 1.14 |
| 25 | Labeled only | 0.849 | 0.127 | 19.50 | 8.61 | 1.17 |
| 25 | AlignTac (original) | **0.912** | **0.082** | **16.33** | 8.26 | 1.11 |
| 25 | AlignTac pose-only | 0.881 | 0.102 | 17.95 | 8.27 | 1.11 |
| 50 | Labeled only | 0.900 | 0.084 | 16.82 | **7.23** | **0.96** |
| 50 | AlignTac (original) | **0.933** | **0.063** | **14.80** | 8.16 | 1.10 |
| 50 | AlignTac pose-only | 0.921 | 0.067 | 15.62 | 8.18 | 1.10 |
| 100 | Labeled only | 0.933 | 0.067 | 14.99 | 8.00 | 1.03 |
| 100 | AlignTac (original) | **0.944** | **0.054** | **14.36** | 8.08 | 1.10 |
| 100 | AlignTac pose-only | 0.939 | 0.055 | 14.63 | 8.09 | 1.10 |

Findings:
- On sensor B the aligned-mesh dense labels carry most of the dense gain: pose-only keeps only about 1/3 to 1/2 of it (K=25 cMAE gain 0.045 -> 0.025).
  Pose is identical between the two (same pose labels).
- Contrast with sensor A (D17): there pose-only is slightly better on dense (K=25 cMAE 0.078 vs 0.085) and the original hurts dense at K=10.
- Session-2 adaptation (D16, D21): the original recipe (rf_s2) is stable across K; pose-only adaptation drops IoU at K=100 (0.776 vs 0.876).
- Recommendation: keep the original AlignTac (dense + pose from aligned mesh labels) as the single method on both sensors and for adaptation;
  report the sensor-A K=10 dense cost honestly (aligned-label translation error, D19). Pose-only stays an ablation at most (user: do not emphasize).
- Caveat for the paper: on sensor B at K >= 50 Labeled only has the better rotation (7.23 deg at K=50 vs 8.16) — the pose gain on sensor B is
  only at K <= 25.

## D23. Evaluation-only items (A) on the corrected labels: results (rss2_kin_evalA.sh, done 2026-11-16 07:31)

Full log: `outputs/rss_logs/rss2_kin_evalA.log`. JSONs: `rss2_kin_label_pose_errors.json`, `rss2_kin_aligner_convergence.json`,
`rss2_kin_pose_refine_results.json`, `rss2_kin_fit_baselines_k25.json`, `rss2_kin_fit_baselines_s2_k25.json`; L1-search labels in `real_pseudo_kin_k25_rcp`.

- Label pose error vs GT (K=25, 3,367 unlabeled frames): teacher 5.76 deg / 1.14 mm -> L1 search (no aligner) 2.08 deg / 0.73 mm -> aligner 0.95 deg / 0.45 mm.
- L1-search labels (keep 50%): kept mesh labels IoU 0.865 cMAE 0.140 rot 0.80 deg.
- Aligner convergence (testA, init rot error r): r=15 -> 0.52 deg, r=20 -> 0.70, r=25 -> 1.73, r=30 -> 3.49 (10 iterations; most gain in 3).
- Test-time refinement with the aligner (rot deg, testA / session 2): K=25 rf 3.17 -> 0.71 / 12.02 -> 3.22; K=10 rf 4.45 -> 2.03 / 17.48 -> 7.33;
  K=100 rf 2.83 -> 0.39 / 10.40 -> 2.43. Labeled-only students gain as much (K=25 5.66 -> 0.95), so refinement is method-independent.
- Optimization baselines, session 1, from GT + perturbation (rot deg, IoU): aligner stays below 2 deg up to 25 deg (0.41/0.41/0.55/1.77/3.36 at
  10/15/20/25/30); gradient descent 0.47/1.03/5.03/8.94/13.84, ICP 2.36/5.06/7.50/9.56/12.44, grid 0.51/1.52/6.51/12.63/19.39. Aligner is
  4-6 s for 188 frames vs gd ~80 s.
- Session-2 pool from teacher init (133 frames): aligner rot 8.77 (med 0.60, 80.5% < 5 deg) vs gd 7.56 (med 0.74, 78.2%), icp 13.42, grid 11.76;
  with global init the four are close (IoU 0.81-0.82, med 1.4-2.0 deg). On session 2 the aligner is not clearly better than gd on the mean.

## D24. Session 2 / sensor B: diagnosis and method improvements (2026-11-16 21:00-21:45)

User request: AlignTac should be the best on session 2 and on sensor B; think of improvements. Also queued (user OK):
sensor-B baselines on the mesh labels, `rss2_S_k{10,25,50,100}_{blender_m,gan40m,semipm_m}` x 3 seeds (50-epoch recipe, eval `sb`;
`data_S_k*_blender_m.yaml` = `data_S_k*_blender.yaml` with the real root swapped to `real_gelslim40_train_mesh`).

**Sensor-B 8 deg diagnosis** (`diag/rss2_sensorB_pose_diag.py`, `rss2_sensorB_pose_diag.json`, per-frame errors, seed 0, best_pose):
not symmetry and not a few outliers: modulo-180 error only 0.6-0.8 deg lower, > 30 deg frames 1.2-2.7 %, median 4.5-5.8 deg, trimmed-95 % mean 5.4-6.7 deg.
Worst object pattern_37 (mean 20 deg, median 7.4, mod180 11-12: partly two-fold); line patterns 8-11 deg; others 3-5 deg.
The aligned pose labels are 0.8-2.3 deg (D22), so the floor is the student's direct pose regression, not the labels.

**Test-time alignment on sensor B** (`diag/rss2_ttr_pose.py`, `rss2_sensorB_ttr.json`; student pose + press depth -> 6 aligner steps,
aligner `outputs/aligner_S_k{K}_m`, view 0.012 m; translation in mm = mean per-axis error, same as trans_l1 * 20.5):

| K | Labeled only | + test-time alignment | AlignTac | + test-time alignment |
|---|---|---|---|---|
| 10 | 11.42 deg / 1.44 mm | 3.56 (med 0.79) / 0.54 | 8.65 / 1.13 | **2.46** (med 0.76) / **0.41** |
| 25 | 8.61 / 1.17 | 2.12 (med 0.44) / 0.36 | 8.25 / 1.11 | **1.79** (med 0.44) / **0.31** |
| 50 | 7.30 / 0.97 | 1.78 (med 0.29) / 0.30 | 8.18 / 1.11 | **1.57** (med 0.29) / **0.27** |
| 100 | 8.02 / 1.03 | **1.55** (med 0.23) / **0.26** | 8.12 / 1.10 | **1.49** (med 0.23) / **0.26** |

(seed 0 each). Caveat: sensor-B test poses are mesh fits to the depth labels, the aligner fits the mesh to the image, so this metric may favor
alignment; on sensor A (robot-kinematics poses, D23) test-time alignment gives the same picture (testA K=25 AlignTac 3.17 -> 0.71 deg,
session 2 12.02 -> 3.22 deg vs Labeled only + alignment 5.61).

**Method change candidates queued (top of the queue, 3 seeds each):**
1. Render-error gate on the aligned dense labels (`diag/rss2_gate_aligned_root.py`, new data option `real.dense_mask_keys: [rc_pose]`
   in `vistacfusion/data/dataset.py`, default off): per object the 50 % of aligned frames with the lowest stored render error keep the
   mesh depth label, the others keep only the aligned pose (dense loss masked). Same ranking as pseudo_label_rc.py --keep-frac.
   Roots `real_pseudo_{kin_k10,kin_k25,kin_k100,kin_s2_k25,kin_s2_k100,S_k10_m,S_k25_m,S_k50_m,S_k100_m}_alg` (+ `real_merge_kin_k{25,100}_rfg_s2`);
   checked: K=25 1,685 of 3,667 training frames masked, sensor B K=25 1,476 of 3,240, rfg_s2 K=25 2,083 of 4,465.
   Runs: `S_k{10,25,50,100}_maplnrg_m` (sb), `kin_k{10,25,100}_rfg` (kin), `kin_k{25,100}_rfg_s2` (kins2).
   Targets: sensor-A K=10 dense drop, session-2 adaptation IoU drop, while keeping more of the sensor-B dense gain than pose-only.
2. AlignTac + physical-renderer frames, K=25 pilot: `kin_k25_rfsim` = `data_kin_k25_rf.yaml` with the PBR sim frames of the Blender baseline
   (363 per session). Target: session-2 zero-shot rotation, where Blender K=25 (11.2 deg) beats AlignTac (13.4).
3. Test-time alignment as part of AlignTac inference (evaluation only; to be run on every row, baselines included, for a fair table).

Note: `data_S_k50_realonly_m.yaml` has `oversample: 27` (K=10: 66, K=25: 27, K=100: 7, i.e. about 660/K), so the K=50 Labeled-only
baseline sees about twice the labeled passes of the other budgets; it is the row that beats AlignTac on sensor-B pose at K=50. Not changed.

## D25. Test-time alignment adopted as part of AlignTac inference; more variants queued (2026-11-16 22:00)

User decision: AlignTac inference = student prediction + test-time alignment of the pose with the same K-shot aligner (it is our method).
Dense outputs stay the student's (the mesh at the aligned pose is worse for dense, D23). For a fair table every row, baselines included,
gets a "+ alignment" number with the same-K aligner.
- `rss2_ttr_all.sh` (running, loops every 30 min, stop with `outputs/rss_logs/rss2_ttr_all.stop`): every finished student ->
  sensor A `rss2_kin_ttr_results.json` tags `{testA,s2kin,s2half,s2test}_ttr` (aligner `rss2_aligner_kin_k<K>`, oracle with K=100);
  sensor B `rss2_sensorB_ttr.json` tag `sensorB_mesh_ttr` (aligner `aligner_S_k<K>_m`). Log `outputs/rss_logs/rss2_ttr_all.log`.
- `diag/rss2_ttr_pose.py` reproduces `eval_pose_refine.py` exactly (kin_k25_rf testA 3.17 -> 0.71 deg, median 1.75 -> 0.26).
  Translation there = mean per-axis error in mm.
- Sensitivity of the number of alignment steps (3 / 6 / 10) on kin_k25_{rf,realonly} s2half and S_k25_{maplnr,realonly}_m: `rss2_ttr_iters.json`.
- More sensor-B variants queued (3 seeds): `S_k{10,25}_maplnrg75_m` (gate keeps 75 % of the aligned dense labels; roots `real_pseudo_S_k{10,25}_m_alg75`),
  `S_k50_realonly_m13` (K=50 Labeled only with oversample 13 instead of 27, consistent with the other budgets; the original row is kept).

## D26. Sensor-B render-error gate (keep 50 %) done; early TTA picture (2026-11-17 01:30)

Sensor B, mesh-label test set (1,620), 3 seeds; IoU / cMAE at best_depth, rot / trans at best_pose (trans = trans_l1 * 20.5 mm):

| K | Labeled only | AlignTac (`maplnr_m`) | pose-only (`maplnrpo_m`) | gated 50 % (`maplnrg_m`) |
|---|---|---|---|---|
| 10 | 0.780 / 0.181 / 11.41 | **0.855 / 0.121** / 8.72 | 0.805 / – / 8.71 | 0.849 / 0.127 / 8.71 |
| 25 | 0.849 / 0.127 / 8.61 | **0.912** / 0.082 / 8.26 | 0.881 / – / 8.27 | 0.905 / **0.081** / 8.26 |
| 50 | 0.900 / 0.084 / **7.23** | **0.933** / 0.063 / 8.16 | 0.921 / – / 8.18 | 0.932 / **0.061** / 8.16 |
| 100 | 0.933 / 0.067 / **8.00** | **0.944 / 0.054** / 8.08 | 0.939 / – / 8.09 | 0.941 / 0.055 / 8.09 |

Gating does not help on sensor B (IoU -0.001 to -0.007, cMAE within +-0.006, pose identical). Keep the original AlignTac.
The 75 % gate and the sensor-A / session-2 gated runs are still pending.

Test-time alignment, number of steps (seed 0): S_k25_maplnr_m 3 / 6 / 10 steps = 1.84 / 1.79 / 1.78 deg; kin_k25_rf s2half 3.74 / – / 3.48.
6 steps kept.

Early TTA table (3-seed means, rot deg before -> after alignment): with alignment the Blender baseline is strong on session 2.
- s2half K=25: Labeled only 15.3 -> 4.40, AlignTac 11.0 -> 3.88, Blender 9.7 -> **2.48**, AlignTac + session-2 adaptation 7.5 -> 2.91.
- s2kin K=25: Labeled only 19.0 -> 8.44, AlignTac 13.4 -> 5.43, Blender 11.2 -> **5.15**.
- testA K=25: AlignTac 3.12 -> **0.72**, Blender 4.63 -> 0.92, Labeled only 5.65 -> 0.85. testA K=10: AlignTac 4.38 -> 1.96, Blender 5.55 -> **1.34**.
Open: why AlignTac's starting poses on session 2 align worse than Blender's (per-object / large-error analysis next); `kin_k25_rfsim` targets this.

## D27. Gate results on sensor A / session 2; sensor-B gate 75 %; consistent K=50 Labeled only (2026-11-17 18:30)

3-seed means. Dense (IoU / cMAE) at best_depth, rot deg at best_pose, "+align" = test-time alignment rot deg (same-K aligner).

Sensor A testA: K=10 rf 0.873 / 0.119 -> **rfg 0.902 / 0.105** (Labeled only 0.895 / 0.110, Blender 0.896 / 0.106); rot 4.42, +align 1.97
(Blender +align 1.34). K=25 rf 0.913 / 0.085 -> **rfg 0.919 / 0.077**; rot 3.18, +align 0.77. K=100 rf 0.931 / 0.056 -> rfg 0.931 / 0.054.
Session 2 zero-shot (s2kin, 1,813): K=10 rf 0.801 -> rfg 0.845 (Blender 0.845); K=25 rf 0.853 -> **rfg 0.859** (above the all-label oracle 0.855,
Blender 0.851), +align 5.34 (Blender 5.15); K=100 rfg 0.855, +align **4.40** (Blender 6.44, oracle 4.83).
Session-2 adaptation (s2half, 464): K=25 rf_s2 0.850 / 0.126 -> **rfg_s2 0.880 / 0.117** (Labeled only 0.878 / 0.124), rot 7.59, +align 2.88
(Blender +align 2.48); K=100 rfg_s2 **0.885 / 0.117**, rot 6.02, +align **1.88** (rf_s2 1.88).
=> The gate removes the dense drop of AlignTac on sensor A and session 2 with pose unchanged.

Sensor B: gate 75 % K=10 0.853 / 0.124, K=25 0.910 / 0.083 (original 0.855 / 0.121, 0.912 / 0.082; gate 50 % 0.849, 0.905). Pose identical.
K=50 Labeled only with consistent oversample 13 (`S_k50_realonly_m13`): 0.897 / 0.086, rot 8.05 (the old 7.23 came from oversample 27);
+align 1.58 = AlignTac 1.58.
Sensor-B baselines on mesh labels so far 1 seed (pilot_, best_pose rot 9.7-13.2 deg, IoU below AlignTac at every K); the 3-seed rss2_ reruns are queued.
Running: kin_k25_rfsim x3, kin_k{10,25}_gank x3, kinloo_blender x3.

## D28. Method decision: AlignTac = gated recipe (2026-11-17)

User decision: the method is the render-error-gated recipe (per object the 50 % of aligned frames with the lowest render error keep
the mesh depth label; the others keep only the aligned pose, dense loss masked; `real.dense_mask_keys: [rc_pose]`), plus test-time
alignment of the pose (D25). Sensor A `kin_k<K>_rfg`, session-2 adaptation `kin_k<K>_rfg_s2`, sensor B `S_k<K>_maplnrg_m`.

Queued for the gated recipe (3 seeds each; sensor-B 3-seed baselines `S_k<K>_{blender_m,gan40m,semipm_m}` moved to the front):
- `kin_k25_rfgsim`: gated + PBR sim frames (counterpart of `kin_k25_rfsim`, running), for session-2 zero-shot rotation.
- `kin_k50_rfg`: K=50 row (new root `real_pseudo_kin_k50_alg`: kept 1,534, gated 1,533).
- `kin_k{10,25,50,100}_rfgls`: "+ learned synth." row, gated + learned-renderer frames `samples_gkin_k<K>` (363 per session).
- `kin_k25_rcpg`: "AlignTac, L1 search" row (Table II), L1-search labels `real_pseudo_kin_k25_rcp` with the same dense mask
  (that root already marks the non-kept half `rc_pose`).
`rss2_ttr_all.sh` now also covers rfgsim / rfgls / rcpg. Extra eval (Blender and gated zero-shot on s2half): `outputs/rss_logs/rss2_s2half_extra.log`.

## D29. Label-level check of the gate (no test frame used) (2026-11-17)

`diag/rss2_gate_label_check.py`: aligned labels of the session-1 pool vs the corrected kinematic labels (`real_filtered_kin`).
Depth IoU with masks at 10 % of the GT peak (own definition, not the paper metric).

| K | kept: rot mean / med, trans, IoU, >5 deg | gated: rot mean / med, trans, IoU, >5 deg | Spearman(render err, IoU) |
|---|---|---|---|
| 10 | 1.19 / 0.39 deg, 0.37 mm, 0.915, 1.4 % | 4.91 / 0.56 deg, 1.26 mm, 0.799, 13.8 % | -0.45 |
| 25 | 0.42 / 0.23, 0.27, 0.939, 0.1 % | 1.47 / 0.30, 0.62, 0.894, 3.4 % | -0.47 |
| 50 | 0.43 / 0.18, 0.22, 0.950, 0.3 % | 1.01 / 0.20, 0.39, 0.923, 2.1 % | -0.40 |
| 100 | 0.31 / 0.14, 0.23, 0.956, 0.2 % | 0.53 / 0.15, 0.39, 0.935, 0.9 % | -0.33 |

The render error separates good from bad dense labels; the gap is largest at K=10 (where the student gains most from the gate)
and smallest at K=100 (no student gain): consistent mechanism. Keep fraction 0.5 = the L1-search labels' keep fraction, not tuned.

## D30. Label-error -> student-error experiment (H4) queued; label quality of every K=25 label source (2026-11-17)

User (2026-11-17): run the label-error experiment. Design: the K=25 AlignTac training set (`real_pseudo_kin_k25_al` layout,
3,367 aligned pool frames) with each pool label replaced by the mesh depth at the corrected kinematic GT state plus Gaussian
pose noise (rot std / trans std per axis), press depth at GT, exact rasterization (as the GT). Everything else identical to
`kin_k25_rf`. Roots `real_noise_kin_k25_s{0,05,1,2,4,8}` (`diag/rss2_noise_root.py`, exact zmaps cached in
`outputs/zmap_exact_cache`), students `kin_k25_nz{0,05,1,2,4,8}` (1 seed, 150 ep) at the front of the queue (guarded until the
root's `noise_manifest.json` exists). s0 reproduces the stored GT exactly (label cMAE 3.5e-8 mm).

Label quality vs GT (`diag/rss2_label_quality.py` -> `rss2_kin_label_quality.json`; IoU of label > 0.05 mm vs GT > 0,
contact MAE mm; aligned/pseudo frames of the pool, stride 2 for the method roots):

| Label source | IoU | cMAE | rot deg | trans mm |
|---|---|---|---|---|
| noise s0 (0 / 0) | 0.967 | 0.000 | 0 | 0 |
| noise s05 (0.5 deg / 0.125 mm) | 0.893 | 0.088 | 0.41 | 0.10 |
| noise s1 (1 / 0.25) | 0.814 | 0.159 | 0.81 | 0.20 |
| noise s2 (2 / 0.5) | 0.674 | 0.274 | 1.62 | 0.40 |
| noise s4 (4 / 1) | 0.469 | 0.421 | 3.24 | 0.79 |
| noise s8 (8 / 2) | 0.274 | 0.547 | 6.49 | 1.59 |
| gated, kept dense labels (`alg` rc) | 0.921 | 0.083 | 0.41 | 0.29 |
| gated, pose-only half (`alg` rc_pose) | 0.879 | 0.106 | 1.30 | 0.56 |
| AlignTac, all aligned (`al`) | 0.901 | 0.094 | 0.84 | 0.42 |
| L1 search, kept (`rcp` rc) | 0.868 | 0.139 | 0.75 | 0.41 |
| mesh at teacher pose (`tp0`) | 0.534 | 0.370 | 5.62 | 1.11 |
| teacher depth (`ng`, self-training) | 0.673 | 0.114 | 8.40 | 1.37 |

AlignTac labels sit near the s05 level, teacher-pose mesh labels between s2 and s4. Teacher depth has a different error type
(blurred: IoU like s2, cMAE like s05-s1), so the curve should be read on both axes.
Rasterization: re-rendering the aligned labels with exact rasterization at the same pose leaves IoU unchanged (0.901) and lowers
label cMAE 0.094 -> 0.084 (gated kept 0.083 -> 0.070). Small; a student test is optional.

## D31. rfsim (AlignTac labels + 363 Blender sim frames/session), K=25, 3 seeds (2026-11-18)

Same as `kin_k25_rf` (ungated) plus the Blender sim frames of the Blender baseline. Rot = deg (best_pose ckpt), TTA = 6 aligner steps.

| eval | run | IoU | cMAE | rot | rot +TTA | rot median +TTA | trans mm +TTA |
|---|---|---|---|---|---|---|---|
| testA | Blender | 0.910 | 0.082 | 4.63 | 0.92 | 0.26 | 0.39 |
| testA | rf | 0.913 | 0.085 | 3.12 | 0.72 | 0.26 | 0.42 |
| testA | rfg | 0.919 | 0.077 | 3.18 | 0.77 | 0.26 | 0.42 |
| testA | rfsim | 0.911 | 0.084 | 3.36 | **0.69** | 0.26 | 0.38 |
| s2kin | Blender | 0.851 | 0.142 | 11.21 | **5.15** | 0.54 | 1.16 |
| s2kin | rf | 0.853 | 0.135 | 13.40 | 5.43 | 0.54 | 0.94 |
| s2kin | rfg | 0.859 | 0.131 | 13.24 | 5.34 | 0.53 | 0.94 |
| s2kin | rfsim | 0.851 | 0.135 | **10.97** | 5.84 | 0.53 | 1.05 |
| s2half | Blender | 0.878 | 0.129 | 9.74 | **2.48** | 0.47 | 1.09 |
| s2half | rf | 0.877 | 0.124 | 10.96 | 3.88 | 0.49 | 0.91 |
| s2half | rfg | 0.891 | 0.118 | 10.96 | 3.95 | 0.49 | 0.91 |
| s2half | rfsim | (dense not evaluated) | | **9.42** | 2.79 | 0.48 | 0.89 |

- Adding sim frames to AlignTac labels gives the best pre-TTA rotation on session 2 (s2kin 10.97, s2half 9.42) and the best TTA
  rotation on testA (0.69), but no dense gain (IoU 0.911 vs rfg 0.919) and after TTA Blender is still lower on session 2.
- After TTA the median rotation is the same for every run (0.26 / 0.53 / 0.48 deg): the mean differences come from the tail
  (TTA failures from bad initial poses). Report a success rate (e.g. < 2 deg) next to the mean.
- The gated + sim version (`kin_k25_rfgsim`, 3 seeds) is queued.

## D32. Extended-abstract experiment list on the corrected labels (queued 2026-11-18 07:20; user: keep the old-label results as fallback)

Old-label results (P0-1 ... P1-7 above, their JSONs and runs) are kept unchanged; everything below writes new roots / runs / JSONs.
Status of the 7 items before this entry: on the corrected labels only the basin sweep and the optimization label quality on a subset
existed (D23); everything else was old-label only.

| Item | New-label work | Outputs |
|---|---|---|
| 1 Optimization-based alignment | grid / ICP / GD fitted on the full K=25 pool (3,367 frames, teacher-pose init) -> roots `real_pseudo_kin_k25_{grid,icp,gd}` (keep 1.0, same as `_al`) -> students `kin_k25_{icp,gd,grid}` x 3 | `rss2_kin_fit_s1_k25_full.json`, `outputs/rss2_fits/kin_s1_k25/` |
| 2 Semi-supervised | mean teacher w = 1 (`data_kin_k25_mt_w1.yaml` = the self-training root, `train_pilot_e150_pm_mt_w1[_seedN].yaml`) x 3 | `rss2_kin_testA_results.json` |
| 3 Init robustness | basin: done (D23). Global init: in item 7 (global search -> alignment) | `rss2_kin_localize.json` |
| 4 Unseen objects (LOO-3) | split `real_loo3_kin(_test)` (`diag/rss2_loo3_kin_split.py`, 1,244 / 635 TEST frames, same odd/even rule) -> aligner `outputs/rss2_aligner_kinloo9` (9 seen objects, all corrected labels) -> teacher `rss2_kinloo_blender` -> aligned + gated labels -> `kinloo3_alg` x 3, `kinloo3_oracle` x 1 -> eval with `kinloo_{blender,realonly}` x 3 on `real_loo3_kin_test` | `rss2_kinloo3_results.json` (tags loo3kin / _bp) |
| 5 Unlabeled quantity | random 25 % / 50 % of the pool per object (`rss2_subset_root.py --pool-frac`, seed 0; self-training uses the same frames via `--like`): `kin_k25_rfg_u{25,50}` x 3, `kin_k25_st_u{25,50}` x 1 | testA / s2kin JSONs |
| 6 Confidence | label-level curve (`diag/rss2_selective_labels.py`, done) + gate controls `kin_k25_rfgrand` x 3 (random 50 %), `kin_k25_rfgora` x 1 (true-error 50 %); `rss2_gate_aligned_root.py --rank random/oracle` | `rss2_kin_selective_labels.json` |
| 7 Single-touch localization | `rss2_localize.py --kin` (head / head+align / global / global+align), K = 25 realonly / rfg / blender x 3 seeds, K = 100 seed 0 | `rss2_kin_localize.json` |

Driver `rss2_kin_round3.sh opt|loo|loc` (log `rss2_kin_round3.log`). Queue order: opt + loo students, then mt, rfgrand, rfgora, u25/u50
(all before the sensor-B baseline seeds). `rss2_subset_root.py` now keeps shim paths and refuses to overwrite. TTA loop variant list
extended (opt / mt / gate controls / u-subsets / nz).
Not on the list but noticed: the Table IV background-conditioned renderer (`rss2_kin_loo.sh`) failed on 11-17 at rendering
(`outputs/session_bg/real/button__session_000.png` missing), so `kinloo_bgcondloo` and `kinloo_ganfull` were never queued.

**Item 6, label-level result (K = 25, 3,367 aligned frames; IoU / cMAE mm / rot deg of the kept labels):**

| keep | render error (method) | random | true error (oracle) |
|---|---|---|---|
| 25 % | 0.926 / 0.080 / 0.32 | 0.902 / 0.096 / 1.11 | 0.931 / 0.055 / 0.49 |
| 50 % | 0.922 / 0.083 / 0.42 | 0.897 / 0.098 / 0.90 | 0.924 / 0.065 / 0.47 |
| 75 % | 0.915 / 0.086 / 0.50 | 0.896 / 0.097 / 0.98 | 0.918 / 0.075 / 0.51 |
| 100 % | 0.897 / 0.097 / 0.95 | same | same |

K = 10 at 50 %: 0.897 / 0.106 / 1.19 vs random 0.839 / 0.144 / 3.15 vs oracle 0.912 / 0.081 / 1.35. The render-error gate is far better
than random at every K and close to the oracle on IoU and rotation (the oracle ranks by cMAE, so it wins on cMAE). Spearman(render error,
label cMAE) 0.16-0.40.

D32 preparation finished 2026-11-18 08:15 (all 13 jobs queued). Label quality of the full K=25 pool (3,367 frames; IoU / cMAE mm / rot deg):
teacher depth 0.671 / 0.115 / 5.76; ICP 0.761 / 0.203 / 2.76; grid 0.811 / 0.185 / 1.96; GD 0.856 / 0.127 / 1.43; aligner (`_al`)
0.897 / 0.097 / 0.95 (D32 table, keep 100 %). LOO-3 pool of the held-out objects (1,118 frames): teacher `kinloo_blender` depth
0.846 / 0.121 / 4.89, aligned mesh (aligner never saw these objects) 0.770 / 0.175 / 1.19. On new objects the Blender teacher's depth
is better than the aligned mesh label (old labels: 0.575 / 0.322 vs 0.594 / 0.331); only the pose label is clearly better, so the LOO-3
students may gain on pose but not on dense.

## D33. Success rate after test-time alignment (|rot| < 2 deg), all TTA entries, mean ± std over 3 seeds (2026-11-18)

Per-frame TTA errors backfilled for all 462 entries (`outputs/rss2_ttr_frames/`, `diag/rss2_ttr_backfill.py`; every recomputed mean equals
the stored one); table `diag/rss2_success_table.py` -> `rss2_kin_success_rates.json`. Fraction of frames with |rot| < 2 deg after TTA:

| K | eval | Labeled only | self-train | Blender | GAN (K-shot renderer) | rf | **rfg** | rfsim | rfg_s2 |
|---|---|---|---|---|---|---|---|---|---|
| 10 | testA | 0.919 | 0.887 | **0.952** | 0.936 | 0.940 | 0.939 | | |
| 10 | s2kin | 0.596 | 0.613 | 0.795 | **0.797** | 0.693 | 0.694 | | |
| 10 | s2half | 0.698 | 0.719 | 0.852 | **0.879** | 0.768 | 0.777 | | |
| 25 | testA | 0.964 | 0.947 | 0.968 | 0.972 | 0.972 | 0.972 | 0.972 | **0.975** |
| 25 | s2kin | 0.788 | 0.748 | 0.841 | **0.862** | 0.850 | 0.853 | 0.844 | 0.826 |
| 25 | s2half | 0.882 | 0.841 | 0.918 | **0.930** | 0.894 | 0.892 | 0.913 | 0.923 |
| 100 | testA | 0.994 | 0.984 | 0.982 | | 0.994 | 0.993 | | 0.993 |
| 100 | s2kin | 0.878 | 0.815 | 0.851 | (queued) | 0.892 | 0.892 | | **0.905** |
| 100 | s2half | 0.906 | 0.881 | 0.909 | (queued) | 0.934 | 0.932 | | **0.935** |

Seed std 0.001-0.011 (K=10 rf / st up to 0.02). Sensor B (K = 10 / 25 / 50 / 100): AlignTac gated 0.807 / 0.914 / 0.952 / 0.964;
Blender K=25 0.908, self-training K=25 0.874, Labeled only (oversample 13) K=50 0.953.

Findings:
- On session 2 at K <= 25 the K-shot learned-renderer baseline (GAN) has the highest success rate (K=25 s2kin 0.862 vs rfg 0.853,
  s2half 0.930 vs 0.892; K=10 0.797 vs 0.694). At K=10 Blender is also clearly ahead of AlignTac on session 2.
  AlignTac wins at K=100 (GAN K=100 still queued) and ties on session 1.
- Pre-TTA success is highest for AlignTac everywhere (testA K=25 0.540 vs GAN 0.392 / Blender 0.419): AlignTac's student pose is the
  most accurate, but its failures are the ones TTA cannot recover on session 2 (sim-trained students fail less badly under the session shift).
- AlignTac already trains the K-shot renderer, so adding its sim images costs nothing: `kin_k<K>_rfgls` (gated labels + learned-renderer
  sim, 363 frames/session) moved to the front of the queue (K = 25, 10 x 3 right after rfgsim; K = 100 x 3 and the K = 100 GAN baseline
  x 3 before the sensor-B baseline seeds).

## D34. First D30 / D32 student results (2026-11-18 20:00; partial)

testA IoU / cMAE at best_depth, session-2 (s2kin) rotation at best_pose, K = 25:
label-error students (1 seed): nz0 0.935 / 0.040 / 12.78; nz05 0.915 / 0.065 / 12.96; nz1 0.846 / 0.105 / 13.04; nz2 0.677 / 0.137 / 13.02;
nz4 0.457 / 0.267 / 13.68; nz8 0.314 / 0.363 / 14.79.  Monotonic in the label error; dense collapses, pose barely moves.
AlignTac rfg (3 seeds) 0.919 / 0.077 / 13.24 sits between nz0 and nz05.
ICP labels (3 seeds) 0.595 / 0.144 / 15.59 (worse than Labeled only 0.909 / 0.084 / 18.95 on dense); mean teacher w=1 (2 seeds)
0.911 / 0.088 / 18.65 = Labeled only; rfgsim (2 seeds) 0.921 / 0.079 / 10.91; GAN baseline (3 seeds) 0.919 / 0.065 / 10.87 (best cMAE).

## D35. Gated + synthetic data: rfgls (learned-renderer synth) and rfgsim (PBR sim) done (2026-11-19 03:00)

K = 25, 3 seeds (mean). Dense = testA / s2kin at best_depth; pre-TTA rot = best_pose; TTA = rot_al; <2° = fraction of frames
(rss2_kin_success_rates.json).

| K=25 | testA IoU / cMAE | s2kin IoU / cMAE | rot pre-TTA testA / s2kin | TTA mean testA / s2kin / s2half | <2° after TTA testA / s2kin / s2half |
|---|---|---|---|---|---|
| Labeled only | 0.909 / 0.084 | 0.845 / 0.140 | 5.66 / 18.95 | 0.85 / 8.44 / 4.40 | 0.964 / 0.788 / 0.882 |
| Blender | 0.910 / 0.082 | 0.851 / 0.142 | 4.63 / 11.21 | 0.92 / 5.15 / 2.48 | 0.968 / 0.841 / 0.918 |
| GAN (gank) | 0.919 / **0.065** | 0.858 / 0.129 | 4.91 / 10.87 | 0.94 / **4.50** / **2.34** | 0.972 / **0.862** / **0.930** |
| AlignTac gated (rfg) | 0.919 / 0.077 | 0.859 / 0.131 | **3.18** / 13.24 | 0.77 / 5.34 / 3.95 | 0.972 / 0.853 / 0.892 |
| rfsim (ungated + PBR) | 0.911 / 0.084 | 0.851 / 0.135 | 3.36 / 10.97 | 0.69 / 5.84 / 2.79 | 0.972 / 0.844 / 0.913 |
| rfgsim (gated + PBR) | 0.922 / 0.079 | 0.862 / 0.129 | 3.35 / 10.90 | **0.66** / 5.82 / 2.82 | **0.974** / 0.840 / 0.912 |
| **rfgls (gated + learned synth)** | **0.923** / 0.073 | **0.863** / **0.127** | 3.52 / **10.50** | 0.87 / 4.95 / 2.54 | **0.974** / 0.853 / 0.909 |

<2° before TTA (testA / s2kin / s2half): rfgls 0.521 / 0.233 / 0.245, GAN 0.392 / 0.230 / 0.246, rfg 0.540 / 0.170 / 0.208.

K = 10 (rfgls 2 seeds, seed2 training): testA 0.913 / 0.099 (GAN 0.911 / 0.079, rfg 0.902 / 0.105), s2kin IoU 0.867 (best; GAN 0.856);
pre-TTA rot testA 4.25 / s2kin 13.40 (rfg 4.42 / 19.57, GAN 5.76 / 11.27); TTA mean s2kin 6.05 / s2half 2.82 (GAN 6.13 / 3.13);
<2° after TTA testA / s2kin / s2half 0.948 / 0.776 / 0.864 (GAN 0.936 / 0.797 / 0.879; Blender 0.952 / 0.795 / 0.852; rfg 0.939 / 0.694 / 0.777).

Reading:
- Adding synthetic frames to the gated labels removes the session-2 zero-shot gap of rfg (s2kin pre-TTA 13.24 -> 10.50 learned / 10.90 PBR)
  and keeps the session-1 pose gain; the learned renderer (already trained by AlignTac, no extra cost) is the better source.
- rfgls is the best single recipe before TTA: best IoU on both sessions, best s2kin cMAE, best s2kin pre-TTA rotation, testA pre-TTA <2°
  0.52 vs GAN 0.39.
- After TTA the session-2 numbers tie or trail the GAN baseline by 1–2 points (<2° s2kin 0.853 vs 0.862, s2half 0.909 vs 0.930);
  session 1 is saturated (0.97 for all).  At K = 10 rfgls closes most of rfg's gap (s2kin <2° 0.694 -> 0.776) but stays below GAN/Blender.
- rfgsim = rfsim on pose (gating does not change pose with PBR sim); gating helps dense (IoU 0.911 -> 0.922).

## D36. Round-3 students done (2026-11-19 22:30): optimization labels, semi-supervised baselines, gate ablation, unlabeled quantity, LOO-3

K = 25, mean over 3 seeds unless (1). testA IoU / cMAE (best_depth), rot best_pose testA / s2kin, s2kin <2° after TTA.

| Student | testA IoU / cMAE | rot testA / s2kin | s2kin <2° TTA |
|---|---|---|---|
| Labeled only | 0.909 / 0.084 | 5.66 / 18.95 | 0.788 |
| Self-training (teacher labels) | 0.767 / 0.096 | 7.69 / 22.96 | – |
| Mean teacher | 0.913 / 0.088 | 5.74 / 18.23 | 0.795 |
| ICP labels | 0.595 / 0.144 | 3.94 / 15.59 | 0.824 |
| Grid-search labels | 0.841 / 0.132 | 3.55 / 14.44 | 0.809 |
| Gradient-descent labels | 0.900 / 0.117 | 3.47 / 13.37 | 0.834 |
| Learned aligner, ungated (rf) | 0.913 / 0.085 | 3.12 / 13.40 | – |
| gated, random 50 % (rfgrand) | 0.913 / 0.082 | 3.16 / 13.32 | 0.854 |
| gated, render error (rfg) | 0.919 / 0.077 | 3.18 / 13.24 | 0.853 |
| gated, oracle (rfgora, 1) | 0.924 / 0.072 | 3.13 / 13.11 | 0.848 |
| rfg, 25 % of pool (rfg_u25) | 0.916 / 0.080 | 3.71 / 13.98 | 0.835 |
| rfg, 50 % of pool (rfg_u50) | 0.918 / 0.078 | 3.39 / 13.41 | 0.839 |
| self-training 25 % / 50 % (1) | 0.795 / 0.094, 0.780 / 0.097 | 6.03 / 19.69, 6.71 / 19.98 | 0.775, 0.764 |

- Learned aligner beats all optimization-based fits on dense and pose (GD closest on pose, worse dense); the ordering matches the
  label-quality table of D32.  Standard semi-supervised baselines do not help: self-training hurts, mean teacher = Labeled only.
- Render-error gate sits between random and oracle on dense (IoU 0.913 / 0.919 / 0.924, cMAE 0.082 / 0.077 / 0.072, about half of
  the oracle gain); pose is unaffected by which half is kept.
- More unlabeled presses help pose monotonically (testA rot 3.71 -> 3.39 -> 3.18), dense is flat.

LOO-3 (3 objects never touched with labels; 635 test presses, real_loo3_kin_test), best_pose checkpoint:

| Student | IoU / cMAE / normal | rot / rot calib / trans |
|---|---|---|
| Labeled only (9 objects) | 0.888 / 0.108 / 11.7 | 74.8 / 21.1 / 0.212 |
| Blender (mesh renders of all 12) | 0.890 / 0.112 / 11.7 | 4.74 / 4.53 / 0.105 |
| AlignTac, aligned + gated labels on the held-out pool | 0.843 / 0.128 / 12.9 | **3.06** / 2.95 / **0.098** |
| Oracle (true labels on the pool, 1 seed) | 0.933 / 0.045 / 5.4 | 2.96 / 2.92 / 0.067 |

- From the mesh only, AlignTac reaches oracle-level rotation on new objects (3.06 vs 2.96) and beats Blender (4.74), but its dense
  output on those objects is worse than Blender's (IoU 0.843 vs 0.890): the aligned labels of unseen objects are poor in depth
  (cMAE 0.175, D32).  A pose-only use of the held-out labels (dense from labeled frames + Blender) is the obvious fix; not run.

## D37. rfgls at K = 100 (3 seeds) and K = 10 (3rd seed) done (2026-11-20 00:15)

K = 100, mean over 3 seeds; columns as D35 (+ s2test 904 presses).

| K=100 | testA IoU / cMAE | s2kin IoU | rot pre-TTA testA / s2kin | <2° after TTA testA / s2kin / s2half / s2test |
|---|---|---|---|---|
| Labeled only | 0.927 / 0.055 | 0.849 | 3.21 / 15.17 | **0.994** / 0.878 / 0.906 / 0.878 |
| Blender | 0.928 / 0.055 | 0.858 | 3.62 / 11.66 | 0.982 / 0.851 / 0.909 / 0.874 |
| GAN (gank) | 0.932 / **0.047** | 0.859 | 3.74 / 11.73 | 0.989 / 0.855 / 0.912 / 0.868 |
| AlignTac gated (rfg) | 0.931 / 0.054 | 0.855 | **2.81** / 12.98 | 0.993 / **0.892** / 0.932 / **0.899** |
| rfgls | **0.933** / 0.052 | 0.859 | 3.33 / **10.84** | 0.987 / 0.874 / **0.940** / 0.893 |

K = 10 rfgls, 3 seeds: testA 0.912 / 0.099, s2kin IoU 0.864, rot 4.24 / 13.55; <2° after TTA testA / s2kin / s2half / s2test
0.950 / 0.771 / 0.861 / 0.805 (GAN 0.936 / 0.797 / 0.879 / 0.835; Blender 0.952 / 0.795 / 0.852 / 0.827; rfg 0.939 / 0.694 / 0.777 / 0.731).

Reading:
- K = 100: both AlignTac rows beat the GAN and Blender baselines on session 2 after TTA (s2kin 0.874–0.892 vs 0.851–0.855, s2half
  0.932–0.940 vs 0.909–0.912); rfgls has the best zero-shot session-2 rotation (10.84) and best s2half; rfg is better on s2kin / s2test
  after TTA and on session-1 rotation.  Session 1 after TTA is saturated (0.98–0.99, Labeled only highest).
- rfgls vs rfg across K: rfgls is much better at K = 10 (s2kin <2° 0.771 vs 0.694), slightly better at K = 25, mixed at K = 100;
  it is the more uniform row.  vs GAN: behind at K = 10, tie at K = 25, ahead at K = 100 on session 2 after TTA.

## D38. K = 50 rfgls / GAN / rfg and LOO-3 pose-only done; sensor-B rfgls queued (2026-11-21 19:00)

K = 50, 3 seeds:

| K=50 | testA IoU / cMAE | s2kin IoU | rot pre-TTA testA / s2kin | <2° after TTA testA / s2kin / s2half / s2test |
|---|---|---|---|---|
| Labeled only | 0.919 / 0.068 | 0.851 | 4.41 / 16.94 | 0.989 / 0.815 / 0.866 / 0.824 |
| Blender | 0.919 / 0.068 | 0.857 | 4.21 / 11.90 | 0.985 / 0.833 / 0.895 / 0.867 |
| GAN (gank) | 0.925 / **0.056** | 0.857 | 4.44 / 12.58 | 0.983 / 0.842 / 0.899 / 0.869 |
| AlignTac gated (rfg) | 0.927 / 0.065 | 0.860 | **3.02** / 13.93 | **0.997** / **0.856** / 0.909 / 0.868 |
| rfgls | **0.931** / 0.061 | **0.862** | 3.44 / **11.31** | 0.986 / **0.856** / **0.911** / **0.874** |

rfgls vs GAN on session 2 after TTA, by K: K = 10 behind (0.771 vs 0.797), K = 25 tie (0.853 vs 0.862), K = 50 ahead (0.856 vs 0.842),
K = 100 ahead (0.874 vs 0.855).  rfgls has the best zero-shot session-2 rotation and the best IoU at K = 25 / 50 / 100.

LOO-3 pose-only (kinloo3_algpo, held-out pool labels train pose only), best_pose, 3 seeds:
IoU / cMAE / normal 0.889 / 0.113 / 11.7 (= Blender 0.890 / 0.112 / 11.7; gated dense version 0.843 / 0.128 / 12.9),
rot / trans 3.08 / 0.097 (gated 3.06 / 0.098, Blender 4.74 / 0.105, oracle 2.96 / 0.067).  The pose gain on new objects is kept and
the dense cost is gone.

Sensor B so far (TTA mean rot, <2° from D33): AlignTac gated (maplnrg_m) best mean rot at every K (2.51 / 1.80 / 1.58 / 1.49 vs GAN
3.04 / 2.28 / 1.70 / 1.50).  To keep one method row for both sensors, queued `S_k{25,10,50,100}_maplnrgls_m` x 3 = maplnrg_m + the
GAN baseline's learned-renderer frames (sim section identical to gan40m: samples_g40m_k<K>, 363 / session), eval sb + sensor-B TTA
(variant added to rss2_ttr_all.sh, loop restarted).

## D39. Review of D35-D38 and round-4 follow-ups (queued 2026-11-21 19:10; rss2_kin_round4.sh)

Weak spots: (1) K = 10, AlignTac trails GAN / Blender on session 2 after TTA (0.771 vs 0.797); (2) contact-depth cMAE, GAN best at every
K (K = 25 0.065 vs rfgls 0.073); (3) session 1 after TTA is saturated (0.97-0.99 for all methods), so session 2 carries the comparison.
Localization (rss2_kin_localize.json): starting the aligner from the student's prediction (head+align) beats global search + align
(testA K = 25 rfg rot 0.77 vs 47.8 mean, success <2°/0.5 mm 0.84 vs 0.83; s2half 3.95 vs 36.1) — the global search fails on the
symmetric objects, so the learned student is what puts the aligner in its basin.
Queued:
- `kin_k<K>_rfglspo` x 3, K = 25 / 10 / 50 / 100: rfgls with the pseudo-labels on pose only (dense = labeled + learned-renderer
  frames).  Target (2): GAN cMAE with AlignTac pose.
- `r2labels_k{10,25}` -> `kin_k{10,25}_r2gls` x 3: second labeling round with the rfgls student as teacher (round-1 teacher was
  Labeled only).  Target (1).  The label-quality lines of both rounds go to outputs/rss_logs/rss2_kin_round4.log.

## D40. Controlled drift on the corrected labels, rfglspo K = 25, sensor-B rfgls (2026-11-22; rss2_kin_drift.sh)

**Label grid** (`rss2_kin_drift_s1_k25.json`; K = 25 corrected-label aligner, 3,367 pool frames, every 3rd frame for the grid). Stale = mesh at
the drifted pose; aligner = started from the drifted pose (R = 0 column).

| T (mm) | stale IoU R = 0 / 2 / 5 / 10° | aligner IoU / cMAE / rot / trans |
|---|---|---|
| 0 | 0.95 / 0.81 / 0.62 / 0.38 | 0.907 / 0.09 / 0.39 / 0.10 |
| 0.25 | 0.84 / 0.80 / 0.63 / 0.39 | 0.907 / 0.09 / 0.39 / 0.11 |
| 0.5 | 0.74 / 0.74 / 0.62 / 0.40 | 0.907 / 0.09 / 0.39 / 0.13 |
| 1 | 0.56 / 0.58 / 0.55 / 0.40 | 0.907 / 0.09 / 0.39 / 0.15 |
| 2 | 0.31 / 0.32 / 0.34 / 0.33 | 0.906 / 0.09 / 0.39 / 0.20 |
| 4 | 0.14 / 0.14 / 0.15 / 0.17 | 0.906 / 0.09 / 0.39 / 0.31 |

Stale label curve is the same as old-label D1 (1 mm: 0.95 → 0.56, −41 %). The corrected-label aligner sits much higher than the old one
(0.907 vs 0.725) and is flat to 4 mm, so the crossover moved from ≈ 0.5 mm (D1) to below 0.25 mm (stale 0.84 at 0.25 mm; any 2° rotation
offset alone already gives 0.81).

**Students** (`kin_k25_dr<T>_{stale,al}`, = `data_kin_k25_rf.yaml` with the drifted root, R = 2°, 3 seeds; testA dense at best_depth,
rot at best_pose; 3 mm completed 2026-11-23).

| T (mm) | stale: IoU / cMAE / rot | aligner: IoU / cMAE / rot |
|---|---|---|
| 0.5 | 0.800 / 0.183 / 3.33 | 0.918 / 0.078 / 2.85 |
| 1 | 0.640 / 0.283 / 3.37 | 0.919 / 0.078 / 2.85 |
| 2 | 0.468 / 0.443 / 3.35 | 0.918 / 0.079 / 2.84 |
| 3 | 0.380 / 0.501 / 3.39 | 0.918 / 0.078 / 2.85 |

References: Labeled only 0.909 / 0.084 / 5.65; rf (aligner from the teacher) 0.913 / 0.085 / 3.12; rfg 0.919 / 0.077 / 3.18.
Reading: on the corrected labels the stale students are worse than Labeled only already at 0.5 mm (IoU 0.800 vs 0.909, cMAE 2.2×), while
the aligner students are flat (0.918–0.919 / 0.078–0.079) and equal to the gated main row. No crossover in the tested range.

**rfglspo K = 25** (pseudo-labels on pose only, dense from labeled + learned-renderer frames; 3 seeds): testA IoU 0.920, cMAE 0.064 (rfgls
0.073, GAN 0.065), rot 3.50; S2 pre-TTA 10.41; S2 <2° after TTA 0.860 (rfgls 0.853, GAN 0.862), s2half 0.919 (rfgls 0.909, GAN 0.930).
GAN-level contact depth with AlignTac pose: the goal of D39 is met at K = 25. K = 10/50/100 running.

**Sensor B rfgls** (`S_k<K>_maplnrgls_m`, 3 seeds): the learned-renderer frames do not help on sensor B; dense slightly worse than gated
at every K (cMAE 0.130 / 0.089 / 0.064 / 0.057 vs 0.127 / 0.081 / 0.061 / 0.055 for K = 10 / 25 / 50 / 100), TTA success equal (0.913 vs
0.914). Sensor-B AlignTac row stays the gated model (`maplnrg_m`).

**Round-2 labels** (`rss2_kin_round4.log`): K = 10 teacher rot 9.88 → 4.75°, aligned label rot 3.05 → 2.12°, IoU 0.841 → 0.870; K = 25 label rot
0.95 → 0.81°, IoU 0.897 → 0.901. r2gls students queued after rfglspo.

## D41. Round 4 complete: rfglspo K = 10-100, round-2 labels (r2gls K = 10 / 25) (2026-11-23 20:00; all 3 seeds, queue empty)

Sensor A, session 1 (testA; IoU / cMAE at best_depth, rot at best_pose) and session 2 (s2kin, rotation < 2° after TTA):

| K | GAN | rfgls | rfglspo | r2gls |
|---|---|---|---|---|
| 10 | 0.911 / 0.079 / 5.76 ; 0.797 | 0.912 / 0.099 / 4.24 ; 0.771 | 0.914 / 0.076 / 4.26 ; 0.761 | 0.910 / 0.095 / 3.92 ; 0.776 |
| 25 | 0.919 / 0.065 / 4.91 ; 0.862 | 0.923 / 0.073 / 3.52 ; 0.853 | 0.920 / 0.064 / 3.50 ; 0.860 | 0.922 / 0.072 / 3.50 ; 0.860 |
| 50 | 0.925 / 0.056 / 4.44 ; 0.842 | 0.931 / 0.061 / 3.44 ; 0.856 | 0.927 / 0.055 / 3.45 ; 0.861 | - |
| 100 | 0.932 / 0.047 / 3.74 ; 0.855 | 0.933 / 0.052 / 3.33 ; 0.874 | 0.931 / 0.048 / 3.34 ; 0.867 | - |

References at K = 100: rfg 0.931 / 0.054 / 2.81 ; 0.892, Labeled only 0.927 / 0.055 / 3.21 ; 0.878.

Reading: (1) rfglspo matches GAN contact depth at every K (|ΔcMAE| ≤ 0.003) and has lower session-1 rotation error at every K (−0.4 to
−1.5°); on session 2 after TTA it is +0.019 / +0.012 at K = 50 / 100, −0.002 at K = 25 and −0.036 at K = 10. rfgls keeps the highest IoU
but its cMAE is 0.005-0.023 above GAN. (2) Round-2 labels improve the K = 10 labels (D40) but the students only marginally: session-1 rot
4.24 → 3.92, session-2 success 0.771 → 0.776 vs GAN 0.797. The K = 10 session-2 gap is not closed; it stays a stated limitation.
(3) After TTA at K = 100, the gated model without synthetic frames (rfg, 0.892) and even Labeled only (0.878) are above rfgls / rfglspo on
s2kin: with 100 labels per object TTA dominates and the training recipe matters little.

## D42. Session-2 adaptation with the main recipe: kin_k25_rfgls_s2 (2026-11-26; 3 seeds)

Same session-2 pseudo-label root as rfg_s2 (real_merge_kin_k25_rfg_s2, no recalibration) + learned-renderer frames (= rfgls recipe).
Test: session-2 test presses only (s2half, 464 touches, never trained on). GAN / rfgls / rfglspo s2half dense evaluated now (same script).

| Model | IoU | cMAE | rot mean (pre-TTA) | rot median (pre-TTA) | < 2° pre-TTA | < 2° after TTA | mean after TTA |
|---|---|---|---|---|---|---|---|
| Labeled only | 0.878 | 0.124 | 15.34 | 12.65 | 0.058 | 0.882 | 4.40 |
| GAN | 0.888 | 0.117 | 9.11 | 5.33 | 0.246 | **0.930** | **2.34** |
| rfg | 0.891 | 0.118 | 10.96 | 7.62 | 0.208 | 0.892 | 3.95 |
| rfgls | **0.892** | 0.114 | 9.04 | 4.58 | 0.245 | 0.909 | 2.54 |
| rfg_s2 | 0.880 | 0.117 | **7.59** | **3.01** | **0.399** | 0.923 | 2.88 |
| rfgls_s2 | 0.887 | **0.112** | 7.88 | 3.33 | 0.395 | 0.916 | 2.97 |

Reading: using the re-placed session's unlabeled touches without recalibration improves the student's own pose (median 4.58 → 3.33°,
< 2° 0.245 → 0.395, +61 % over GAN's 0.246) and leaves dense unchanged (IoU 0.892 → 0.887, cMAE 0.114 → 0.112). After TTA the gain does
not survive: 0.916 vs GAN 0.930, mean 2.97 vs 2.34. Synthetic frames add nothing on top of adaptation (rfg_s2 ≈ rfgls_s2).
Claim supported: "adapts to a re-placed session from unlabeled touches without recalibration (student pose)"; not supported:
"better than the learned-renderer baseline after TTA".


## D43. Image-blind aligner control (2026-12-01; rss2_kin_blind.sh)

Aligner trained exactly like `outputs/rss2_aligner_kin_k25` (K = 25, 8000 steps, bs-real 64, no synthetic frames) with `ALIGNER_BLIND=1`
(tactile image zeroed in `Aligner.forward`) -> `outputs/rss2_aligner_kin_k25_blind`; final train loss 0.064 vs 0.017 with the image.
Labels from the same teacher start (`real_pseudo_kin_k25_alblind`, 3,367 pool frames, `--eval-gt`):

| labels | IoU | cMAE | rot |
|---|---|---|---|
| teacher | 0.671 | 0.115 | 5.76 |
| image-blind aligner | 0.362 | 0.492 | 8.12 |
| aligner (image) | 0.897 | 0.097 | 0.95 |

Reading: without the image the aligner makes the labels worse than its own start, so the correction is read from the image, not from the
distribution of training states. Students `kin_k25_alblind` x 3 (= data_kin_k25_rf.yaml with the blind root; done 12-01 06:13;
dense at best_depth, pose at best_pose, mean ± std of 3 seeds):

| students | testA IoU / cMAE / rot | s2kin IoU / cMAE / rot |
|---|---|---|
| Labeled only | 0.909 / 0.084 / 5.66 | 0.845 / 0.140 / 18.95 |
| image-blind aligner labels | 0.408 ± 0.020 / 0.352 ± 0.014 / 6.79 ± 0.06 | 0.405 ± 0.025 / 0.396 ± 0.004 / 19.55 ± 0.66 |
| aligner labels (rf) | 0.913 / 0.085 / 3.12 | 0.853 / 0.135 / 13.40 |

Students follow the labels: blind-aligner labels make the student worse than Labeled only on every metric (dense collapses), image labels
make it better.
Paper: one sentence in H1 (Sec. V); removed from E2.


## D44. Sensor-B mean teacher and all-label oracle seeds (2026-12-02)

**Sensor-B mean teacher** `S_k25_mt_w1_m` x 3 (= `data_S_k25_semipm_m.yaml` with oversample 2, `train_pilot_e50_pm_mt_w1{,_seed1,_seed2}.yaml`
= e50 schedule + the sensor-A mean-teacher block, w = 1). Dense at best_depth (`sensorB_results.json`), TTA with `outputs/aligner_S_k25_m`
(`rss2_sensorB_ttr_mt.json`, separate file from the loop's `rss2_sensorB_ttr.json`):
IoU 0.831 / cMAE 0.191 (seeds 0.253 / 0.154 / 0.164) / <2 deg after TTA 0.908 (0.908 / 0.908 / 0.909); pre-TTA rot 10.43-10.57.
Below Labeled only on dense (0.849 / 0.127), equal on TTA success; AlignTac (rfgls / maplnrgls_m) 0.895 / 0.089 / 0.913 stays best. Paper: Table I
sensor-B cells of Mean teacher filled (were --).

**All-label oracle** `kin_all_oracle_seed{1,2}` (3,667 S1 labels; seed 0 from 11-13): testA 0.934 / 0.041 / 2.76 and 0.937 / 0.043 / 2.74;
s2kin 0.856 / 0.131 / 12.71 and 0.857 / 0.132 / 13.25. Three-seed s2kin mean 0.856 / 0.131 / 12.87 vs AlignTac rfgls 0.863 / 0.127 / 10.50
(seeds 0.863 / 0.863 / 0.863): AlignTac with 25 labels per object beats the all-label model on S2 in every seed. Paper: Label Efficiency now
cites three seeds (was 1 seed: 0.855 / 0.130 / 12.65).

## D45. Calibration offset beyond 3 mm (2026-12-03; user: how much offset can AlignTac tolerate)

Label grid, same protocol as D40 (`rss2_drift_s1.py --trans 3,4,5,6,8,10 --rot 2 --student-levels 5,10`, K = 25 corrected-label aligner,
every 3rd pool frame; `ablation/pilot_robosoft/rss2_kin_drift_wide_s1_k25.json`, fits in `outputs/rss2_fits/kin_s1_k25_drift_wide`).

| T (mm), R = 2° | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| stale IoU | 0.196 | 0.144 | 0.117 | 0.100 | 0.078 | 0.066 |
| aligner IoU / cMAE | 0.906 / 0.090 | 0.906 / 0.090 | 0.904 / 0.092 | 0.867 / 0.114 | 0.605 / 0.297 | 0.346 / 0.493 |
| aligner rot (°) / trans (mm) | 0.39 / 0.25 | 0.39 / 0.31 | 0.45 / 0.38 | 1.20 / 0.58 | 6.02 / 2.33 | 10.29 / 4.64 |

Flat to 5 mm (> 3x the 1.5 mm training perturbation), degrades at 6 mm, fails at 8-10 mm. Paper H3 updated. Students at 5 and 10 mm
(stale / al, 3 seeds each) queued by `rss2_kin_drift_wide.sh` (roots `real_pseudo_kin_k25_dr{50,100}_{al,stale}`), ~4.5 h per student.

Dense points (`rss2_kin_drift_dense_s1_k25.json`), aligner IoU / rot: 5.5 mm 0.888 / 0.87°, 6.5 0.812 / 2.08°, 7 0.745 / 3.35°, 7.5 0.673 / 4.73°,
8.5 0.525 / 7.48°, 9 0.458 / 8.35°, 9.5 0.394 / 9.41°. Fig. 4a now plots label IoU over 0-10 mm (D40 + D45 grids, R = 2°).
The 12 students (5 / 10 mm) were cancelled on the user's request (2026-12-03): removed from the queue file, processes stopped;
the paper keeps the D40 student result (0.5-3 mm) in the H3 text.
The user then asked to run them after all; re-queued 03:42, all 12 done 09:32 (2026-12-03).

**Students at 5 / 10 mm** (`kin_k25_dr{50,100}_{stale,al}`, R = 2°, 3 seeds; testA dense at best_depth, rot at best_pose; S2 = all 1,813).

| T (mm) | stale: IoU / cMAE / rot | aligner: IoU / cMAE / rot | S2 IoU stale / al |
|---|---|---|---|
| 0.5 (D40) | 0.800 / 0.183 / 3.33 | 0.918 / 0.077 / 2.85 | 0.762 / 0.858 |
| 3 (D40) | 0.380 / 0.501 / 3.39 | 0.918 / 0.078 / 2.85 | 0.351 / 0.858 |
| 5 | 0.279 / 0.545 / 3.41 | 0.916 / 0.079 / 2.90 | 0.271 / 0.857 |
| 10 | 0.288 / 0.593 / 3.44 | 0.363 / 0.378 / 8.86 | 0.280 / 0.321 |

Reading: the aligner students are unchanged from 0.5 to 5 mm (IoU 0.916-0.919, cMAE 0.077-0.079, rot 2.84-2.90), above Labeled only
(0.909 / 0.084 / 5.65). At 10 mm the aligner labels fail (label IoU 0.35) and so do the students (IoU 0.36, rot 8.9°, worse than stale on rot).

## D46. Mean teacher at K = 10 (2026-12-04)

`kin_k10_mt_w1` x 3 (`train_pilot_e150_pm_mt_w1{,_seed1,_seed2}.yaml`, pseudo root `real_pseudo_kin_k10_ng`) and `S_k10_mt_w1_m` x 3
(`train_pilot_e50_pm_mt_w1*.yaml`); same recipe as the K = 25 rows (D44), only the label budget differs. TTA: sensor A with
`outputs/rss2_aligner_kin_k10` (`rss2_kin_ttr_results.json`, seed 0 / seed 2 testA and s2kin run by hand), sensor B with
`outputs/aligner_S_k10_m` (`rss2_sensorB_ttr_mt.json`). Three-seed mean (S1 | S2 | B):
IoU 0.781 / cMAE 0.133 / Rot 8.53 / Trans 1.56 / <2 deg after TTA 0.931 | 0.757 / 0.170 / 21.48 / 2.71 / 0.628 | 0.609 / 0.304 / 13.10 / 1.71 / 0.787.
Seed 2 collapses on dense in both sensors (S1 IoU 0.617, S2 0.628, B 0.343; seeds 0/1: S1 0.861 / 0.865, B 0.729 / 0.754);
same config apart from `seed`, 150 epochs completed, val depth MSE at the last epoch 0.0096 / 0.075 / 0.121. Even seeds 0/1
are below Labeled only on dense (0.895 / 0.110), so the mean teacher degrades with 10 labels per object. AlignTac stays best on
dense everywhere at K = 10. Table: paper/table2_k10.xlsx (not in the paper).
