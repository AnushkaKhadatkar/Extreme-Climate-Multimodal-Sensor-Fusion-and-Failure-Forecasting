# Model 1: evidence sheet for the team analysis

Status 2026-11-26. This sheet lists what the runs support and what they do not. It does not choose a direction. Every
number comes from `RUN_LOG.md`, where the full tables, caveats and log locations are. AP = Car 3D AP, moderate, R40,
IoU 0.5. ECE = expected calibration error (lower is better; the thesis target is below 0.05 with two sensors degraded).

## 1. Supported

| Finding | Numbers (clear / light fog / dense fog) | Strength and limits |
| --- | --- | --- |
| Adding the camera improves detection in real fog | Lidar only 74.57 / 70.97 / 44.09; with camera and gate 77.70 / 76.89 / 67.85; with camera, no gate 77.55 / 76.32 / 68.29 | Large gap in dense fog. One seed per model in this comparison |
| Our model detects better than the reproduced baseline | Baseline 76.59 / 68.26 / 39.49 | The inputs differ (baseline is lidar only), and so do other things (no gt_sampling, fp32, different GPU and software). Do not credit it all to fusion |
| Camera-failure augmentation makes a blurred camera far less harmful | Blur costs about 3 to 4 AP instead of about 30, and it carries over to motion blur, which was not trained on | Clear val, synthetic failures, one seed. The no-gate model gains the same, so the augmentation does the work |
| The reliability scores respond to camera blur and occlusion | Both pass the pre-registered "tracks" rule in all 3 seeds | These two failures barely hurt detection (about 1 AP; 3.8 in one seed) |

## 2. Partly supported

| Finding | Numbers | What stops a full claim |
| --- | --- | --- |
| The lidar score falls as the lidar degrades | Rank correlation with severity -0.63 to -0.91 (fog and sparse lidar) | Fails the pre-registered rule: one seed (666) misses it for both. These are the failures that hurt most (about 45 and 60 AP) |
| The scores respond to a darkened or hazy camera | Correlation -0.34 to -0.54 | Weak until the strongest doses. Detection is not harmed either |
| Calibration is better than the baseline's | Baseline ECE 0.182 / 0.200 / 0.263; camera and gate 0.162 / 0.171 / 0.150 | The lidar-only model is about as good (0.168 / 0.180 / 0.108), so it is not the camera or the gate. All far from 0.05 |

## 3. Not supported by what we have

- **"The scores give early warning."** In mild simulated fog every gated seed had already lost about 10 AP while its median
  lidar score had not moved. One seed lost 32 AP at medium fog with no movement. (Observed after seeing the data.)
- **"A low score identifies the frames the detector gets wrong."** At a fixed severity the score barely relates to a
  frame's recall (rank correlation at most 0.22 in the gated model).
- **"Tracking comes from the gate."** The no-gate model tracks at least as well.
- **"The gate makes the model more stable across seeds."** The advisor said three seeds cannot support this.
- **"The gate improves accuracy or calibration."** With three seeds the advantage did not reproduce (AP gap, gate minus no
  gate: +1.01 / +0.95 / +0.41 on average, with seed-to-seed spreads of 0.88 / 0.62 / 0.95). See section 4.

## 4. Pending: does the gate help when both sensors are degraded?

Seven seed pairs, eight combined failures, on the clear test split. Expected about the evening of 2026-11-27. **Nobody
should open the two-failure results before then.** The rule, fixed in advance:

- Two measures: AP and ECE, each averaged over the eight conditions, one value per seed pair, 97.5% interval.
- "Helps" or "hurts": the interval excludes zero **and** the mean gap is at least 1 AP (or 0.01 ECE).
- Better ECE counts as a success only if the gated model is not more than 1 AP worse.
- Otherwise: inconclusive. The design can reliably detect AP gaps of about 1.5 or more, so "inconclusive" does not mean
  "no effect".

## 5. Not tested

- Failure forecasting: lead time and recovery time. The tools exist; no measurement. Labelled frames are sparse within a
  sequence (median 3 to 9 per sequence), so the 60 s lead-time target may not be measurable as written.
- A corruption engine with physically grounded camera failures that change over time. The fog simulation affects the lidar
  only; the camera failures are our own synthetic ones.
- Transfer to another climate (CADC), the other three models, and any calibration method applied after training.
- Reliability tracking on real fog frame by frame beyond the median scores in the log.

## 6. Questions for the team meeting

1. Which claims in section 1 belong in the headline, and with which limits?
2. Can "the scores respond to degradation" be called monitoring, given section 3? What exactly would the monitor cover?
3. How will each possible gate verdict (helps, hurts, trade-off, inconclusive) be reported? Agree this before it arrives.
4. Which items in section 5 are stated as limitations, and which, if any, are worth doing before 2 December?
5. What result would change your conclusion?

Figure: `figures/model1_reliability_tracking.png` (reliability score and AP against severity, gated model, three seeds).
