# AsPredicted form draft

The numbered answers below follow the public version 2.00 form. The service recommends about 3,200 characters, accepts a two-page preview with a warning, and blocks a three-page submission. The participating authors must approve for the record to be saved. Submissions remain private until a participating author generates a shareable PDF. Arrange the approved [full protocol](respyra-h10-validation.md), its immutable version link and the model freeze record before the validation cohort begins. Replace the bracketed protocol link below with the study team's approved immutable reference during submission. Preview the form and check the final pages before approving. [Example form](https://aspredicted.org/qwc8-wh9x.pdf) · [Length rules](https://aspredicted.org/messages/why_limits.php) · [Author approval](https://aspredicted.org/messages/authors5.php) · [Privacy and amendments](https://aspredicted.org/terms%40)

## Copy into the form

**1. Data collected**

It's complicated. Two older Respyra recordings were analyzed for pilot development. They are excluded from prospective tests. At registration no data from the new validation cohort will have been collected. Update this statement if the collection status changes.

**2. Hypotheses**

H1. Mean within-person Fisher-z waveform correlation exceeds atanh(.70). H2. A frozen feature model improves mean waveform RMSE versus calibration-only ChestDT by >.01 normalized spans. H3. A frozen direct phase classifier improves 3-class macro-F1 versus the ChestDT slope rule.

**3. Outcomes**

Use concurrent Vernier force for waveform and bidirectional airflow for inhale, exhale and verified hold. Score at 10 Hz using the actual causal emission time and fixed clock correction. H1 and H2 use seated paced trials; H3 also uses hold trials. Report CCC, bias, coverage and event timing.

**4. Conditions**

Everyone completes 15 s calibration, two 60 s spontaneous, four 60 s variable-paced (6/10/14 breaths/min), two 60 s hold and one 60 s movement trial. Randomize the six spontaneous/paced trials. Hold and movement trials follow. Polar estimates are recorded in parallel and hidden.

**5. Analysis**

Use the full protocol for initial calibration, causal features and model fitting. Select models in separate development participants with nested grouped folds. Freeze code, model and alignment before validation. Average eligible trial z and RMSE per person. For phase, pool eligible times per person and count unknown outputs as misses. Use one-sided participant-level one-sample or paired t tests and Holm correction over H1–H3, alpha .05. Report participant-bootstrap 95% CIs. Practical waveform use requires CCC≥.65 and coverage≥.90. Phase use requires macro-F1≥.75, hold recall≥.70 and coverage≥.90. Both require the relevant hypothesis tests.

**6. Exclusions**

Reference-evaluable requires >=3 paced trials with >=45 s usable reference and >=2 verified holds. Mark reference gaps >.30 s, sensor failures and indeterminate flow using masked review. Retain motion challenges separately. Retain Polar absences as misses or waveform penalties. Assign r=0 for <70% coverage or constant/absent estimates; assign .50 spans absolute error per missing waveform point. No error-based outlier removal.

**7. Sample size**

Development stops at 20 evaluable people or 24 enrolled. Validation stops at 40 evaluable new people or 48 enrolled. Use consecutive eligible enrollments and check only reference evaluability for stopping.

**8. Other analyses**

The two prior recordings informed development; belt plateaus had no verified airflow. Secondary outputs include frozen cue-only comparison, spontaneous/motion performance, rate error, and hold event timing at +/-0.5 s. Full frozen protocol and model record: [approved version link].

**9. Name**

Prospective validation of Polar H10 respiration estimates during Respyra tracking
