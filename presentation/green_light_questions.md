# Green light: likely questions and short answers

Answers are taken from the paper (`3_method.tex`, `4_results.tex`, appendix) and the code
(`single_heliostat/train.py`, `config.py`, `artist_extensions/loss_functions_ext.py`).
Each answer starts with the one-sentence version; the bullets are backup if they dig.

---

## 1. Optimiser: does Adam find the minimum?

**Q: Is the value Adam converges to the true minimum?**
Not guaranteed: the problem is non-convex, so Adam finds a local minimum. We make sure
it is the right one by where we start it, and we check it on simulated data, where the
truth is known.

- Non-convex because the kinematics are chains of rotations (sines and cosines of the
  parameters), and Stage 2 goes through the ray tracer.
- **Start in the right basin.** The geometric initialisation solves the dominant part of
  the problem (one mount rotation) in closed form with Kabsch. Kabsch gives the *global*
  optimum of that sub-problem (SVD, no iterations). Adam only has to refine from there.
- **Near the solution the problem is almost a least-squares fit.** For small angles the
  residuals are nearly linear in the parameters, so the loss is nearly quadratic around
  the start, so there is one minimum nearby.
- **Evidence it reaches the minimum:**
  - On simulated data, the unblocked calibration ends at 0.197 mrad (BA72). This is close to
    the floor set by the deliberate mismatch: the translations are perturbed but not fitted.
  - Started from the true parameters, the centroid loss stays there (0.06 mrad, table in
    App. B).
  - Started 2.2 mrad away, it removes 94 % of the error.
- **Evidence that the initialisation matters (real data, 38 heliostats):**
  - From the geometric initialisation, no heliostat ends above 10 mrad after Stage 1.
  - From the ideal heliostat, with the same setup, 14 heliostats end above 10 mrad.
  - With 5x the epochs, 2 still end above 10 mrad (e.g. AZ27, where the plateau scheduler
    lowers the learning rate too early).

**Q: Adam with a constant step does not settle exactly. How do you stop?**
We lower the learning rate and keep the best validation epoch, not the last one.

- Stage 1: the learning rate is halved after 8 epochs without improvement.
- Stage 2: cosine decay to 0.1x over 500 epochs; best validation epoch from epoch 50 on.
- Stage 2 gradients are noisy anyway: random rays, and batches of 1 photo. So the
  parameters jitter slightly around the minimum. This jitter is small compared with the
  errors we report (the std over draws is 0.04 to 0.09 mrad).

**Q: Why Adam and not Levenberg-Marquardt / L-BFGS?**
Stage 2 has stochastic gradients (random rays, mini-batches) and parameters of very
different scales (radians vs metres), and Adam handles both: it scales each parameter's
step by its own gradient history.

- It is also what ARTIST uses, so the setup stays standard.
- Stage 1 has no ray tracing and could be solved with Levenberg-Marquardt. We kept Adam
  for one consistent setup. This is an honest "could be swapped", not a limitation of the
  results.
- Settings: PyTorch defaults (beta1 = 0.9, beta2 = 0.999), learning rates in App. A.

**Q: Are the fitted parameters the true parameters?**
Not necessarily. Some parameters compensate each other (for example a translation and a
tilt can move the beam in a similar way), so several parameter sets give almost the same
pointing.

- That is why we evaluate the *pointing* (where the reflection axis hits the target), not
  the parameter values.
- It is also why we do not fit the translations and the position: they would mostly
  trade off against the tilts.

**Q: What does the geometric initialisation fit?**
6 numbers: the 4 tilts of the joint axes and the 2 initial actuator angles a_i, by
200 Adam steps on the squared error between the model normals and the Kabsch-rotated
normals R n0.

- The strokes b_i stay at nominal.
- Stage 1 then also frees b_i (8 parameters).
- Stage 2 frees everything except the translations and the position.

---

## 2. The loss: why soft L1?

**Q: Why soft L1 and not plain squared error (L2)?**
Because a few bad photos should not decide the fit. With L2, a photo with twice the error
pulls twice as hard, so its influence grows with its error. With soft L1, the pull of a
large residual is capped.

- Formula (`loss_functions_ext.py:228`): rho(r) = 2 delta^2 (sqrt(1 + (r/delta)^2) - 1).
  - For r << delta: rho is about r^2, the same as L2.
  - For r >> delta: rho is about 2 delta r, linear like L1.
- Gradient: rho'(r) = 2r / sqrt(1 + (r/delta)^2), bounded by 2 delta. So no single photo can
  pull harder than that.
- Real-data evidence (earlier 63-heliostat sweep, older setup):
  - Stage 1 soft L1 beats L2 field-wide on all four metrics (direction median 3.34 -> 2.84 mrad).
  - With L2, Stage 2 was almost a no-op. With soft L1, it improved 54 of 63 heliostats.
- Blocking link: with 10 % of the photos blocked, the error does not change (0.193 vs 0.197
  mrad), because soft L1 already treats the few shifted centroids as outliers. It stops
  being enough once 30 % or more are blocked, because then they are no longer outliers.

**Q: Why not plain L1?**
L1 has a kink at zero: its gradient has the same size however small the residual is, so
Adam keeps overshooting around the minimum. Soft L1 is quadratic near zero, so the steps
shrink as the fit gets close.

**Q: Why not Huber?**
Huber behaves the same (quadratic inside delta, linear outside) but switches with a kink in
the second derivative. Soft L1 is the smooth version, with no branch. Both gave similar results.

**Q: Why not just drop the worst photos (trimmed loss)?**
We tried it. It was unstable: on some heliostats the fit blew up, because the set of
dropped photos changes from epoch to epoch.

**Q: How did you choose delta (1.5 mrad Stage 1, 3 mrad Stage 2)?**
delta is the residual size above which a photo counts as an outlier. It is set around the
typical residual of a good fit.

- It was picked from a small sweep, not tuned per heliostat.
- Stage 2 uses a larger delta because its residual is a distance between ray-traced and
  measured centroids, which also contains spot effects, so typical residuals are larger.
- The Stage 2 delta is given in mrad and converted to metres per heliostat with its
  distance to the target.

**Q: Why the centroid and not the whole image, or the upper edge (Wortberg)?**
Both alternatives depend on a correct model of the spot shape, which we do not have for
real photos.

- A wrong sun size moves every cumulative projection and the upper edge, but not the
  centroid of a symmetric spot: 1.70 / 1.49 vs 0.07 mrad (App. B).
- On a measured mirror, the lower part of the mirror does not send its light to the lower
  part of the spot (BA72 figure). So blocking moves the upper edge too.

---

## 3. Detection: covariance, sun component, score

**Q: Why the covariance and not a pixel-by-pixel comparison?**
Pixels also compare noise (random rays) and small shifts between the two spots. The
covariance is measured around the spot's own centroid, so a shift does not change it, while
missing light does.

- C = sum_k w_k (x_k - mu)(x_k - mu)^T, with w_k = I_k / sum I.
- It describes the spot as an ellipse: its width, its height and its tilt.

**Q: Why write C as v = (sx^2, sy^2, sqrt(2) sxy)?**
C is symmetric, so it has 3 free entries. The sqrt(2) makes the length of the vector equal
the Frobenius norm of the matrix: ||v(A)||^2 = a11^2 + a22^2 + 2 a12^2 = ||A||_F^2. Without
it, the tilt term would count only half as much as it does in the matrix.

**Q: What is the sun component you subtract, and why?**
The sun size is only estimated, so even an unblocked photo can be a bit wider or narrower
than its simulated spot. We remove the part of the difference that a change of sun size
explains, so that only a shape change is left.

- The direction of "more sun" in v-space comes from the spots already simulated for the sun
  estimate: u = (v(C_4.4) - v(C_2.4)) / ||v(C_4.4) - v(C_2.4)||.
- The shape difference is the part of dv = v_photo - v_sim that is perpendicular to u:
  D = || dv - (dv . u) u ||. It is an orthogonal projection, the same step as one
  Gram-Schmidt step.
- Why one direction is enough: a larger sun mostly blurs the spot evenly. It mainly scales
  the ellipse up, so over 2.4 to 4.4 mrad the change follows close to a straight line in
  v-space.
- Cost (expect this one): any part of the blocking signal that happens to lie along u is
  also removed. Blocking cuts away part of the spot, so it changes the ellipse's shape and
  tilt, not only its size, so most of its signal survives. Detection still reaches at least
  90 % of the photos with more than 10 % of their light blocked.
- Units: v is in m^2 on the target (variances), and so is D.

**Q: How do you turn D into a score?**
D is not zero for an unblocked photo either (ray noise), and its noise level differs per
photo. So we measure D in units of its own unblocked noise.

- We simulate 20 more unblocked reference spots for the same photo, each with new random
  rays and a random kinematic error from the kinematics table. For each one we compute D_k the same way.
- z = (D - mean_k D_k) / std_k D_k, the number of standard deviations above the unblocked
  level.
- Why the random kinematic error: the simulated spot is aimed with ideal kinematics, but
  the photo was taken with the true ones. A small orientation difference changes the
  incidence angle and so the spot shape slightly. The references include that variation.
- Example (detection figure): unblocked photo z = 0.6, the same photo 30 % blocked z = 85, limit 4.

**Q: How is the limit set, and does z assume a Gaussian?**
It does not need one. The limit is set empirically, per heliostat: the 99th percentile of
the scores of the unblocked training photos from the other simulated datasets of the same
heliostat.

- So about 1 % false alarms by design; we measured 1.4 %.
- We accept false alarms because a falsely flagged photo costs little. With modelling, its
  blockers come out almost horizontal (at most 2 % blocked); with removal, it is one photo
  less. A missed blocked photo shifts the calibration.

**Q: What does it miss?**
5.5 % of all blocked photos, mostly those with under 10 % of their light blocked (52 %
detected below 5 %). These are also the photos whose centroid moves least (median 0.14
mrad below 5 %).

**Q: Why does it not work on real photos yet?**
Even for heliostats that are never blocked, the real spot differs from the simulated one
more than blocking changes it in simulation. That difference comes from the imperfect
spot model: the surface, the sun shape, effects we do not model. To separate the two we
need real photos with known blocking.

---

## 4. Sun size estimate

**Q: Why V = tr C, and why the curve a + b sigma^2?**
The sun blur is a Gaussian spread of ray directions, and blurring with a Gaussian adds
variance. So the spot variance = what the mirror alone gives (a) + a term that grows with
sigma_sun^2 (b, set by the distance and the geometry).

- We fit a and b from 3 simulated sun sizes (2.4, 3.4, 4.4 mrad) and invert:
  sigma_hat = sqrt((V_photo - a) / b).
- The trace is used because a larger sun mainly makes the spot larger in all directions,
  so it is a size measure that ignores the shape.
- Accuracy: median error 0.02 to 0.11 mrad (at most about 3 % of the sun size). Blocking
  barely changes the median but makes large errors more frequent (sun-size table).

**Q: Doesn't blocking bias the sun estimate (a blocked spot is smaller)?**
A bit, yes: it makes the large errors more frequent. The sun-direction projection in the
detection exists for exactly this reason. The part of the difference that looks like a
sun-size change is removed, so a slightly wrong sun size does not create a score.

---

## 5. Shorter ones, in case they come up

| Question | One-line answer |
|---|---|
| Why two stages? | Stage 1 (no ray tracing, fast) gets the beam onto the target; Stage 2 needs the spot on the target to ray trace a useful centroid. |
| Why is the mirror error half the beam error? | Law of reflection: tilting the mirror by delta turns the beam by 2 delta (in the plane of incidence). |
| Why simulated data for blocking? | Real photos do not record whether they are blocked, so only simulation gives the true pointing and the true blocked share. |
| What is the deliberate mismatch? | The translations and the position are perturbed in the data but not fitted, so the model cannot fit the data perfectly, as on real data. |
| Removal vs modelling? | Removal works while enough photos remain (up to 50 % blocked for BA72); modelling keeps all photos and stays within 0.02 mrad of unblocked for all four heliostats. |
| Why Nelder-Mead for the blocker tilts? | Only 1 to 3 tilts, and the chi-square is noisy (random rays), so a gradient-free search after a coarse grid is simpler and more robust. |
| Why subtract var(S_bar) in the chi-square? | Otherwise a strongly blocked spot (fewer rays, noisier) would be penalised for its own noise. |
| Real-data result? | 2.82 mrad median direction error on 38 heliostats vs 3.46 mrad for the DLR calibration; better for 31 of 38. |
| Why the direction error on real data? | The true pointing is unknown; it is the metric used at Juelich and by Wortberg, and it does not depend on the ray tracer. |
| What is your contribution vs ARTIST? | ARTIST is the ray tracer. The geometric initialisation, the two-stage setup with soft L1, the sun-size estimate, the detection and the blocker modelling are ours. |
| What's next? | Real photos with known blocking (for example by placing neighbours deliberately), or model the blockers for every photo and skip detection. |

---

## 6. Training setup: learning-rate schedules

What the paper runs actually use (`config.py:145`, `train.py:1095`, `hr_v2_ba72.py:52`,
`realdata_v3.py:57`):

| | Stage 1 | Stage 2 |
|---|---|---|
| Schedule | reduce on plateau: halve the LR after 8 epochs without improvement of the validation loss | cosine decay from the start LR to 0.1x over all epochs, one step per epoch |
| Length | 100 epochs, batches of 25 | 500 epochs, batches of 1 |
| Kept result | best validation epoch | best validation epoch from epoch 50 on |

So both are used: plateau in Stage 1, cosine in Stage 2.

**Q: What is the difference between the two?**
Reduce on plateau is *reactive*: it watches the validation loss and lowers the LR only
when the loss stops improving. Cosine is *fixed in advance*: the LR follows
lr(e) = lr0 (f + (1 - f) (1 + cos(pi e / E)) / 2), with f = 0.1 and E the number of epochs,
whatever the loss does.

- Plateau adapts to the run: a heliostat that starts far away keeps the high LR longer.
  It needs a monitored metric that is reliable, and it adds settings (factor, patience,
  threshold).
- Cosine needs only the total length E. It decays slowly at the start (large steps while
  far away), fastest in the middle, and slowly at the end (small steps to settle).

**Q: Why plateau in Stage 1?**
The Stage 1 loss has no ray tracing, so it is deterministic and smooth. When it stops
improving, that is real, not noise. So the schedule can safely react to it, and it adapts
to how far each heliostat starts.

- Its weak point: it can lower the LR before the solution is reached, if the loss
  flattens on the way. This happened for AZ27 when started from the ideal heliostat. The
  geometric initialisation avoids it by starting every heliostat close to the solution.

**Q: Why cosine in Stage 2?**
The Stage 2 validation loss is noisy: random rays and batches of 1 photo. A plateau
scheduler would react to that noise, lowering the LR at random moments, which would
differ between heliostats, draws and methods.

- A fixed schedule makes every run train the same way. This matters for the blocking
  comparison: no handling, removal and modelling are then compared with the same
  training, so the difference comes from the data, not from when the LR happened to drop.
- With noisy gradients, the LR has to go down at the end for the parameters to settle;
  cosine guarantees that it does.
- Why best from epoch 50: in the first epochs the LR is still high, so a low validation
  value there can come from noise rather than from a fitted model.
- Why 0.1x and not 0: training keeps making small corrections until the end. The value
  was not tuned.
- Is 500 epochs needed? Earlier runs converged in about 100 to 190 epochs. 500 is
  generous, and the extra epochs only cost compute, since the best validation epoch is kept.

**Q: So when should you use which?**

| Use reduce on plateau when | Use cosine (fixed schedule) when |
|---|---|
| the monitored loss is smooth and reliable | the loss or gradients are noisy |
| the needed length differs a lot between runs | you can fix a training budget in advance |
| one run, where adapting matters more than comparability | many runs must be compared with identical training |

Short version: plateau for the fast, deterministic Stage 1; cosine for the noisy,
ray-traced Stage 2.
