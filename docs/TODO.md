# dex_rl — TODO

Replay architecture items were refreshed on 2026-09-14. Earlier experiment
results below retain their original settings and API vocabulary; in particular,
historical `warmup_transitions` measurements predate today's
`algo_cfg.replay.min_complete_slots`. They do not validate windowed configs.

---

### Action chunking

- **Elastic chunk qualification:** dex-scale's elastic GPU suite exercises
  single-action policies. Elastic resizing with multi-action policies remains
  unqualified; add explicit coverage before claiming support for that combination.
- **Cadence capability API:** consider a single declared cadence accessor across
  hosts and wrappers. Existing policy, selective and camera capabilities remain
  separate; wrapper forwarding and absence are covered by tests.
- **Episode reporting parity:** add a cross-host test feeding identical chunked
  transitions to local and distributed collectors. Consider sharing the remaining
  episode accumulator after that test pins the reporting behavior.
- **Native macro execution:** evaluate an environment-native `step_chunk` only with
  measured dispatch/synchronization benefits. Preserve native teacher cadence,
  physical control duration, per-control rewards and flags, resets/padding,
  reached-state auxiliary labels and independent image cadence. Increasing
  simulation decimation alone does not provide those semantics.
- **Multi-action SAC/TD3:** their maintainers own replay, target and discount
  semantics, reset handling and local/distributed collection integration. Current
  multi-action support is PPO (including native SAPG) and synchronous DAgger.
  Convert dex-scale's per-draw decision-row counter to physical controls when
  adding chunked off-policy replay semantics.
- **ROS2 split deployment:** support requires phase-aware CUDA recordings and
  coordinated resets across policy/fabric processes. Multi-action checkpoints
  are currently rejected; single-process deployment supports them.
- **External head implementations:** revalidate head and assembly compatibility.
  Preserving core single-action vector events does not establish compatibility
  for an external head outside the core head base.

### Off-policy (SAC / TD3) — follow-ups

- **Per-draw use-count eviction (a `KeepKUses` for window learners).** `KeepKUses` decides
  residency in `frees()` at consume, which a per-draw (SAC/TD3) learner never calls, so
  under it a slot would never be freed and the policy would silently behave as
  `RecycleOldest`; composition rule (h) refuses the pairing today. The obvious hook —
  count draw touches in `SlotTable.account_draw` and free at k — is not a use count at
  these replay ratios: the anchors touch a slot ~4× per update, so `KeepKUses(k=16)`
  would free a round in ~4 updates. The semantics ("k uses" in transitions drawn per
  slot, or in updates that touched it) need designing before the `frees_on_draw` path is
  implemented. Follow-up, not in the replay-buffer series.
- **A second critic head for the RND return (Burda et al. 2018, two value heads).** An off-policy
  RND recipe adds `weight * bonus` to the 3-step extrinsic sum and fits the mix with the one C51
  head (101 atoms over ±6): the bonus is normalized by its running std, the extrinsic return by
  `return_std` under the `g_max` floor, so the sum has no bound inside the support. Measured on a
  dexterous lift task (Oct 2026, SAC and TD3 + RND weight screens): at weight 10 the intrinsic
  return pins `q_target_mean` at 5.8-5.9 for the first hour and liftoff slides from 12-15 to
  55-70 min; weight 1 stays clear (1.8-2.9) and ships.
  The principled fix is a second categorical head per member on the shared trunk for the intrinsic
  return, with its own support and discount and its own TD loss on the bonus stream, the actor on
  `Q_ext + weight * Q_int`; the weight then scales a bounded term instead of crowding the support.
  Follow-up MR; the two-stream mix stays the shipped contract until then.
- **RND twins restate their parent in full.** The loader's `_include` merges shallowly by
  top-level key, so an RND twin that included its tuned parent and set `algo_cfg.exploration`
  would drop the rest of `algo_cfg`; a twin restates its parent by hand.
  `configs/ant/dex_rl_sac_rnd_cfg.yaml` differs from its parent (rollout_horizon, the lrs, the
  support, batch size, n_step, tau, init_alpha, reward.enabled) while its header claims
  otherwise; its header needs its own fix. A deep merge in the loader, or an includable
  `algo_cfg` block, would let a twin carry only its delta.
- **SAC diverges on ant, cause unknown — the largest open item.** 3 of 10 seeds at
  32.768M collapse (Wilson 95% `[11%, 60%]`). Conditional on surviving, SAC finishes
  `150.6 ± 2.5`; unconditionally `105.0 ± 23.3`, so both numbers have to be quoted
  together. The failure is a step function, not a drift: all three failing seeds are
  indistinguishable from the healthy ones until they peak at 146–153, then fall from above
  half their peak to below a tenth of it in `0.33M / 0.33M / 0.49M` steps, at 20.6M, 26.0M
  and 23.6M. Nothing recovers. Truncate the same curves at 16M and every seed is healthy —
  every measurement that tuned ant was taken at 4.1M, so no earlier experiment could have
  seen it. Ruled out: clamping `log α` at 1.0 and at 0.05 leaves the healthy seeds
  *bit-identical* (the clamp never binds) and the three failures still fail, so the critic
  leads and α follows; the multi-step entropy correction does not change it either, and at
  n=3 it is 34% likely to come back clean by chance regardless.
  `q_divergence_limit` makes it loud but does not fix it, and its message overstates what
  it knows — it says "a critic that runs away" while only seeing a threshold crossing.
  *Concluded:* cosine-annealed LR removes the excursions (4/15 unannealed vs 0/14
  annealed) without buying return, and the ant configs ship it; whether it prevents a
  full *collapse* was never shown, so the mechanism stays open.
- ~~Shadow hand is far behind PPO~~ — **resolved; the replay ratio was the hinge.**
  Raising it from 2 to 8+ (and re-deriving the constants at the new point) took the
  feed-forward configs past PPO, and the C51 critic took them to 12098 (SAC) / 11620
  (TD3) against PPO's 7687 at 327M; the recurrent winners now sit at 12883 / 11751
  against PPO-LSTM's 8494. Headers of `configs/shadow_hand_ff/` and
  `configs/shadow_hand_lstm/` carry the numbers.
- **Inter-task bleed is a recurring defect, twice now.** Ant inherited cartpole's
  `init_alpha: 1.0` (3.3 → 80.7 once re-derived) and `fixed_sigma: 0.1` (49.7 → 63.2);
  shadow hand then inherited ant's values for both, and both had to be re-measured again
  (`init_alpha` 0.01 → 0.005, `fixed_sigma` 0.3 → 0.5). Worse, shadow-hand TD3's critic lr
  of 1e-3 came from an ant *sweep arm*, not even from ant's shipped config, and violated
  the η_π = η_Q rule this repo's own tests already established — corrected to 3e-4.
  **Start a new task from the published defaults and re-derive from there.**
- **Re-run the recurrent cartpole bench.** The 5-seed table below (sac-lstm 294.3 /
  td3-lstm 215.5) was produced with the affine-Q wiring fixed further down, so it
  measures that bug rather than recurrence. The arms need re-running against the
  corrected configs before recurrence can be compared to the feed-forward path on
  cartpole (the shadow hand has since answered the question in recurrence's favour).
- ~~Recurrent tuning is still untouched~~ — **resolved by the CARBS campaign.** The
  load-bearing knob was `stride` (window overlap: 929 → 3181 for TD3 from that alone),
  then zero-init + short windows at a one-step horizon + constants re-derived at that
  geometry; `seq_length`/`burn_in`/`state_init` were each null on this task. What
  remains open is wall clock: the recurrent winners cost 7.98–9.47h against PPO-LSTM's
  1.98h at equal env steps.

  *Fixed (2026-07-30) — recurrent critic was affine in the action.* The graph was
  `obs → LSTM(mlp_units: []) → concat(emb, action) → LinearValueHeadBlock`, one linear
  layer after the fusion, so `Q(s,a) = w_e·emb(s) + w_a·a + b` and `∂Q/∂a` was a single
  constant vector — measured relative spread across states exactly `0.000000`, against
  `0.1415` for the feed-forward critic. The actor loss therefore handed every state the
  same ascent direction and the only policy it could express was a constant action: the
  trained actor's mode had std `0.037` across envs against a target std of `0.364`, with
  MSE `0.332` — worse than the always-zero baseline `0.239`. The fix is a post-fusion MLP
  (`concat(emb, action) → MLP → value_head`), which is LSTM-TD3 / Ni et al. / RESeL's
  "current feature extraction" stage; `_validate_recurrent_wiring`'s "action after the
  recurrence" rule had been implemented without it. `OffPolicy._validate_critic_action_path`
  now raises at construction when `∂Q/∂a` comes back bitwise identical across probe states.

  Why it survived so long: nothing downstream degrades. The TD loss converges, the targets
  are right, the gradients are live, no metric goes non-finite — only the actor's
  expressible policy class is destroyed. Target alignment, actor gradient flow, the `done`
  convention, encoder capacity (feed-forward at `hidden_dims=(16,)` learns −12.28 → −0.43)
  and global learning rate (at 3e-4 *both* arms go flat, so 3e-3 was not over-driving the
  encoder) were each measured and cleared before the wiring itself was suspected.

  Two dead ends worth not repeating. The `seq_length=1, burn_in=0, zero` run was cited as
  proof the defect was "in the recurrent update itself"; it proves nothing, because there
  every scored value sits at a zero LSTM state while every bootstrap target sits at state
  age 1 and those age-1 values are never themselves scored — self-inconsistent by
  construction, not a feed-forward-equivalent control. And the first alignment probe's
  apparent backward leak was TD3 target-smoothing noise (0.147, against a 0.298 effect);
  with `action_noise: null` the same-batch control is 0.000000 and the structure is exact.
- **Cartpole benchmark, 5 seeds, tail-averaged** (256 envs, 1,228,800 env steps per run).
  This supersedes the single-seed table that recorded TD3 at 124.5:

  | arm | reward | std | 95% CI | wall s |
  |---|---|---|---|---|
  | ppo | 295.3 | 0.2 | [295.2, 295.5] | 29 |
  | sac-lstm | 294.3 | 0.8 | [293.6, 295.0] | 572 |
  | sac | 294.1 | 0.4 | [293.7, 294.5] | 161 |
  | td3 | 240.3 | 29.7 | [214.3, 266.3] | 157 |
  | td3-lstm | 215.5 | 62.4 | [154.4, 276.7] | 590 |

  PPO reaches the same return 5.5x faster than SAC. Recurrence costs about 3.6x wall clock and
  buys nothing on a task with no memory requirement. TD3 is separably below SAC, but the
  interesting number is the spread, not the mean: PPO and SAC land within a point of each
  other on every seed (σ ≈ 0.2–0.8) while TD3 ranges 190–267 and td3-lstm 142–279. TD3 solves
  this task on a good seed and stalls on a bad one, so the thing to fix is reliability.
- **Benchmark numbers need a tail metric and several seeds.** The arms above were previously
  quoted from one seed's final logged `Env/ep_rew_mean`, which is a single noisy window of
  episodes. That is how TD3 came to be recorded at 124.5. The final point carries roughly
  three times the spread of the tail average (σ ≈ 60 against ≈ 20), and a one-seed screen over
  24 arms ranked cells that sat inside their own noise. Anything quoted as a result wants ≥3
  seeds and a tail average.
- **Do not enable reward normalization for TD3 on cartpole — it hurts.** A single-seed screen
  suggested +53, which was noise with the sign flipped. Over 10 seeds a side on the tail
  metric the main effect is −27.8 (p=0.054), and at the shipped `policy_delay` it is −40.7
  against baseline (p=0.026, separable). It interacts with the actor cadence (+25.7: less
  harmful at delay 1), so it is not simply neutral. `return_std` also rescales `q_loss` by
  two orders of magnitude, so loss curves are not comparable across the setting.
- **Ant SAC's `init_alpha` was 50x too high — fixed, and worth understanding.** The config
  returned 3.3 ± 0.2 over five seeds where the matched TD3 config returned 49.7; at
  `init_alpha: 0.01` it returns 82.9 ± 3.5 and beats both TD3 and PPO.

  Automatic entropy tuning was on the whole time and working — α adapted 1.0 → 0.026 — which
  is why the logs looked healthy. Tuning fixes the endpoint, not the transient. While α is
  still near 1 the soft target carries `+α·H` per step, and ant's 8-dim action space sits near
  H = 5.3, so at γ 0.99 the value target is inflated by about `α·H/(1-γ)`. The critic fits it:
  `q_mean` and `q_target_mean` agreed to four figures with `q_loss` at 0.26 while a per-step Q
  of 18.8 implied a return near 190 against an actual 2.8. Self-consistent and wrong by two
  orders of magnitude, and lowering α afterwards does not unwind it.

  Two independent confirmations. Return against `init_alpha` is an inverted U — 3.3 / 14.0 /
  39.1 / 59.4 / 80.6 / 82.9 / 72.1 / 60.5 for 1.0 / 0.2 / 0.1 / 0.05 / 0.02 / 0.01 / 0.005 /
  0.002 — so the entropy term does earn its place, just far below the shipped value. And
  raising the α learning rate substitutes for lowering α₀ (at α₀ 0.2, 3e-4 → 3e-3 takes 14.0
  to 65.2): both shorten the window during which the target is inflated, which is what the
  mechanism predicts and a coincidence would not.

  **Ruled out** by direct test, each still broken at ~3 with `q_mean` rising to ~22.6: target
  policy smoothing, and a lagged target policy. Those were the obvious structural suspects —
  SAC evaluates its target at the live policy's fresh sample where TD3 uses a lagged one plus
  clipped noise — and they are not the cause here. `n_step: 1` made it worse (−0.7, `q_mean`
  58.5), so multi-step returns are helping on this task rather than hurting.

  Follow-up: ant's α learning rate is 3e-4 where cartpole's is 1e-3, an inheritance nobody
  chose, and the sweep shows the rate is a lever in its own right. Left alone for now.
- **Ant TD3's exploration sigma was the lever; the secondary knobs were not.** A one-factor
  screen from the 49.7 baseline moved three things in the right direction — sigma 0.1 → 0.2/0.3
  (63.2), tau 0.005 → 0.01 (57.0), target smoothing (0.2,0.5) → (0.3,0.5) (56.9). Combining
  all three reaches 64.4, which is 1.2 over sigma alone against a seed spread near 4: the tau
  and smoothing gains were compensating for under-exploration at sigma 0.1 and disappear once
  it is fixed. Only sigma changed in the config. Everything else measured neutral or worse,
  including `policy_delay` 2 (37.1, re-confirming the delay-1 choice on a second task) and
  `n_step` 1 or 5 against 3.
- **DrQ-v2's actor objective did not help on ant (measured under the earlier `sample` implementation).**
  At the time `actor_action: sample` drew from the head's own exploration distribution with its
  σ and `noise_clip` (DrQ-v2's form); at matched sigma 0.3 it returned 55.6 against 63.2 for
  the published TD3 objective at the mode. At sigma 0.1 every variant sat inside the baseline's
  noise, which the clip-only arm explains: clipping a 0.1 sigma at 0.3 is a 3σ bound that
  essentially never binds. Not fully attributable — the sigma-0.3 DrQ arm changed the objective
  and introduced an actually-binding clip at once. The current implementation defines `sample` as the draw with the
  critic target's smoothing noise through the head's sampler (URL Benchmark's actor update), so
  the measured implementation is not shipped here and the numbers cannot be reproduced
  with the current config. They remain a historical negative result, not validation of
  the current implementation.
- **`gradient_steps: 8` is the return-per-minute optimum on ant, bracketed on both sides.**
  Three seeds a side, return / wall clock / return-per-minute:

  | steps | SAC | TD3 |
  |---|---|---|
  | 1 | 6.7 · 139 s · 2.9 | 5.0 · 142 s · 2.1 |
  | 2 | 16.9 · 155 s · 6.5 | 14.0 · 156 s · 5.4 |
  | 4 | 48.7 · 187 s · 15.6 | 42.4 · 191 s · 13.3 |
  | 8 | 80.7 · 252 s · **19.2** | 63.2 · 256 s · **14.8** |
  | 16 | 93.9 · 400 s · 14.1 | 76.4 · 381 s · 12.0 |
  | 32 | 100.3 · 647 s · 9.3 | — |

  Trimming steps costs return faster than it saves time, for both algorithms — the shape is
  the same, so this is not an artefact of SAC's temperature. Wall clock floors near 140 s on
  fixed environment-stepping and setup cost, so the gap to PPO's 132 s is structural and not
  reachable by cutting updates. Raising steps keeps buying return with sharply diminishing
  scale — SAC gains 16% from 8 to 16 and 7% from 16 to 32, each doubling costing about 1.6x
  wall clock — so 16 or 32 are defensible when final return matters more than iteration
  speed, and the config stays at 8.
- **`warmup_transitions` silently eats `num_updates`.** The training loop counts every
  collector iteration as an update, and `OffPolicy.update` returns before its gradient loop
  while the ring is still filling, so warmup iterations consume the budget without learning.
  On ant that is `65536 / (8 * 256)` = 32 of 2000 iterations, leaving 15,744 gradient steps
  where the config reads 2000 updates. Harmless at 1.6%, but a warmup of 500k transitions on
  the same task would quietly cost 12% of the gradient steps with nothing in the config or the
  logs saying so. Two consequences: a warmup sweep is not isolating warmup — it varies total
  gradient steps too, which is worth subtracting before reading one (measured: dropping ant
  SAC's warmup 65536 → 2048 buys 1.6% more gradient steps, about +0.2 return against a +4.2
  observed difference that is itself inside the seed spread) — and either the loop should stop
  counting warmup iterations toward `num_updates` or the coupling should be stated where the
  field is set.
- **Neither `rollout_horizon` nor `warmup_transitions` is worth tuning on ant.** Holding env
  steps, total gradient steps and the replay ratio fixed, horizon 2/4/8/16 returns 77.4/77.5/
  80.7/79.9 for SAC and 64.7/61.7/63.2/62.5 for TD3 — flat inside the seed spread, and wall
  clock moves only 248–277 s. So the interleaving granularity does not matter at a fixed
  budget and the shipped 8 is arbitrary but harmless. Warmup 2048/8192/32768/65536 returns
  84.9/81.9/81.3/80.7 for SAC and 60.8/66.3/63.2/~63 for TD3: no ordering worth acting on, and
  it cannot save wall clock because more warmup means *fewer* gradient steps, not more.
- **Ant SAC diverges on 3 of 10 seeds at 32.768M steps — the same open item as the
  first entry above, in detail — and capping the temperature does not fix it.** When it works it is the best arm measured, 148.7 ± 5.3
  against TD3-min's 122.5 and PPO's 77.3, and remarkably consistent. When it fails the
  return goes to zero and `q_mean` reaches 1e10–1e11. There is nothing in between: healthy
  `q_mean` tops out at 17.3, seven orders below the failures. Quote the healthy mean
  conditionally — averaging the blowups in gives 103.7 ± 72.7, which describes no run that
  happened. `nan_guard` cannot catch it, since 1e10 is finite.

  `entropy.alpha_max` was added to break an assumed temperature/critic feedback loop. At
  `alpha_max: 1.0` the clamp binds exactly as intended — α pins at 1.0 where it previously
  reached 3.6e5 — and **the same three seeds still diverge**, reaching `q_mean` 2.4e11. So
  the loop is not what drives this. One trace settles the ordering: at seed 6 `q_mean` goes
  15.5 → 2.07e4 while α is still 0.00249, i.e. the critic blows up first and the temperature
  follows it. The 1.0 ceiling was also chosen badly — against the healthy α of 0.001 rather
  than against the `init_alpha` sweep, which already showed sustained α of 0.1 costs about
  half the return. A cap that permits 1.0 permits the whole harmful range.

  `alpha_max: 0.05` was then tried at ten seeds — fifty times healthy, below the level the
  `init_alpha` sweep measured to hurt — and gives **the same 3/10, the same three seeds**. A
  tighter cap lowers the magnitude the blowup reaches (3.5e9–7.0e9 against 1.6e10–3.5e10
  uncapped) without changing whether it happens, which is what amplifying a runaway it did
  not start looks like. Healthy seeds are bit-identical at every cap, so the knob costs
  nothing and buys nothing; it stays as a measured negative, not a fix.

  **The temperature is ruled out.** The remaining untested structural difference from the
  stable TD3 arms is the target: SAC evaluates the live policy's fresh sample where TD3 uses
  a lagged policy with clipped smoothing noise. That is one arm to test and has not been run.
  `algo_cfg.q_divergence_limit` now aborts on a runaway rather than letting it spend the
  budget and report a number.
- **Cartpole may be too saturated to tune on.** PPO 293.8 and SAC 293.0 against TD3's 226.5
  crowd a ceiling near 300, so real differences compress into the seed band and need ~30–60
  seeds a side to resolve. Ant has the dynamic range; prefer it for anything finer than a
  large effect.
- ~~Measure stored state vs zero init~~ — **measured: null, three times,** on the shadow
  hand (and a fourth for the critics); zero is the lower-variance arm and the shipped
  winners run it for both owners. The literature split resolved toward the
  continuous-control side in our regime.
- **Context-encoder learning rate** — RESeL (2405.15384) reports that recurrent off-policy
  needs the RNN encoder on a much lower LR than the MLP layers (5e-6..1e-5 vs 3e-4), and
  credits that for its stability. We currently give every actor parameter one LR.
- **Burn-in cost** — the prefix is unrolled once per value call (TD loss, actor loss,
  target). Caching the post-burn-in live-critic state would save one of the three; left
  simple until a profile says it matters.
- **MPO** — third `policy_loss` on the same algorithm, the natural next entry
  after SAC/TD3. Needs the E-step/M-step split and a KL-constrained actor update.
- **Distributed replay follow-ups** — `SlotBuffer` and dex-scale's `SharedSlotBuffer`
  now use the same slot table and logical index. Shared default/trailing/logical
  reads, recurrent snapshots and sequential writer reattachment are implemented.
  Logical mode still requires one learner shard per node; scheduler migration and
  fencing overlapping old/new clients remain open. See [replay modes](replay_windows.md)
  for current host limits. The metadata/sampler ABI still uses NumPy CPU views;
  a Torch migration must cover both hosts and external plugins together.
- **Vectorized critic ensemble** — `QCritic` runs `num_critics` independent graphs
  (faithful, simple). FastTD3/FastSAC batch them into one weight tensor; worth doing
  if the critic forward shows up in profiles.
- **BlockGraph ensemble support → dissolve `QCritic` + `shared_trunk` + `q_critic.trunk`**
  (including the shared trunk): `QCritic` holds N separate graphs,
  `SharedTrunkConfig` hands the actor's trunk across explicitly, and `q_critic.trunk`
  is a second graph built in `QCritic.__init__` with its own `target_trunk` deep copy,
  its own DDP wrapper (`wrap_for_training` / `rewrap_distributed`), its own `trunk` /
  `target_trunk` checkpoint keys and its own refusal set — all only because
  `BlockGraph` cannot express an ensemble. Give it ensemble support, then fold the
  critic ensemble, the Polyak copies, trunk sharing and the ensemble trunk back into
  ordinary graph wiring — the TODOs in `q_critic.py` / `off_policy/config.py` mark
  the seams. Until then the hand-off pattern must not spread to new call sites.
- **Required-or-raise migration for `_parse_cfg` defaults**: `OffPolicy._parse_cfg` silently defaults `gamma`, `n_step`,
  `batch_size`, `gradient_steps`, `policy_delay` — inherited
  from how the pre-existing algos parse config. Direction: required-or-raise, the
  convention the `normalization` block established. Migrating existing fields is a
  breaking config change across every YAML in dex_ws, so coordinate it with a PPO
  cleanup rather than doing it piecemeal; until then a new field carries a default
  only in the `weight_init` form — the dataclass field as the one source, read with
  `cfg.setdefault` + `require_choice` so an unknown value raises and the effective
  value is recorded in the saved run config (AGENTS.md *What NOT to do* records the
  rule). Known gap left by the
  vocabulary cleanup: PPO/DAgger keep tolerant ``cfg.get(...)`` reads for
  ``num_updates`` and ``amp_dtype`` because develop's later handling of both depends
  on it; strict ``cfg[...]`` for those two is part of this migration, not of vocabulary cleanup. Also
  of record from that cleanup: for a dict config that omits them, PPO's effective defaults moved
  from the old ``_parse_cfg`` fallbacks (``num_epochs`` 10, batch 64) to the dataclass
  (``num_epochs`` 4, ``minibatch_size`` 512) — intended, one source of defaults; every
  in-tree config sets both explicitly.
- **Sim validation** — the shipped cartpole configs are CleanRL-parity starting
  points, not tuned results; ant and the shadow-hand families were tuned on real
  Isaac runs (their headers carry the measurements).

### High Priority

- **~~dex's dex-rl YAMLs must spell their data-plane blocks~~ — done in
  dex: the program lift agents (`src/dextrah/envs/kuka_allegro/lift/agents/` and
  their rizon_sharpa siblings) write the full host `buffer:` block, which is what the
  shipped-config rule in AGENTS.md asks for. PPO and DAgger have no replay value to state
  beyond `REPLAY_DEFAULTS`, and that rule forbids restating it or `planner: EpochPermutation`.**
- **~~Harden the CLI override merge~~ — landed in the replay-buffer series:
  classes (1)/(2) and the caught KeyError raise, `unknown_overrides` is the shared
  predicate, `tests/test_override_strictness.py` gates the templates. Two stale templates
  were found by the gate and fixed. What remains is class (3), below. Assessment kept for the
  record:**
  The bare override pass predates this hardening. Shipped osmo / sweep templates with a
  stale token now fail at config load, which is the point.
  Where: `src/dex_rl/utils/dex_rl_cfg.py` — `apply_dex_rl_overrides` (section pass, then bare
  pass) over `apply_overrides` / `_set_nested`; the same token stream feeds
  `load_dex_rl_cfg` (train.py, play.py, `configure_training_cameras`, dex_scale rollout),
  `apply_dex_rl_overrides` direct (dex_scale learner) and `apply_overrides(env_cfg, …, "env")`
  in `make_isaac_env` / `create_isaac_env`; dex_scale forwards its launcher's unknown CLI
  args verbatim as `config_overrides` to rollout and learner, which is why the docstring says
  unknown tokens "silently no-op". Three silent classes today: (1) a bare `key=value` for a
  key the YAML does not spell is dropped (this is how a `min_final_reward=-12.0` CI override
  gated nothing for a while; also any typo'd bare key); (2) a prefixed token whose prefix is
  not a dict in the YAML is dropped — a typo (`algocfg.lr=`) or a real section the config
  lacks (`q_critic.num_critics=3` on a PPO YAML); (3) a known prefix with an unknown leaf is
  CREATED on the dict (`algo_cfg.minibatch_sizee=`) and ignored, because the algos read
  `algo_cfg` with `cfg.get` and nothing sweeps for unknown keys (only `algo_cfg.replay` and
  `buffer` refuse them); a typo mid-path raises `KeyError`, which is caught and printed as
  `[override] warning: could not apply` — a print, not a raise. Dangling `--flag` tokens are
  already rejected by `validate_train_args`.
  Recommendation: raise for classes (1) and (2) and for the caught `KeyError` — all
  decidable from the YAML alone and never able to take effect. "Known" = a top-level key the
  YAML spells (scalar or section) ∪ `_DEFAULT_OVERRIDE_PREFIXES` ∪ `{evaluation}`; a default
  prefix absent from the YAML (`q_critic` on PPO) raises too. Class (3) cannot be judged from
  the YAML — "absent block = default" is deliberate (`algo_cfg.cuda_graph=true` on a YAML that
  omits it is legal) — so leaf strictness belongs to the algo parsers' required-or-raise
  migration (below); interim: print one line per created leaf so a typo is at least visible.
  Cross-repo: dex-rl owns strictness, dex_scale filters non-dex-rl tokens out of
  `config_overrides` (today it forwards everything unknown; the only foreign tokens it
  legitimately shares are `env.*`, which dex-rl's own pass also consumes, and its variant
  keys, already lifted before dex-rl sees them). Assessed 2026-09-04.
- **RNN mask in loss reduction** — losses return `(B,)` tensors, registry applies masks before `.mean()`. Required for `seq_length < horizon_length` correctness
- **Unified observation space / keys resolution** — obs_groups resolution is fragile across env types: Isaac Lab convention (auto-detected), Dict envs without a `policy` role (YAML required), plain envs (fallback). Unify into a single robust path that works for all env types without relying on callers to pass obs_groups explicitly. Currently a flat per-key Dict env (no `policy` role) loses its states split if obs_groups isn't passed: `detect_obs_groups` returns `None` and the dict is forwarded whole as the policy observation; a role-keyed Dict without a `policy` role instead raises at the first split, naming the `obs_groups` remedy.

### Medium Priority

- **`update_blocks` / N-group obs wiring (the deferred half of the config cleanup).**
  Today the update schedule is bound to exactly two hardcoded blocks (policy, privileged
  critic), `obs_groups` is exactly `{obs, states}`, `ObsConfig.extract` returns a fixed
  2-tuple, and two mechanisms exist for "a critic that sees privileged obs" (the in-graph
  `_critic_encoder` and the standalone `Critic`). Target: an update block = one trainable
  graph + the obs groups it consumes + its `UpdateBlockConfig` (optimizer / lr_scheduler /
  num_epochs / minibatch_size) + its losses, declared under `update_blocks:`; `PPO.update`
  iterates the declared blocks; the critic becomes an in-graph value head that is one block
  (deleting `Critic.minibatch_plan`'s bespoke schedule and its `_rnn_priv_*` keys). Sequencing: (1) N-group
  `ObsConfig` + `extract` returning `{group: tensor}`, legacy `policy_keys` / `critic_keys` as
  derived views; (2) `update_blocks` parse + a legacy-shape translator + a parity test; (3)
  block-loop `PPO.update` (two blocks via the translator, no behaviour change); (4) fold the
  standalone `Critic` behind a numeric-parity gate on the priv-critic suite; (5) migrate task
  YAMLs, then remove the translator. Blast radius: every task YAML, dex_scale
  (`agents/dex_rl/rollout.py`, `buffer.py`, the `critic_obs` key), external PPO subclasses.
  Formerly `docs/config_single_source.md` §2 and `docs/generic_obs_wiring.md`; the landed
  half of those docs is the "Config defaults have one source" entry in docs/design_record.md.
- **`entropy_anneal` — reintroduce as its own MR.** A decaying entropy bonus rode into the
  vocabulary cleanup (4 `PPOConfig` fields + an in-place `entropy_loss.weight *=
  decay` per update) and was stripped: no test, doc or config exercised it; it was not
  resume-safe (the weight never entered `checkpoint_state`, so a resumed run restarted the
  decay at `entropy_coef`); and `DAggerConfig` inherited the fields while `DAgger.update`
  never annealed, a silent no-op. Reintroduce as a feature MR: compute the coefficient from
  the update count, `max(entropy_coef_min, entropy_coef * decay ** k)`, so resume continues
  the schedule; checkpoint whatever state it needs; wire (or reject) it for DAgger; a test;
  a docs/design_record.md entry.
- **Buffer declaration consolidation — completed.** `Algorithm.tensor_specs` and
  `bind_buffer` own the declaration/binding sequence used by both hosts.
  `_obs_shapes` is still used by algorithm normalizer construction; it is not dead.
- **RND dual value heads (full Burda recipe)** — phase 2 of `algo_cfg.exploration`. The
  current single-critic combination is exact for shared γ + shared done-mask: GAE is linear
  in (rewards, values), so `A(c_e·r_e + c_i·r_i, c_e·V_E + c_i·V_I)` in one pass equals
  `c_e·A_E + c_i·A_I` from two — i.e. "sum the values before the advantage" is only valid in
  the case where Burda's own §3.2 ablation found dual heads buy nothing. The paper's recipe
  exists to *break* that linearity — γ_E=0.999 episodic vs γ_I=0.99 **non-episodic** (dones
  forced to 0 in the intrinsic recursion; bootstraps through resets) — which requires **two
  GAE passes** combined at the advantage level (`2·A_E + 1·A_I`), each head regressing its
  own return. Surgery list: second `ValueHeadBlock` through `ComposedPolicy` (currently
  hard-caches one value head), `value_int` in predict path + buffer specs +
  `terminal_value_int` bootstrap from the collector, a second `ValueLoss` registration with
  distinct `produces` keys, value-normalizer per head, and dex-scale IPC for the extra head.
  Isaac wrinkle: the non-episodic bootstrap crosses a reset into the post-reset obs's value
  (the true terminal obs never exists) — same situation as the references' auto-reset envs.
- **RND on the off-policy path — arms left open after the 2026-09-05 screen** (4096 envs, n=3 per arm, tail-10% reward at 32.8M env steps):
  SAC+RND on ant is the one positive result (+751 ± 143 at weight 10, shipped as
  `configs/ant/dex_rl_sac_rnd_cfg.yaml`; the optimum was the largest weight screened, so a
  higher-weight arm is open). Null, so not shipped as configs: TD3+RND on ant at weights 1 and
  10; SAC+RND on the FF shadow hand at 0.1 and 1; TD3+RND on the FF shadow hand at 0.1 and 1
  (null to negative). Also open: the recurrent shadow configs, and a reward-free Isaac run
  (`normalization.reward` at `scale: 0.0`).
- **RND weight schedule** — constant in phase 1 (Schwarke needed none; decay comes from the
  predictor learning). rsl_rl ships constant/step/linear schedules on the weight; add only
  when a task shows non-vanishing curiosity distorting the converged policy.
- **RND under dex-scale, tier-3 curiosity keys** — learner-side RND needs zero dex-scale
  changes for policy-obs/critic_obs curiosity (its data plane already ships raw rewards +
  `terminal_<key>` boundary obs). For a *dedicated* env obs key consumed by nobody but the
  exploration module, verify the rollout worker ships it through shared memory.

- **An `OnPolicyAlgorithm` intermediate for PPO and DAgger** — `_policy_epochs`, `_critic_epochs`, `_policy_step`, the statistics steps and the four hooks sit on the shared `Algorithm` base although `OffPolicy` never touches them, and they require attributes the base does not declare (`policy_opt_step`, `value_normalizer`, `lr_scheduler.schedule_type`, `_flat_view`, `_rnn_initials`, `seq_length`, the critic's `minibatch_plan` / `gather_minibatch` / `prepare` / `advance_obs_stats` / `finish_update`). An intermediate base for PPO and DAgger would own the schedule and critic, together with `_refuse_shorter_last_minibatch`, `_refuse_a_freeze_schedule_under_a_recording` and the bind's on-policy `policy_opt_step` check.

- **DAgger critic loss never logged — completed.** `Critic.update` is gone: `Algorithm._critic_epochs` runs the critic's optimizer step for PPO and DAgger alike and `critic_loss` reaches the metrics through the accumulator (`tests/test_ppo_cuda_graph.py::test_dagger_records_its_update` pins it for DAgger).

- **DAgger `BoundsLoss(action_head=head)` TypeError** (`dagger/algo.py:376`) — `Loss.__init__` has no `**kw`; the `action_head=head` kwarg propagates through `BoundsLoss.__init__(**kw)` → `Loss.__init__(action_head=...)` → `TypeError`. Latent until `actor_coef > 0 AND bounds_loss_coef > 0`. Fix: remove `action_head=head`. Pre-existing on develop.

- **DAgger batch views — completed.** PPO and DAgger use the acquired `Batch.flat`
  / `Batch.windows` views. The old buffer `get_flat_view` / `get_seq_view` methods
  are removed; new algorithms should use the `Batch` contract.

- ~~**Play script for DAgger student**~~ — done (`play.py --algorithm dagger`)
- ~~**Cleanup train + play scripts**~~ — done (merged into `scripts/train.py --algorithm ppo|dagger`)
- **Debug multi-GPU vision distillation OOM** — 8× torchrun with 192 envs + cameras OOMs on cluster. Each rank creates full Isaac Sim instance. Need to check cluster GPU type (A100 40GB vs 80GB) and NCCL overhead. Single GPU works fine locally on A6000 49GB
- **Teacher central value network** — dex runs teacher CV during rollout (21.7M params). Not critical for pure DAgger (teacher values unused in loss)

### Low Priority

- **The zero-bias passes and the shared block registry** — three sites zero every Linear bias at construction:
  `Policy._zero_biases` (honours `preserve_bias`), `QCritic._build_graph` and `Critic.__init__` (consult no flag).
  A neural-networks block with a value-bearing bias init (`GatedResidualBlock.gate_proj`, bias = `gate_init`)
  loses it at all three, since the `preserve_bias` / `preserve_weight` opt-out is dex-rl's contract only. Latent
  (no dex-rl graph uses the block). `weight_init: orthogonal` refuses the zero-weight case loudly; the bias passes
  do not. The fix is upstream — state the contract in neural-networks and flag the layer there — then have the
  two critic sites honour `preserve_bias` like the policy's.
- **Diffusion policy action head** — iterative denoising action generation (replaces Gaussian sampling)
- **Offline RL algorithms** — IQL, CQL for pre-collected data
- **Collector as method instead of generator** — avoids generator frame memory pinning. Trade-off: caller manages rollout state
- **Per-env augmentation diversity** — left/right images get different background crops (currently same pool, different random samples)
- **Reward-norm reset-ordering ablation** — try the *reset-before* accumulator variant (`G = γ(1−done)G + r`) against the current *reset-after*; see `docs/value_reward_normalization_design.md` §10

## Replay: `terminal_<obs>` bootstrap gather is an unreachable slow path

`_gather_bootstrap`'s `span = n_step` branch and `SlotBuffer.gather_boundary` only run when an
algorithm declares `terminal_<obs>` (`_terminal_bootstrap_declared`); today only PPO folds
`extra_tensor_specs` and no off-policy algorithm declares it, so the branch is dead on the draw
path and, if it ever runs, loops per slot (1.3 ms per 2048 cols on CPU vs 0.012 ms indexing an
`[S, *]` store). Either store boundary fields as `[S, *]` and index with `cols`, or drop the
branch and let `window_mode: trailing` be the way every row anchors.

## Replay: delete the frozen pre-trim index oracle

`tests/_frozen/logical_windows_pretrim.py` holds `LogicalWindowIndex` before the per-anchor
draw trims, kept only so `tests/test_logical_draw_parity*.py` can check the trimmed draws
bit-for-bit. It imports the live `SlotTable` / `SlotView` / `ReplaySampler`, so every signature
change there has to be mirrored in the copy. Once the trimmed index has shipped in a release,
replace the differential tests with invariant ones (lease lifecycle, anchor coverage,
address-table consistency) and delete the copy.

## Config: give `policy` / `critic` / `q_critic` an owner check

`Algorithm.validate_config_keys` refuses an `algo_cfg` key nothing reads at config load, so a
typo'd override there dies silently-created-then-refused. The graph sections have no such
owner: `policy.grph.encoder.hidden_dims=[8]` builds a `TrainingRunConfig` with a dead
`policy.grph` block and only a printed notice. The graph builder (`dex_rl.models.factory` /
neural_blocks `BlockGraph`) should declare the top-level keys it reads (`graph`, `obs_specs`,
…) and `TrainingRunConfig` should call it the same way; then the notice goes for those sections too
(`OWNER_CHECKED_SECTIONS` in `src/dex_rl/utils/dex_rl_cfg.py`).

## Logical draws: the remaining per-slot passes

The per-draw host cost at shadow_hand_ff fell from 11.8 to 3.4 ms (CUDA payloads, one
thread; ring 0.7) by removing the `searchsorted` remap, the anchor/lease
sorts and the per-slot validation reads (`docs/replay_windows.md`, "Cost of logical
draws"). What is left is not a per-anchor constant but memory latency and op count:
(1) four cold random passes over the 8,388,608-slot columns per draw — lease acquire
and release (`SlotTable.acquire` / `release`) and the `times_trained` /
`transitions_drawn` accounting (`account_draw`) — plus the `versions` gather, about
1.5-2 ms. A block-level lease would remove two of them but changes which candidates
a concurrent draw may pick while another draw's leases are outstanding (dex-scale's
reader keeps leases until CUDA completes; today only the touched slots are excluded,
per block nearly every block would be), so it needs that host's agreement first.
(2) About a hundred small CPU ops in `_CandidatePool.sample`, `_uniform_sample` and
the chain build, 0.5-1 ms, and the reason the path is 2x slower at a 23-thread pool
than at four; the learner caps threads, the standalone bench does not.
(3) The per-round write path, 0.77 ms against the ring's 0.1 (`recycle_oldest`
rescans 2,048 block records per claim; `complete` runs `validate_claim`, a status
`unique` and `record_status` over 4,096 slots). (4) dex-scale's `SharedSlotBuffer`
still resolves anchors by `torch.searchsorted` over `LogicalDraw.device_addresses`,
which now builds its sorted unique table with an extra argsort per draw; indexing
`device_tables` by row, as `SlotBuffer.gather` does, removes both. Re-measure with
`scripts/bench/bench_replay_draw.py` (`--window_mode default|logical|trailing`,
`--backend ring` under a develop checkout for the baseline, `--device cuda` for the
host cost the learner actually pays, `--threads 1|4|0`, `--profile both`).

## Replay: device-resident logical draw (investigation, spike measured)

The logical draw's host cost is per-anchor work on the 8.4M-slot columns (version gather,
address table, lease and accounting passes), ~0.15 µs per anchor above 16k anchors, so one
draw of `gradient_steps × batch_size` anchors is not cheaper on the CPU than per-step draws
(28 → 41 ms per round at 16 steps; the working set leaves cache). A device-resident draw is
flat: an out-of-tree prototype, not shipped in this repository, keeps a private GPU mirror of the block
descriptors and accounting columns, refreshed from the existing journal, and runs ticket
sampling, chain resolution, address table, validation and accounting as device ops:
0.70 ms per draw at 16k anchors (CPU 1.87), 0.77 ms at 900k (CPU 137), GPU-neutral, 128 MB
mirror, 33 parity tests over identical tickets. Break-even ~2–4k anchors. Uniform sampling
and the single-process `SlotBuffer` only.

Productizing it must not change when the learner's mirror syncs or under what lock, and
must add no per-draw device-to-host copy:
- Standalone dex-rl (no concurrent writers): the full device draw, one 16 KB D2H per round
  for the trained counts the victim rule reads (+0.2 ms per round), validation deferred or
  per-draw (`.item()`, free at 16k).
- dex-scale (`SlotManager` under the allocator lock, concurrent writers, per-slot leases):
  a split, not the full device draw. Block-level work stays on the CPU under the lock where
  it is cache-resident — tickets → fragments → anchor slots over the 2048-entry tables, the
  successor chain, the leases — so the touched slots are known without a D2H; only the
  per-slot-column work moves to the device (version gather, the address table the gather
  consumes anyway, accounting scatter-adds), fed by an asynchronous H2D of the anchors.
  Mirror refresh at the same point as today's `_sync`, under the lock; validation kept per
  draw; trained counts published to shared memory before the lock is released so the
  writers' retention never reads a stale value. Win bounded by the per-slot lease passes
  (~1.2 ms per 16k-anchor draw) as long as leases stay per slot.
- Then revisit one draw per update (`iter_nstep_draws`, patch shelved 2026-09-16): a wash on
  the CPU, but with a device draw it turns ant TD3's 116 draws (~160 ms host per update)
  into one.


## dex-scale: qualify external SAPG collection

SAPG currently rejects external collection. Follow-up integration must wire explicit
per-collector coefficient assignments, packed observations and separate raw clipping,
metric aggregation and buffer ownership. Integer IDs must remain int64 in storage.
Do not remove the one-fresh-local-rollout guard to advertise unsupported topology.


## SAPG: qualify 16-rank preemption/restart

Version-3 per-rank RNG state, collective-safe synchronous checkpoint preparation,
strict topology validation and two-rank CPU restoration tests are implemented.
Separately authorized 16-rank interruption/restart qualification remains before
preemptible long-run promotion. Environment physical state is not serialized;
resume continues the learner, not an identical simulator trajectory. Legacy
writer-only distributed checkpoints remain unsupported; warm starts remain new runs.
