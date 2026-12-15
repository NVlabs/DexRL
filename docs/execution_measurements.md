# Execution modes: the measurements behind the rules

The execution section of `docs/design_record.md` states the rules for `algo_cfg.compile_mode` and
`algo_cfg.cuda_graph` (`src/dex_rl/core/step_runner.py`, `src/dex_rl/core/optimizer_step.py`). This
file keeps the numbers and the history those rules came from, so the rules can stay short and a
reader who wants to know *why* can find the measurement. Every number names its hardware; nothing
here is compared across machines.
The original cohort records and run artifacts are not shipped with this repository;
the measurements below are historical observations, not reproducible run bundles.

Development box: an RTX PRO 6000 Blackwell and an RTX 6000 Ada, torch 2.7 (host venv) and the
container runtime (torch 2.11, NCCL 2.28.9). The two-rank rows pair the two GPUs, so
their update times are the Ada's.

## One gradient step, one GPU

- Shadow-hand feed-forward SAC at `batch_size` 16384 (Blackwell, torch 2.7): 11.8 ms eager, 4.9 ms
  recorded + compiled per gradient step (2.4x); the step is then bounded by the 4.1 ms replay draw,
  which stays host-side. Compiling through the backward and the optimizer as well measured neutral
  (3.16 against 3.48 ms, inside the spread), which is why only the forwards compile.
- Per-step graphs cost nothing measurable against one graph of the whole gradient step: replaying a
  one-kernel graph takes 2 µs, and the same eight forward/backward units cut into 1, 2, 4 or 8
  graphs ran within noise of each other. Separate graphs with private pools would sum their
  scratch -- 430 MiB for the three step graphs of a SAC-shaped step against 246 for one graph of the
  whole step -- and the shared pool brings that back to 284 (synthetic SAC-shaped step, batch 8192,
  RTX 6000 Ada, torch 2.7).
- The unclipped host-read step's finiteness read (`bool(torch.isfinite(norm))`) is one host
  synchronization per gradient step, 0.25-0.35 ms, 3-6 % of the eager / compiled ant SAC step
  (Blackwell, torch 2.7): the reason `DeviceDropStep` drops a non-finite gradient on the device
  instead of reading the verdict.
- Recurrent: `configs/shadow_hand_lstm/dex_rl_sac_cfg.yaml` with the earlier two-member critic (two
  independent LSTM-768 critic members; 1787 windows a batch, 4096 envs, Blackwell, torch 2.7):
  20.8 ms a gradient step eager, 18.7 compiled, 17.9 recorded, 15.3 recorded + compiled (1.36x),
  no host synchronization under the recording. The file's critic is now the shared-trunk layout
  (`q_critic.trunk`: one LSTM-768 unrolled once for both heads), measured only end to end so far:
  +10-14 % training fps on one L40S against the two-member critic (October 2026); re-measure the
  four modes before citing this row for the shipped file. Dynamo compiles the stepped LSTM loop
  unrolled over the window, so compile time grows with `seq_length + burn_in`.
- PPO (dextrah teacher config, 4096 envs, seq 16, Blackwell, torch 2.7; measured with an ad-hoc
  harness outside the repo that builds PPO from the shipped YAML through `scripts/train.py`'s
  path, fills one rollout with synthetic rows and times `update()` per arm in a fresh process --
  no in-repo script reproduces it; ms per update): at minibatch 24576 eager 468, compiled 445,
  recorded 458, recorded + compiled 436; at 16384 eager 473, recorded 464, recorded + compiled
  439; bf16 autocast 332 eager / 258 recorded + compiled. The feed-forward shadow-hand PPO update
  is host-bound (31 ms of kernels inside 60 ms of wall, 5926 launches) and the recording with
  compiled forwards takes it to 1.8x with 29 -> 5 host reads per update; the LSTM updates are
  device-bound at 4096 envs (178 ms of kernels inside 190 ms), so the recording has ~12 ms of host
  overhead to remove and the gain is compile's 1.06-1.10x.
- `compile_mode: reduce-overhead` with a fused optimizer and no recording (2026-09-29, found in
  review): the device-side protocol kept the gradients and zeroed them in place across the
  gradient-step boundary, as a recording must, and the second gradient step died on torch 2.7 and
  2.11 alike ("accessing tensor output of CUDAGraphs that has been overwritten": the gradients a
  compiled backward hands over are the tree's replay outputs, dead after the boundary). Whether a
  step keeps its gradients is the mode's word since (`ExecutionMode.keeps_gradients`: a recording
  keeps them, every other mode releases them at `zero_grad`, as develop's eager path did).

## Where a recording's memory goes

Probe: an allocator walk per phase and per recording (every caching-allocator segment split into the
default pool and the graphs' private pool, plus a replay of the allocator's event trace inside each
capture window). Dextrah teacher config (LSTM critic, BPTT over 16 steps), 4096 envs, fp32,
`torch.cuda.memory_reserved` in MiB after three replayed updates; every row of this section is the
Blackwell on torch 2.7 unless it names another device or torch (the two-rank rows pair it with the
Ada, the "CI image" rows are torch 2.11).

- Eager reserves 3912: 1009 live and 2903 of cached scratch that one update allocates transiently
  (the critic's backward: `lstm_cell` gate workspaces ~970, input gates ~770, the encoder's
  concatenations) and that every other phase reuses -- the rollout, the gathers, the statistics.
- A recording moves that transient peak into the graphs' private pool, where nothing else can use
  it (graph memory is exclusive), and the eager phases reserve 600-800 of their own scratch again.
  `torch.cuda.graph` empties the cache before every capture, so the warm-ups' blocks never
  double-book the pool (the probe saw it release 1-2 GB each time).
- What else added up, and was removed (2026-09-27): one static copy of the whole minibatch per
  recorded step (four steps at two signatures held 544; the runner's shared buffers hold 136);
  blocks stranded on a per-recording side stream (~300-500); and under DDP with compiled forwards
  dynamo's DDP graph split, whose subgraphs free the step's saved activations with a stream use
  recorded on them -- the allocator holds such a block until the capture ends -- so the critic graph
  grew 2956 instead of 2140 (817 of held blocks; 108 without the split, the same as without
  compile). Recorded + compiled then reserved 4414 on one GPU (5120 before), +502 over eager, and
  4802 per rank on two (5882 before; eager 3868).
- The shorter last minibatch (2026-09-29): on the bench's dextrah config, whose windows are 16
  steps, `minibatch_size` 24576 over 4096 windows cuts into 1536 + 1536 + 1024, and the 1024-window
  tail was a second input signature -- each of the four steps recorded a second graph, and the
  tail's warm-up ran the critic step's whole BPTT transient while the first graph already held its
  pool. That warm-up is the run's peak reserved memory, what W&B's "max over the run" reports. Same
  device, one probe run each (Blackwell, torch 2.7): peak 5616 at 24576 against 4312 at 16384,
  which divides the batch; steady state 4414 against 3574; the graph pool 2342 against 1728; the
  update 436 against 439 ms. The bind now refuses a batch that does not cut into whole minibatches.
  The CI dextrah teachers, dex-rl's and dex-scale's, window 24 steps: there 24576 rows are 1024
  whole windows, four equal minibatches and no tail, so the p181 teachers never recorded a second
  signature and their max-over-median gap is the recordings' warm-up peak (each step's eager
  warm-up while the graphs recorded before it hold their pools). 16384 rows are 682.67 windows of
  24 there and the bind refused them (cohort p182, 2026-09-29); the capture arms run at the CI's
  24576.
- Levers measured, not adopted: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` saves ~160
  (5818 -> 5660 on the Ada); inductor's `activation_memory_budget` 0.5 makes it worse (pool 2548
  against 2338: recomputation buys nothing inside a graph that keeps its whole transient anyway);
  a critic minibatch of 12288 or 8192 cuts the pool to ~1600 at +8-14 % update time; bf16 autocast
  halves the pool (1690) and speeds the update up 1.7x, at a cost to the math. The CI image's
  torch 2.11 keeps a larger pool for the compiled step than 2.7 (2518 against 2342; capture without
  compile identical on both).
- Real simulator (shadow-hand LSTM PPO smoke config, 4096 envs, 80 updates, torch 2.11 image on
  the Blackwell, device-wide MiB from nvidia-smi): eager 7720; recorded + compiled 8811 after the
  fixes (9241 before); recorded alone 8274. The non-torch share (Kit, Newton, the CUDA context) is
  ~4.7 GiB in every arm. For the device-bound LSTM teachers `cuda_graph` without `compile_mode` is
  the lean arm on both counts.

## DDP

- Warm-ups: 3 die with "operation not permitted when stream is capturing" under DDP; torch's recipe
  asks for at least 11, the recorder takes 12. DDP built on the default stream dies at the recording
  with a legacy-stream error; built on a side stream (`wrap_ddp`) the reducer's collectives record.
- The cudagraph-tree compile modes (`reduce-overhead`, `max-autotune`) under DDP train wrong on
  torch 2.7 and 2.11: rel 1e-2 against eager DDP, 40x the single-process trees' noise (two ranks on
  the development box, Ada + Blackwell). Refused.
- `compile_mode: default` under DDP was refused while the image shipped torch 2.5.1 (its
  DDPOptimizer dropped the critic forward's outputs); it trains right on 2.7 and 2.11 (the two-GPU
  `td3_compile` case, at compile's noise floor with the ranks in lockstep).
- Graph breaks (two ranks, `TORCH_LOGS=graph_breaks`): a step compiled through the DDP wrapper
  breaks at `contextlib.py:105` (the `record_function` context inside
  `DistributedDataParallel.forward`, whose reducer calls `logger.set_runtime_stats_and_log` and
  `prepare_for_forward` are C++ `instancemethod`s dynamo cannot trace) and at
  `distributed.py:1505` (`_inside_ddp_forward`, marked skipped), PPO and TD3 alike, with torch's
  DDP optimizer on or off; PPO shows a third site, its BPTT-state context manager around the
  policy call, inside which dynamo cannot resume. Single-process: zero breaks. With the networks
  compiled inside their wraps (the arrangement a distributed recording takes since 2026-09-29):
  zero breaks, the same pool (2762 / 2780 MiB per rank on the dextrah critic step against 2762 /
  2778 for the step compiled without the split; 3140-3146 with the split), the update 4-5 % faster
  (rank 0 1112-1127 ms against 1164-1184; rank 1 1155-1165 against 1198-1226; the pair is the
  Ada's speed). Single-process the module-only graph costs more pool than the step graph (2780
  against 2342), so single-process keeps compiling the step.
- Every network compiled, targets included (2026-09-29, at the owner's ask): a distributed recording used to
  compile only the modules a step trains and leave the target copies eager. Two ranks (Ada + Blackwell,
  torch 2.7), recurrent TD3 at the mode with twin LSTM critics and their targets, recorded + compiled:
  at 2048 windows of 8 and 512-unit LSTMs, 41.0 / 41.1 ms per update and a 1054 MiB pool with the targets
  compiled against 41.2 / 41.2 ms and 1060 MiB eager; at 512 windows and 256 units 6.4 / 6.6 against
  6.5 / 6.8 ms, 154 MiB either way; reserved memory 1458 / 1476 against 1374 / 1362 MiB per rank; the first
  update 20.8 s against 17.9 s with cold inductor caches (the targets' unrolled loops compile too). The
  fusion a forward-only target pass can gain is below this bench's noise; every network `networks()`
  names compiles now because the rule is the simpler one, and a target never recompiles (Polyak writes it
  in place).
- Cross-rank drift: while the shared trunk sat inside the policy's reducer, the actors drifted
  ~1e-8 across ranks under DDP's static graph (two ranks on the development box, Ada + Blackwell,
  torch 2.7); with the trunk out of the reducer (`ignored_parameters`) the detached trunk records
  bitwise equal to eager with the ranks identical.
- Shutdown: the recorded 4-GPU dextrah teacher hung every rank in `destroy_process_group`
  (2026-09-27, L40S nodes, the CI image's torch 2.11 / NCCL 2.28.9;
  rank 0 needed SIGKILL, the others' NCCL watchdog aborted after 480 s) while its eager twin tore
  down cleanly; a two-GPU ant run on the development box reproduced it. Torn down under in-flight device work
  -- the last replay's collective, the graphs' own destruction -- the communicator hangs;
  synchronizing the device first is the fix, now in `Recorded.retire` (and in
  `DistributedContext.close()` for dex-rl's loop).
- NCCL ordering: on the CI image (torch 2.11 / NCCL 2.28.9) the captured all-reduce orders the
  feed-forward PPO case's reduction differently from the eager one -- one float ULP (rel 5e-8);
  bitwise on the host's torch 2.7.

## Refusals lifted, and when

- Recurrent runs under `compile_mode` and `cuda_graph` (2026-09-22; refused before as unmeasured):
  pinned bitwise for stored and zero actor seeding, zero and stored critic seeding, burn-in 4 and 0.
- The detached shared trunk under DDP with `cuda_graph` (2026-09-22): the unused-parameter search's
  host-side used-map kept it from recording until the trunk left the reducer.
- A sampling actor under compile + recording (Dynamo called `current_seed` during capture on torch
  2.5.1): runs on the pinned torch and is tested.
- `compile_mode` under DDP (torch 2.5.1's DDPOptimizer, above).

## Seeds and comparability

A recorded run is not seed-comparable to an eager one over a sequence of updates: the graph
registers the generator and a replay advances the philox offset on its own schedule, so from the
second update the two draw different batches from the ring. Equivalence is tested on TD3 at the mode
with the seed pinned per update and an eager-vs-eager control first, the eager twin's optimizers
given a tensor lr too (the fused Adam kernel reads a float32 tensor lr where it reads a Python float
as a double: one ULP of step size). C51's `scatter_add_` projection is run-to-run nondeterministic at
rel 2e-5, so a distributional critic is compared at that floor.
