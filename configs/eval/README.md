# Evaluation configurations (as run)

This directory holds the configurations behind every controlled evaluation result reported for the zero-weight-training system. Every value has one of three statuses:

| Status | Meaning | Covers |
|---|---|---|
| Recorded | Written by the run itself | Offline per-item `config_meta`: mode, protocol, mid style, first segment, pacing switches, $T_F/T_A$, seed, system-prompt mode, and the reasoning and final caps of the TWS and No-Think rows. FDB v3.0 provider manifests ($N_{\text{first}}/C_{\text{first}} = 240/240$) and fairness manifests (checkpoint fingerprints, runner and launcher hashes) |
| Reconstructed | Rebuilt from the runner code, the launch script and the config files as they stood when the job ran, then checked against the run outputs where possible | Every inheritance-free deploy file (chain plus overlay). The live brain files, including the 256-token final cap. The offline TWS fields the item metadata does not store (fork gates, pacing, segment guards other than `first_min_segment_tokens`). The offline Native-Think cap of 8,704, inferred from items that stop at exactly 8,704 completion tokens. All FDB v3.0 files, built by the runner whose SHA-256 matches the recorded one. `servers/*.args` |
| Unverified | Not confirmed by the saved artifacts | The items under "Not verifiable from the saved artifacts" below |

The files under `configs/pipeline/` are product defaults: their brain YAMLs differ from the evaluated settings in pacing, caps, thinking mode, decoding and brevity relaxation, so they do not reproduce the paper tables on their own.

All files except `servers/*.args` were generated from the evaluation runners; the server argument files were written by hand from the launch scripts. Deploy files are inheritance-free: the 15-file chain under `deploy_v28_tws_zero_train.yaml` and the runner overlay are merged into one file. Loading such a file with `alicization.config.load_pipeline_config` gives the same effective config as the original chain plus overlay. A key-by-key check of all six deploy files found zero differing keys. Ports and local paths appear as `${VAR:-default}` placeholders. `AUX_LLM_PORT` points the controller-side helpers at the family's own model server.

## Layout

| Path | Experiment | Contents |
|---|---|---|
| `live_fdb_v1/deploy_{rt1,q38}.yaml` | Live Full-Duplex-Bench v1.0/v1.5, locked tables (the 13 local runs, incl. -120 variants and the Q38 no-MTP controls; the Sophon row is an external system) | Controller, turn-taking, overlap, addressee, sampling |
| `live_fdb_v1/brains/{rt1,q38}_{native,tf240,tf120,sf240,sf120}.yaml` | same | Brain workers. The Q38 no-MTP controls use the same brains; only `servers/q38_live.args` differs |
| `p5_controls/deploy_{rt1,q38}.yaml`, `p5_controls/brains/*` | Live No-Think, Think+Filler, Native-Think rerun | Same overlay plus two control brains |
| `offline_suite_v2/{rt1,q38,ming}_{no_think,native,tf240,tf120,sf240,sf120}.json` | Offline BBA / AudioMC / VoiceBench / MMAR / Speech-IFEval / Spoken-MQA rows | Full `TwsConfig`, request caps, sampling, system prompt |
| `p2_serial/{rt1,q38,ming}_{native,tf240,serial_240,serial_512,serial_1024}.json` | Serial-budget frontier and its same-job baselines | same |
| `fdb_v3/deploy_{rt1,q38}.yaml`, `fdb_v3/brains/*` | Full-Duplex-Bench v3.0 tool calling | Official benchmark prompt, client tools only |
| `servers/*.args` | all | vLLM / vLLM-Omni / ASR / TTS launch arguments |
| `MANIFEST.sha256` | all | Hashes of the ONNX assets, voice reference, persona card and every file here |

In the paper, Serial-Think corresponds to the legacy native mode files (`*_native.*`) across both cascaded and native-audio backbones.

The Speech-IFEval and Spoken-MQA rows and the offline scheduling ablations (modes such as `ablate_pure_noboundary_240_80`, `ablate_no_watermark_240` and `dual_240_userturn`) use the same per-family settings as the `offline_suite_v2/` JSON files. That includes the 8,704-token Native-Think cap. Each ablation changes only the scheduling switch its mode name refers to (`pacing_mode`, `fixed_stride_tokens`, `disable_boundary_align`, `disable_watermark` or `mid_style: user_turn`), as set in `build_v2_tws_config`.

## Where each table value lives

| Paper parameter | File : key |
|---|---|
| $N_{\text{first}}/C_{\text{first}}$ | brains `tws.first_think_tokens` / `tws.think_first_tokens`; offline JSON `tws_config.*` |
| $N_{\text{pace}}/C_{\text{pace}}$ | `tws.pace_tokens` / `tws.pace_max_tokens` |
| Reasoning cap / final cap | `tws.max_think_tokens` / `tws.max_continuation_tokens`; offline JSON `request` |
| Segment guards | `tws.first_min_segment_tokens`, `min_segment_tokens`, `max_segment_tokens`, `emit_min_chars`, `comma_min_chars` |
| Speak-First opener | `tws.opener_max_tokens`, `tws.opener_grace_tokens` |
| $T_F/T_A$ | `tws.f_temperature` / `tws.a_temperature`; controller `controller.sampling` |
| top-p, seed | `controller.sampling` (live), offline JSON `sampling` |
| Thinking mode, brevity relaxation, content gate | `tws.think_mode`, `tws.relax_brevity_prompt`, `tws.content_gate` |
| Smart Turn thresholds | deploy `endpoint.*` |
| Pause floor | deploy `controller.pause_policy.*` |
| Speaker / addressee gate | deploy `controller.addressee.*` |
| Zero-training switches | deploy `zero_train`, `controller.incomplete_model`, `controller.turn_vote`, `controller.overlap_judge.model`, `style_director`, `tts.base_only` |
| Checkpoint precision, MTP | `servers/*.args` |
| "Harness only" rows (Native-Think) | the `*_native` brain files with the same deploy file. The paper's "harness" is the modular duplex frontend. The deploy key `controller.harness` is a different component, the auxiliary tool and memory harness: `enabled: false` in `live_fdb_v1/` and `p5_controls/`, and on in `fdb_v3/` only for the benchmark's client tools |

## As-run values that differ from earlier descriptions

Earlier drafts and the product docs gave other values for the items below. The values here are what ran.

1. Live FDB v1.0/v1.5 Think-First and Speak-First brains ran with `max_continuation_tokens: 256` (earlier drafts said 512).
2. The locked offline Native-Think rows ran with a single-request cap of 8,192 + 512 = 8,704 tokens (earlier drafts said 12,288). The serial-budget (P2) same-job Native baselines ran with 12,288.
3. FDB v3.0 Think-First-240 and Speak-First-240 use $N_{\text{first}}/C_{\text{first}} = 240/240$ (earlier drafts said 240/320). The FDB v3.0 Native arm is the TWS engine with forks disabled (999999/999999).
4. FDB v3.0 Realtime1-Mini runs $T_F = T_A = 0.6$ (earlier drafts said 0.6/0.3).
5. Tool-write gating was not active in any reported evaluation. FDB v3.0 sets `controller.tools.wait_release: off`. The live v1/v1.5 profile resolves to `all`, but the harness is disabled there and no tools are offered.

## Components that are on in the live v1/v1.5 profile

- `controller.overlap2` is enabled. On Q38 its second look asks the same Qwen3.8 server for a 1-token few-shot verdict, with logprobs. On Realtime1-Mini there is no overlap ASR, so the text second look gets no transcript and never sends a request; absorbed fragments go through the raw-audio addressee gate instead.
- `controller.turn_model.voxturn` is configured, but no VoxTurn worker was started. Every turn judgement fell back to Smart Turn v3.2. `controller.pause_policy.dual_key.model: voxturn` is idle for the same reason.
- `controller.resume` is enabled and `controller.empty_gen_retries` is 1.
- The system prompt comes from the `alice` persona card (`configs/personas/alice.yaml`) with no memory, because memory belongs to the harness and the harness is disabled. FDB v3.0 uses the official benchmark prompt instead. An anonymized release should rename the persona in a copy, not here, so these files stay as run.

## Not verifiable from the saved artifacts

- Brain `sampling_keys` in the locked live jobs. The files here restrict them to `[temperature, top_p, seed]`, as the current runner does. The chain's `controller.sampling` also contains `repetition_penalty: 1.05` and `no_repeat_ngram_size: 4`. Without the restriction, the repetition penalty would reach the model.
- Realtime1-Mini `top_k`. Requests never send it. The vLLM-Omni deploy file sets a server default of 30 and the checkpoint's `generation_config.json` says 20. The logs do not show which one applied.
- "Zero truncation at 256" for the live runs. It comes from an earlier scan and was not re-run.
- Offline `first_min_segment_tokens: 4`. The locked item metadata did not record it. It is the runner default, and the first-clause length distribution jumps at 4 tokens.

## Code provenance

The locked live and offline runs predate the public commits. The closest commit is `d40ebec`. The P2 and P5 runs used `f656e87` plus a patch to six source files that was committed later, in the commit that added this directory. The evaluation runners themselves are not part of this repository.

## A stricter profile for new experiments

Keep the files above unchanged to reproduce the locked numbers. Turning `overlap2` off, for example, changes the results. For new experiments, set `controller.turn_model: null` and `controller.pause_policy.dual_key.model: null`, either disable `controller.overlap2` or report it, keep the brain `sampling_keys` explicit, and set `controller.tools.wait_release` explicitly for each experiment.
