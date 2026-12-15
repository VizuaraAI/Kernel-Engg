# What is the repo's and what is ours

Repo: github.com/rohanarun/Auto-research-agent, commit 0230468, read as data. Pins with sha256: policy/REPO_PINS.json. No repo code ran on this Mac. The DMG was not downloaded, the Swift app not built (it needs macOS 14; this Mac is macOS 13).

## Ran as written
- runner/ResearchMethods.py, byte identical (sha256 in REPO_PINS.json), in a Modal CPU container (infra/run_ara.py): snapshots, branch folders, frozen evaluator copy, fork-and-flush selection, RSI-top metric views and portfolio check, cooperative epochs, SHARED_CHECKPOINT.json, PEER-EVIDENCE.json, PEER-REVIEW.json, stall logic, LEADER/SELECTIONS/DASHBOARD/RESULT files.
- Worker policy: ResearchPolicy.md + SharedAgentPolicy.md + SharedContextPolicy.md, verbatim, as the provider's system prompt text (they go in config.json's policy and arguments, as CLI.swift does with --append-system-prompt).
- Plan schema, metric rules, scoring_authority, selection_metrics, fixtures-before-launch: from ResearchMethodsPolicy.md. The coordinator's plan was written by the loop's lead (Opus 5.5) in the role the policy gives the coordinator.

## Replaced, and with what
| Repo's | Here | Why |
|---|---|---|
| Native macOS app, its owned runner launch | m.py modal run --detach infra/run_ara.py | Swift app needs macOS 14 |
| `claude -p` / Codex provider CLI | infra/shim_claude.py on Modal, infra/bridge.py on the Mac, each turn a Sonnet Agent spawned by the lead | claude auth status: loggedIn false; no API key allowed |
| Provider session resume | A fresh Agent on the same branch folder reading RESEARCH_HANDOFF.md and RESEARCH_CHECKPOINT.md | Agent turns cannot resume through a CLI session id; the runner still sees a stable session id |
| Daytona, Agent37 cloud sandboxes | Not used. Branch folders on the Mac, GPU on Modal | House rule |
| Super Experiments queue (app.getsupers.com, starter prompt item 5, README) | Not used, not contacted. Modal H200 through tool/tools/lab.py | House rule; the policy's "approved shared accelerator queue" is mapped to Modal in the wrapper |
| `okc check` per candidate as the frozen evaluator (the built-in project uses official checks) | judge2 merge test + check_entry (the lab's merge rule) as the frozen evaluator; okc check only by the lead at the end | One judge run moves 0.39%: too noisy to rank branches; 40 checks a day |
| External SSD storage rule | LAB/ara_loop | No external volume on this Mac; the runner's darwin mount check does not run on Linux |
| MethodTelemetry.py | Not run. bridge.log and pending/ keep the record | It reads provider stream logs for the app's UI; no UI here |
| Starter prompt muse_bf16_proj.md | Not given to workers: its "jump-start" list is below r18df's level and item 5 advertises a paid service | Kept in policy/ for reference |
| RSI-top and Fork-and-flush papers' selection algorithms | Not claimed; the repo's own adaptation runs | The policy says the same |

## Ours
infra/ (setup_tool, evaluator, eval_mac, shim_claude, bridge, run_ara, next_req, worker_wrap.txt), seed/RESEARCH_BRIEF.md, plan.json and config.json values. tool/ is a byte copy of the lab's harness and problem (exact_sweep3 with its ROOT line changed so results stay in ara_loop) plus last night's lab.py and lab_modal.py. evaluator's JSON schema and receipt path follow the policy; its measures are the lab's.

## Other entrants' material
public_refs/ holds two public kernels and notes as plain text (keell0renz, NathenFernandes; NF's zlib strings expanded with our own ast walk, not their tool, nothing executed). Workers may grep them for design facts only, must write their own code, and must record each fact in PUBLIC_INFLUENCE.md in their branch. No text of those files goes into a candidate.

## Modal route
Launch and stop of the runner go through KL/lecture9/tools/m.py. The harness tools (judge2.py, judge.py, check_entry.py, profile.py) are their own Python entry points that m.py has no subcommand for, so tool/tools/lab.py and eval_mac.py run them with MODAL_PROFILE=rajatdandekar set for the child only, the same thing m.py does. The active profile is never changed.
