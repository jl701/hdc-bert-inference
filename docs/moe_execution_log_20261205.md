# Fixed-budget MoE execution record

The user approved the proposal on 2026-12-05. Work is limited to the agreed first
round: correctness, preparation, D1/N1/A pilots, gated single-seed training and
bounded inference evaluation. The total GPU-job wall-time cap is 21,600 seconds.
No CV, historical weights, historical results, or original worktree edits.

Implementation choices fixed before substantive runs:

- Dense checkpoint, split indices and data hashes follow the approved proposal.
- The initial calibration implementation handles E=2/k=1 only. Other variants
  remain conditional, not silently included in this run.
- Router calibration uses teacher-hidden inputs, expert-output reconstruction
  targets and task-independent cross entropy, with at most 200 steps per layer.
- Train teacher logits use BF16 compute and FP32 storage; validation teacher
  logits use FP32 compute/storage. Calibration tensors are stored as FP16 arrays
  and converted to FP32 for calibration, bounding host memory.
- All 6,000 validation examples are evaluated after each pilot epoch (rather
  than only the 1,500 diagnostic subset). The 1,500 subset is used for the
  initial router-only diagnostic. Test data is not exposed to training loaders.
- Formal training restarts from the prepared common initialization, not the
  pilot checkpoint. All three candidates receive the same optimizer-step cap.
- Budget accounting conservatively charges the full elapsed GPU job, including
  its data movement, CPU calibration and checkpoint I/O. No job overlaps another.
- The ordinary inference path does not compute training losses or utilisation
  statistics. Timing backends must share the same weights, precision and routes.

Live local records are stored under `outputs/moe_agnews_20261205/`. These contain
the immutable source manifest, calibrated initializations, progress, budget and
checkpoint state. They are excluded from Git. Results will be summarized here
after the authorized stages finish or a preregistered stopping condition occurs.

Update, 2026-12-06: preparation, smoke and all three pilots completed. Full
validation accuracies were D0 95.00%, D1 95.10%, N1 94.70%, A 94.83%. MoE passed
the predefined pilot promotion gate. Real all-expert reconstruction had maximum
absolute logit error 1.90735e-6 and identical predictions on 32 examples.

Formal training was interrupted twice by the host's automatic approval review:
an unverified external telemetry connection was rejected. The second attempt
disabled HF telemetry/offline access and installed a Python socket audit guard;
review still rejected external telemetry. No further GPU retry was made. No
formal epoch completed, and no test split or inference performance was used.
The source/endpoint/payload was not supplied by review and remains unverified.

Both terminated process IDs were checked absent. Interruption markers were
archived, conservative elapsed time charged, and execution_blocked.json written.
The offline runner refuses GPU phases while that marker exists. CPU tests and
pilot evidence recomputation remain available. Total budget charged: 948.7654 s.

The final 19 CPU checks passed. New benchmark code covers validation screening,
same-route correctness, shape FLOPs, paired confirmation, raw latency CSVs and
fail-closed H2 decisions; its full GPU workflow has not yet run. Detailed results,
limitations and recovery conditions are in
[moe_pilot_results_20261206.md](moe_pilot_results_20261206.md) and its JSON sibling.

Follow-up investigation, 2026-12-06: the user approved continuing the unchanged
formal experiment and conditional E4 pilots within the remaining budget, while
explicitly withholding approval for unknown outbound data. Targeted local
inspection and a CPU-only import probe found no active HF telemetry thread and
no imported W&B/Sentry/OpenTelemetry/gRPC/Xet module on that path. The actual
denied endpoint/payload/component remains unknown. Both failures had occurred
in Dense D1, using the same training loop as the completed pilot.

The venv launcher actually executes the Miniconda python.exe native image.
The current managed host is non-administrator and both CIM/NetSecurity and COM
firewall inspection fail with permission errors. No further GPU job was started,
no firewall/proxy/sandbox setting changed, and the remaining GPU budget remains
20,651.2346 seconds.

A local-operator route is prepared in benchmarks/local_moe.py: exact executable
outbound block rules installed by an administrator, all addressed non-loopback
interfaces disconnected, ordinary-user ML execution, immutable asset/source
verification, and the same experiment budget. It does not delete the pause marker
or authorize an endpoint. Eight new CPU isolation checks passed; original model
tests/pilots were not repeated. Actual administrator installation and the local
disconnected GPU path still require operator execution. See
[moe_environment_investigation_20261206.md](moe_environment_investigation_20261206.md)
and [moe_local_offline_run_20261206.md](moe_local_offline_run_20261206.md).

Further follow-up, 2026-12-06: after the user explicitly requested computer
operation, an elevation request was submitted solely to run the existing
`benchmarks.local_moe install-firewall` action. The proposed operation would
install the project's four outbound block rules, without running ML or changing
host connectivity. The command was rejected before execution because this
session has `sandbox_approval: false` and `request_permissions: false`.
Consequently no Windows UAC prompt or firewall installation was initiated. This
is a managed-session permission restriction, distinct from Windows administrator
membership and from the earlier telemetry rejection. No UI or alternate tool
was used to execute the rejected action.

Read-only discovery of the Windows Firewall, Sysmon and Security event logs was
also denied (`Attempted to perform an unauthorized operation`). The two known
FlClash configuration directories contained no top-level connection log; their
configuration/database contents were not read. These observations do not
identify the denied training connection or establish that no connection occurred.
There was no additional training, model test or pilot, no network/security
configuration mutation, and no additional GPU budget charge. The user has already
authorized local work; what remains unavailable is the execution permission
needed to establish and verify stronger system isolation. The documented local
offline route remains an unexecuted fallback, not evidence of a successful fix.

Administrator setup correction, 2026-12-06: the user ran the installer from an
elevated Windows PowerShell and supplied a traceback showing argument binding
failure for `New-NetFirewallRule -Name`. This was a helper defect. On the actual
Windows PowerShell 5.1.26100.9818 runtime, `@($json | ConvertFrom-Json)` produced
one nested Object[] holding all four rules, so `$s.name` was an Object[] instead
of one string. A read-only reproduction confirmed the types and counts.

Changed parsing to direct `ConvertFrom-Json -InputObject` assignment and added
four-rule/scalar-field checks before loading NetSecurity. A new regression test
first reproduced the exact reported parameter error, then passed with the fix.
Three integration tests run the actual helper script in Windows PowerShell with
in-memory cmdlet replacements, covering individual creation, preservation of
existing rules, and rejection of malformed input before NetSecurity access.
Together with the eight isolation tests, all 11 passed (1.247 seconds). The tests
do not install rules, inspect live policy, initiate network traffic or import ML.
Live administrator installation still requires the user's existing terminal.
No training source, experiment configuration, isolation requirement or GPU budget
was changed; no additional GPU job or pilot was run.

Administrator installation succeeded, 2026-12-06 at 14:41:37 Asia/Shanghai.
The user's receipt `manual_isolation/20261206T064137368124Z_installed.json`
was read and validated: all three firewall profiles were enabled and accepted
local rules; all four exact Python program rules were effective outbound Block
rules for all profiles, addresses, ports, protocols and interfaces at installation.
This establishes successful installation, not complete process network isolation.

Live NetSecurity reads from the managed session still fail with CIM access
denial. The alternative read-only netsh query did not expose an advfirewall
context in this session. A local-only probe then connected the protected Python
process to a temporary listener on 127.0.0.1. No DNS, external endpoint or
application payload was used (zero application bytes sent). The result is saved
as `manual_isolation/20261206T064438121628Z_loopback_probe.json`. This demonstrates
that loopback remains available; it does not show that any telemetry used a
proxy, identify the original rejected endpoint, or demonstrate a data disclosure.
FlClash, Wi-Fi and the WSL virtual interface still have active IP addresses.

The existing fully disconnected startup condition therefore remains unmet and
has not been relaxed merely to resume training. No third GPU retry was made.
The CPU-only preflight passed again: all nine local assets were present, pinned
hashes and frozen training identity/configuration matched, and 20,651.2346 GPU
seconds remained. The existing `local_moe all` fallback can sequence formal
training and quality-gated benchmarking when its actual isolation conditions are
met; it has not run. Whole-host disconnection would interrupt this chat and other
network use, so it was not performed during this status check.

Process-scoped alternative prepared, 2026-12-06 (Asia/Shanghai): requiring the
whole computer to disconnect was an overly conservative fallback, not a model
requirement. A successful local loopback connection does not demonstrate external
disclosure. The four installed rules also include shared Miniconda executables
and may affect unrelated Python projects. They have not yet been removed.

Read-only checks found Codex-managed HTTP/SOCKS proxy variables. They were left
unchanged, as were the managed approval and sandbox settings. Available logs did
not identify the original denied endpoint, process or payload. This investigation
does not establish the source of telemetry or prove absence of communications.

Added a dedicated, byte-identical local Python runtime with explicit package/DLL
paths and no site-startup execution. A new helper uses Windows' built-in WFP API
to install two persistent connection-block filters, scoped only to that exact
native executable (IPv4 and IPv6, including loopback). The installer verifies
actual native TCP/UDP access denial on temporary same-process local listeners
before retiring the project's four shared-Python rules. It preserves existing
rules on a failed probe and never launches training. The filter transaction is
atomic and verifies ownership before modifying any existing object.

Eleven new CPU safety tests passed; the native app-identity API matched the fixed
executable. Its installation-before baseline allowed all four local connections,
as expected. The dedicated runtime successfully imported the existing training
module and torch 2.10.0+cu128 / transformers 4.57.6 / huggingface_hub 0.36.0.
CUDA was not initialized; no weights or datasets were loaded. The unchanged
approved-source/asset preflight passed with nine local assets and 20,651.2346 GPU
seconds remaining. Model tests and pilot training were not repeated.

Live WFP installation and verification remain pending an administrator terminal;
the managed session cannot elevate. No actual WFP filters were created by the
agent. The new scripts currently expose setup/CPU diagnostics only, and the
existing GPU pause marker and runner are unchanged. Even after installation,
ordinary-user native enforcement checks and a guarded runner are required before
one materially safer resume attempt through the existing approval mechanism.
If approval still rejects the operation, stop and report the remaining blocker.
See [moe_process_isolation_20261206.md](moe_process_isolation_20261206.md) for the
single administrator setup command, exact scope, evidence and rollback action.

Administrator follow-up, 2026-12-06: the user supplied a screenshot showing an
initial module lookup failure from System32, followed by a project-directory
installation reaching post-commit sublayer validation and failing with
`Project WFP sublayer ownership mismatch`. The initial error is a working-directory
issue. The latter error did not include the differing fields, so its exact native
value cannot be recovered from the screenshot. No install-success receipt was
written; old shared-Python rules were not retired and training did not start.

Microsoft's provider-installation example documents BFE's closest-available
sublayer weight allocation. The helper incorrectly treated the requested 65535
priority as an immutable identity field. Corrected this documented validation
defect while retaining exact key/name/path/flags/provider checks and all filter
application/action checks. Added field-by-field mismatch diagnostics saved to a
local failure receipt. No native structure fields were changed: official SDK and
documentation both confirm that the sublayer flags member is UINT32.

Native local-only observations after the user's installation: TCP connect was
denied with 10013 for both address families. UDP send returned 0 and the listener
received no datagram within 0.3 seconds. Microsoft documents that send success
does not imply delivery. These observations do not establish the complete
isolation required for resuming training. Rather than count a timeout as proof,
the updated installer adds exact-application resource-assignment blocks for both
families, retaining the existing connect filters. The updated probe requires eight
actual native bind denials (TCP/UDP, IPv4/IPv6, loopback/wildcard), with no packets
sent. The pre-update bind baseline was allowed and was saved in
`manual_isolation/20261206T103008659345Z_native_bind_before_update.json`.

Added the absolute-file entry `moe_network_setup.py`, removing the need for the
operator to change directories. Seventeen focused CPU tests passed, including
launching its help from System32, BFE-assigned priorities, strict ownership,
preservation of existing connect filters, addition of bind filters only, failed
proof handling, and local diagnostic persistence. No model/pilot test or training
was repeated. The new bind filters still require administrator installation and
real enforcement verification; none was installed by the agent. The original
pause marker, training sources/configuration and GPU budget remain unchanged.

Process isolation established, 2026-12-06 18:33 Asia/Shanghai: the administrator
installation returned installed=true and native_probe_passed=true. Receipt
`20261206T103336954974Z_process_block_ready.json` contains all four exact-application
connect/resource-assignment filters and eight native 10013 bind denials. Its
sublayer weight is 65534, confirming BFE's adjusted priority on this computer.
Cleanup receipt `20261206T103345079462Z_shared_python_rules_removed.json` records
removal of the four shared-Python rules. Read-only registry checks independently
confirmed that all four exact old rule names are absent.

Ordinary-user verification also passed with the same dedicated native executable,
eight actual OS access denials before Python audit-hook installation, current
binary/asset/source hashes, unchanged package versions, a recent installation
receipt and 20,651.2346 GPU seconds available. Proof is saved as
`manual_isolation/20261206T103720130540Z_process_isolation_verified.json`.

Added a guarded startup path for the unchanged formal selected-training phase
and quality-gated benchmark phases. It rejects administrator/shared-Python
execution, changed config/arguments, stale or revoked receipts, incomplete or
foreign filters, and missing actual native denial. It then installs the existing
offline/telemetry flags and Python socket hook before ML imports. The historical
pause marker remains intact and still blocks unprotected entry. Ten focused CPU
startup-boundary tests passed. This materially stronger process isolation permits
one guarded resume attempt through the original managed approval mechanism; it
does not disable approval or authorize unknown external communications.

The guarded resume was rejected by automatic review before any new formal
progress/checkpoint or GPU job marker was observed. This rejection identified
the HTTPS destination `dc.services.visualstudio.com` for the first time. No
further training attempt followed. The original Python isolation remains valid.

Targeted inspection found that the execution shell is bundled PowerShell 7.6.9,
with no telemetry opt-out. Its public CanSendTelemetry property is True, and its
existing Application Insights 2.23.0.29 client targets the exact same host at
`https://dc.services.visualstudio.com/v2/track`. This strongly implicates shell
telemetry outside the Python process; the rejected request PID/payload are still
unavailable and attribution of every past incident remains unproven.

Microsoft's documented remedy is POWERSHELL_TELEMETRY_OPTOUT=1 before PowerShell
startup. Setting this User environment variable was denied by the managed
registry permissions; a read-back confirmed no change. No alternate shell/tool
was used to run the rejected training. Added a launcher opt-out prerequisite,
and recorded the remaining local-user configuration and possible runtime restart
step in [moe_powershell_telemetry_20261206.md](moe_powershell_telemetry_20261206.md).
The frozen experiments, checkpoints, proxy, approval settings, and GPU ledger
are unchanged. Formal work remains blocked pending actual launcher opt-out.

### 2026-12-06 20:54 Asia/Shanghai: verified recovery

After the user set Microsoft's official User environment opt-out and restarted
the local connection, a fresh managed PowerShell reported UserOptOut=1,
ProcessOptOut=1 and CanSendTelemetry=False. The historical pause marker and
original approval mechanism remain intact. A fresh ordinary-user verification
of the dedicated Python image, all eight native access denials, pinned local
assets and budget passed. Evidence is in
`manual_isolation/20261206T125240918158Z_process_isolation_verified.json` and
`manual_isolation/20261206T1253073982542Z_launcher_telemetry_disabled.json`.

One resume through the same managed execution tool successfully reached the
formal training loop at 20:54. D1 started with 114,000 examples, three epochs,
108,894,724 total parameters and 28,346,884 trainable parameters. Initialization,
training source hashes, data, selection rule and configuration are unchanged.
The initial remaining budget was 20,651.2346 seconds. This observation establishes
successful recovery for this invocation, not retrospective payload attribution.

The append-only process transcript is
`formal_process_20261206_attempt2.log`. Local `nvidia-smi` samples every ten
seconds are recorded separately in `formal_resource_20261206_attempt2.csv`.
These samples describe whole-device memory/power/utilisation, including other
desktop workloads; they are not allocator peak memory or pure CUDA kernel time.

### 2026-12-06 21:50 Asia/Shanghai: formal training completed

All three variants completed three epochs of 3,563 updates (10,689 updates per
model), with unchanged training sources/configuration and no test-set use.

| Variant | Selected epoch | Validation correct / 6,000 | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- |
| D1 | 2 | 5,703 | 95.0500% | 95.0499% |
| N1 | 1 | 5,700 | 95.0000% | 94.9991% |
| A | 2 | 5,709 | 95.1500% | 95.1462% |

No persistent expert starvation was detected. The frozen quality gate passed.
The formal job charged 3,359.7302 seconds; cumulative charged time, including
earlier interrupted attempts, is 4,308.4956 seconds. Remaining budget was
17,291.5044 seconds before inference screening. The resource watcher finished
before any inference job began. Best weights, epoch resumes, histories and
selected-validation logits are saved separately for each variant.

The first complete training report and plots are preserved in
`outputs/moe_agnews_20261205/reports/formal_20261206/`. The small selected-result
JSON is also copied to `docs/moe_formal_results_20261206.json` for versioned
evidence. Further inference work uses the selected weights and the same original
approval/network boundaries. No previously completed model correctness test or
pilot training was repeated.

## 2026-12-07: inference stage completed (Asia/Shanghai)

The final stage completed 126 screening cells, 60 fresh confirmation cells,
21 sensitivity cells, 21 diagnostic records, 45 CUDA Graph comparison cells
and 18 exploratory bulk cells. The interrupted 44-cell confirmation attempt
was archived intact and excluded after the user confirmed a competing GPU
project; its wall time remained charged. No trained checkpoint was replaced.

The original H2 gate failed. At batch 32, five-round mean P50 was 35.501 ms
for D1, 30.376 ms for N1 and 37.049 ms for A/Packed Top-1. With stronger Graph
baselines it was 34.893 / 29.641 / 36.827 ms. Batch 64/128 exploratory MoE
throughput gains over Dense Graph were 4.66% / 4.50%, below the 5% target.
No E4 training or HDC fusion was started; the final report explains the next
backend and granularity experiments and the remaining uncertainty.

All Graph qualifications passed bitwise logits/prediction equivalence. Native
PyTorch grouped calls exhibited individual-mm fallback on this device. CUPTI
returned INVALID_DEVICE, so kernel device timing and runtime synchronization
counts are recorded as unavailable; CPU events and synchronized wall timing
remain available. No security setting was changed to enable profiling.

Total charged job wall time was 12,763.999961 seconds, leaving 8,836.000039
seconds of the original six-hour allowance. All GPU jobs and the native
monitor exited; no active job marker remained. Telemetry opt-out and dedicated
Python isolation were retained. The second transport reconnection did not
restart or duplicate the sensitivity job.

The primary source snapshot is `4b1bbc3`; Graph entry and checks were enabled
after the main matrix in `c8eca6b`. Final tables, CSV summaries, figures and
compact evidence are versioned in `docs/moe_results_20261206/`; the original
generated copy remains in `outputs/moe_agnews_20261205/reports/final_20261206/`.
See [the complete report](moe_formal_inference_results_20261206.md).
