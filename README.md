# OpenFrogNano-Hermes

OpenFrogNano-Hermes runs coding-agent episodes for [OpenFrogNano-RL](https://github.com/Tiiny-AI/OpenFrogNano-RL) and [OpenFrogNano-TaskPilot](https://github.com/Tiiny-AI/OpenFrogNano-TaskPilot). A caller supplies a task and an OpenAI-compatible model endpoint. Hermes runs the model/tool loop against the task's Docker workspace and returns the conversation, termination reason, tool statistics and requested patch export. TaskPilot or the benchmark scorer grades the result.

The training and solver paths use the XML tool runner. The task authoring path also supports native OpenAI tool calls, the Responses API, optional context compression and TaskPilot's artifact submission protocol. The `terminal_only` recipe exposes six workspace tools: `terminal`, `process`, `read_file`, `search_files`, `write_file` and `patch`. Terminal and file calls share one Docker workspace per episode. The teacher also receives `submit_artifacts` when its submission protocol is enabled. The service rejects other terminal backends. Background commands support list, poll, log, wait and kill inside their originating episode.

## Install and start

Use Python 3.12 for compatibility with TaskPilot. The service host needs Docker and the task images already present locally. The health and capability checks work before a model endpoint or image is available.

```bash
git clone https://github.com/Tiiny-AI/OpenFrogNano-Hermes.git
cd OpenFrogNano-Hermes
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'

export HERMES_HOME="$(mktemp -d)"
cp configs/rollout.yaml "$HERMES_HOME/config.yaml"
export HERMES_TRAJECTORY_SERVER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
hermes-trajectory-server serve --host 127.0.0.1 --port 8765
```

In another shell, check the running service.

```bash
curl --fail http://127.0.0.1:8765/health
curl --fail http://127.0.0.1:8765/v1/rollout_capabilities
```

With the sample config, the second response reports `tool_timeout_override: true`, `pip_index_host: "pypi.tuna.tsinghua.edu.cn"`, and `pip_extra_index_disabled: true`. Deploy on a trusted worker. If remote clients need access, bind a private interface and provision the same bearer token to those clients. Authorized rollout requests can execute commands and select Docker workspaces on that host.

## Runtime layout

| Location | Responsibility |
| --- | --- |
| `trajectory_server.py` | HTTP endpoints, concurrent request dispatch and service bindings |
| `runners/xml_tools.py` | RL XML episodes and the full-history TaskPilot solver policy |
| `runners/openai_tools.py` | Teacher episodes with Chat Completions or Responses |
| `runners/compression.py`, `runners/submission.py` | Request-scoped context compression and artifact receipts |
| `sandbox/docker.py`, `sandbox/session.py`, `sandbox/processes.py` | Docker lifecycle, workspace ownership and background jobs |
| `tools/terminal.py`, `tools/process.py`, `tools/files.py` | Model-facing shell, process and file operations |

Dedicated services install their adapters before serving requests. The Python integration API is `trajectory_server.service`. TaskPilot installs `service.run_solver` in the XML slot for its solver host. Its generator wraps client setup and patch export and registers its submission validator. The RL eval adapter wraps rollout dispatch, task registration, tool execution and sandbox cleanup. Bindings address the same live functions as existing Weave tracing. HTTP clients continue to use the rollout and capability endpoints.

Terminal command review uses manual decisions wherever approval is required. Existing `approvals.mode: smart` configurations select the manual path. The Docker workspace records explicit host volume and cwd mounts at creation. The terminal uses that record when checking commands, including in a teacher workspace with a read-only input mount. Endpoint credentials for teacher, solver and RL requests keep using the rollout configuration.

## Connect the callers

- **RL training.** Set `HERMES_TRAIN_SERVER_URL` to the service base URL reachable from the rollout workers, and set `HERMES_TRAJECTORY_SERVER_TOKEN` in their environment. The RL adapter sends `POST /v1/trajectory_rollouts`. For a prepared catalog, install the SDK package at `packages/swe-sandbox` in the service environment so Hermes can import `swe_sandbox`. A named rollout network policy requires an existing host-managed proxy, Docker network and policy receipt. Hermes checks these at task registration and preserves the configured pip indexes when it applies the policy.
- **RL asynchronous evaluation.** The RL repository supplies the cancellation and capability wrapper. In an environment with both packages installed, start the eval process with `python -m molt.cli.eval_service --kind hermes --module trajectory_server -- serve --host 127.0.0.1 --port 8766` and point `HERMES_EVAL_SERVER_URL` at that process.
- **TaskPilot.** Install the companion checkout with `python -m pip install ../OpenFrogNano-TaskPilot`. For a dedicated solver, set `HERMES_REPO` to this checkout and start TaskPilot's wrapper with an isolated config. Its generator adapter installs the issue-first validator and advertises protocol v2. Both services also support an installed Hermes wheel. TaskPilot's traced generator launcher additionally requires its Weave harness.

Example solver launch from this repository, with the virtual environment active and the bearer token set:

```bash
export HERMES_HOME="$(mktemp -d)"
cp configs/rollout.yaml "$HERMES_HOME/config.yaml"
HERMES_REPO="$PWD" bash ../OpenFrogNano-TaskPilot/scripts/start-solver-hermes.sh serve --host 127.0.0.1 --port 8767
```

## Verify

```bash
HERMES_HOME="$(mktemp -d)" python -m pytest -q
```

Installing TaskPilot enables the prepared-image and generator integration tests. To exercise the actual Docker tool path, supply the tag or ID of a local Linux SWE image with Bash and Python. This test uses deterministic model replies to write, patch, read and export a file from a disposable task container.

```bash
OPENFROGNANO_TEST_IMAGE=my-local-swe-image:tag HERMES_HOME="$(mktemp -d)" \
  python -m pytest -q tests/test_docker_rollout.py
```

## Source and license

The import starts from Hermes Agent's `frognano` branch at `98777fe3a4af85fdeb93133ce084130a98bf0454`. It also includes the branch working tree's rollout changes for pip index propagation, independent tool timeout handling, prepared-image fallback, proxy diagnostics, and artifact submission. The associated regressions ship under `tests/`.

This distribution packages the Python runtime needed by the OpenFrogNano SWE runners. Shared prompt and image-input helpers live in `runners/inputs.py`. The desktop app, messaging gateways as services, general AIAgent batch runner, unrelated tool distributions, and training artifacts are outside the distribution. The Hermes Agent code carries the [MIT license](LICENSE). The strict solver policy and its contract tests retain the [TaskPilot Apache-2.0 license](LICENSES/Apache-2.0.txt). See [NOTICE](NOTICE) for attribution.
