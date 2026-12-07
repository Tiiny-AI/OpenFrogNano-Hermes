# OpenFrogNano-Hermes

[![Dataset](https://img.shields.io/badge/Dataset-Tiiny%2FOpenFrogNano--Tasks-blue)](https://huggingface.co/datasets/Tiiny/OpenFrogNano-Tasks)
[![Model](https://img.shields.io/badge/HuggingFace-Tiiny%2FOpenFrogNano--4B-yellow)](https://huggingface.co/Tiiny/OpenFrogNano-4B)
[![License](https://img.shields.io/badge/License-MIT_%26_Apache_2.0-green.svg)](#license--notices)

**OpenFrogNano-Hermes** is the shared Docker runtime for coding-agent episodes in **OpenFrogNano** (*OpenFrogNano: Training 4B Coding Agents via Loop RL*, Tiiny AI). It serves [OpenFrogNano-RL](https://github.com/Tiiny-AI/OpenFrogNano-RL) and [OpenFrogNano-TaskPilot](https://github.com/Tiiny-AI/OpenFrogNano-TaskPilot).

A caller supplies a task and an OpenAI-compatible model endpoint. Hermes runs the model/tool loop against the task's Docker workspace and returns the conversation, termination reason, tool statistics and requested patch export. TaskPilot or the benchmark scorer grades the result.

---

## How Hermes Works

- **RL training and TaskPilot calibration.** The XML tool runner executes training episodes and applies TaskPilot's full-history policy for solver episodes.
- **TaskPilot task synthesis.** The teacher uses native OpenAI tool calls with Chat Completions or the Responses API. Its adapter supports optional context compression and adds `submit_artifacts` when TaskPilot's submission protocol is enabled.
- **Docker workspace.** The `terminal_only` recipe exposes `terminal`, `process`, `read_file`, `search_files`, `write_file` and `patch`. Terminal and file calls share one workspace per episode. The `process` tool manages background commands in their originating episode through its list, poll, log, wait and kill actions.

---

## Repository Layout

```text
OpenFrogNano-Hermes/
├── trajectory_server.py     # HTTP endpoints, concurrent rollout requests and service bindings
├── runners/
│   ├── xml_tools.py         # RL training and TaskPilot solver episodes
│   ├── openai_tools.py      # Teacher episodes using native tool calls
│   ├── responses.py         # Responses API support
│   ├── compression.py       # Request-scoped context compression
│   ├── submission.py        # Artifact submission and receipts
│   └── inputs.py            # Shared prompt and image-input helpers
├── sandbox/                 # Docker lifecycle, workspace ownership and background jobs
├── tools/                   # Shell, process and file operations
├── configs/rollout.yaml     # Example service configuration
└── tests/                   # Runner, service and Docker integration tests
```

---

## Installation

Use Python 3.12 for compatibility with TaskPilot. Running episodes requires Docker and the task images on the service host.

```bash
git clone https://github.com/Tiiny-AI/OpenFrogNano-Hermes.git
cd OpenFrogNano-Hermes
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

---

## Quickstart

Start a local service with the sample configuration.

```bash
export HERMES_HOME="$(mktemp -d)"
cp configs/rollout.yaml "$HERMES_HOME/config.yaml"
export HERMES_TRAJECTORY_SERVER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
hermes-trajectory-server serve --host 127.0.0.1 --port 8765
```

In another shell, check the service health and capabilities. These checks can run before a model endpoint or task image is available.

```bash
curl --fail http://127.0.0.1:8765/health
curl --fail http://127.0.0.1:8765/v1/rollout_capabilities
```

With the sample config, the second response reports `tool_timeout_override: true`, `pip_index_host: "pypi.tuna.tsinghua.edu.cn"`, and `pip_extra_index_disabled: true`. Deploy on a trusted worker. If remote clients need access, bind a private interface and provision the same bearer token to those clients. Authorized rollout requests can execute commands and select Docker workspaces on that host.

---

## RL and TaskPilot Integration

- **RL training.** Set `HERMES_TRAIN_SERVER_URL` to the service base URL reachable from the rollout workers, and set `HERMES_TRAJECTORY_SERVER_TOKEN` in their environment. The RL adapter sends `POST /v1/trajectory_rollouts`. For a prepared catalog, install the SDK package at `packages/swe-sandbox` in the service environment so Hermes can import `swe_sandbox`. A named rollout network policy requires an existing host-managed proxy, Docker network and policy receipt. Hermes checks these at task registration and preserves the configured pip indexes when it applies the policy.
- **RL asynchronous evaluation.** The RL repository supplies the cancellation and capability wrapper. In an environment with both packages installed, start the eval process with `python -m molt.cli.eval_service --kind hermes --module trajectory_server -- serve --host 127.0.0.1 --port 8766` and point `HERMES_EVAL_SERVER_URL` at that process.
- **TaskPilot.** Install the companion checkout with `python -m pip install ../OpenFrogNano-TaskPilot`. For a dedicated solver, set `HERMES_REPO` to this checkout and start TaskPilot's wrapper with an isolated config. Its generator adapter installs the issue-first validator and advertises protocol v2. Both services also support an installed Hermes wheel. TaskPilot's traced generator launcher additionally requires its Weave harness.

To start the solver from this checkout, activate the virtual environment and set the bearer token in the launch shell.

```bash
export HERMES_HOME="$(mktemp -d)"
cp configs/rollout.yaml "$HERMES_HOME/config.yaml"
HERMES_REPO="$PWD" bash ../OpenFrogNano-TaskPilot/scripts/start-solver-hermes.sh serve --host 127.0.0.1 --port 8767
```

### Service Bindings

Dedicated services install their adapters before serving requests. The Python integration API is `trajectory_server.service`. TaskPilot installs `service.run_solver` in the XML slot for its solver host. Its generator wraps client setup and patch export and registers its submission validator. The RL eval adapter wraps rollout dispatch, task registration, tool execution and sandbox cleanup. Bindings address the same live functions as existing Weave tracing. HTTP clients continue to use the rollout and capability endpoints.

Terminal command review uses manual decisions wherever approval is required. Existing `approvals.mode: smart` configurations select the manual path. The Docker workspace records explicit host volume and cwd mounts at creation. The terminal uses that record when checking commands, including in a teacher workspace with a read-only input mount. Endpoint credentials for teacher, solver and RL requests keep using the rollout configuration.

---

## Running Tests

```bash
HERMES_HOME="$(mktemp -d)" python -m pytest -q
```

Install the SDK sandbox package to include prepared-image tests and TaskPilot to include generator integration tests. To exercise the actual Docker tool path, supply the tag or ID of a local Linux SWE image with Bash and Python. This test uses deterministic model replies to write, patch, read and export a file from a disposable task container.

```bash
OPENFROGNANO_TEST_IMAGE=my-local-swe-image:tag HERMES_HOME="$(mktemp -d)" \
  python -m pytest -q tests/test_docker_rollout.py
```

---

## Citation

```bibtex
@article{zhang2026openfrognano,
  title   = {OpenFrogNano: Training 4B Coding Agents via Loop RL},
  author  = {Zhang, Shuhuai and Song, Yixin and Mi, Zeyu},
  year    = {2026},
  note    = {Tiiny AI Technical Report}
}
```

## License & Notices

The Hermes Agent code carries the [MIT license](LICENSE). The strict solver policy and its contract tests retain the [TaskPilot Apache-2.0 license](LICENSES/Apache-2.0.txt). See [NOTICE](NOTICE) for attribution.

The import starts from Hermes Agent's `frognano` branch at `98777fe3a4af85fdeb93133ce084130a98bf0454`. It also includes the branch working tree's rollout changes for pip index propagation, independent tool timeout handling, prepared-image fallback, proxy diagnostics, and artifact submission. The associated regressions ship under `tests/`.

This distribution packages the Python runtime needed by the OpenFrogNano SWE runners. The desktop app, messaging gateways as services, general AIAgent batch runner, unrelated tool distributions, and training artifacts are outside the distribution.
