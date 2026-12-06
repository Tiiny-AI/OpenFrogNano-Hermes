"""Best-effort terminal feedback from the host-owned rollout proxy log."""

import atexit
from collections import OrderedDict, deque
from datetime import datetime
import json
import logging
import re
import subprocess
import threading
import time
from urllib.parse import urlsplit

from tools.environments import rollout_egress


logger = logging.getLogger(__name__)
_readers = {}
_readers_lock = threading.Lock()
_HOSTNAME = re.compile(r"(?=.{1,253}$)[a-z0-9-]+(?:\.[a-z0-9-]+)*", re.ASCII)


def _denial(line):
    # Squid native format: timestamp duration client_ip result bytes method URL ...
    fields = line.split(maxsplit=7)
    if len(fields) < 7 or fields[3] != "TCP_DENIED/403":
        return None
    timestamp, elapsed_ms, client, _, _, method, target = fields[:7]
    try:
        url = urlsplit("//" + target if method == "CONNECT" else target)
        host = (url.hostname or "").rstrip(".")
        if not _HOSTNAME.fullmatch(host) or not re.search(r"[a-z]", host):
            return None
        # The line is written at completion. Use request start when checking
        # whether the IP already belonged to the current sandbox.
        return float(timestamp) - int(elapsed_ms) / 1000, client, host
    except ValueError:
        return None


class _ProxyLog:
    def __init__(self, proxy_id):
        self.proxy_id = proxy_id
        self.condition = threading.Condition()
        self.events = OrderedDict()
        self.sequence = 0
        self.process = None
        self.retry_after = 0.0

    def ensure_started(self):
        with self.condition:
            if self.process is not None or time.monotonic() < self.retry_after:
                return
            try:
                # Include the startup gap while Docker attaches the log stream.
                process = subprocess.Popen(
                    ["docker", "logs", "--follow", "--since", "2s", self.proxy_id],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                )
            except OSError:
                self.retry_after = time.monotonic() + 5
                logger.warning("Could not follow rollout proxy log %s", self.proxy_id, exc_info=True)
                return
            self.process = process
            threading.Thread(target=self._follow, args=(process,), daemon=True).start()

    def _follow(self, process):
        try:
            with process:
                for line in process.stdout:
                    self.record(line)
        finally:
            with self.condition:
                self.process = None
                self.retry_after = time.monotonic() + 5
                self.condition.notify_all()
            if process.returncode:
                logger.warning("Rollout proxy log follower exited for %s (%s)", self.proxy_id, process.returncode)

    def record(self, line):
        event = _denial(line)
        if event is None:
            return
        timestamp, client, host = event
        with self.condition:
            self.sequence += 1
            self.events.setdefault(client, deque(maxlen=64)).append((self.sequence, timestamp, host))
            self.events.move_to_end(client)
            if len(self.events) > 2048:
                self.events.popitem(last=False)
            self.condition.notify_all()

    def collect(self, client, since, cursor, grace):
        def new_events():
            return [event for event in self.events.get(client, ())
                    if event[0] > cursor and event[1] >= since]

        with self.condition:
            events = new_events()
            if not events and grace and self.process is not None:
                self.condition.wait_for(lambda: new_events() or self.process is None, timeout=0.025)
                events = new_events()
        if not events:
            return cursor, []
        return events[-1][0], list(dict.fromkeys(event[2] for event in events))[:8]

    def stop(self):
        with self.condition:
            if self.process is not None:
                self.process.terminate()


@atexit.register
def _stop_readers():
    with _readers_lock:
        for reader in _readers.values():
            reader.stop()


class RolloutNetworkFeedback:
    """A task-local cursor and Docker identity on a shared proxy log stream."""

    @classmethod
    def for_policy(cls, policy_name, network_id):
        # policy_overrides has already verified the deployment. Read its local
        # receipt for the immutable proxy ID, which need not enter terminal config.
        try:
            receipt = json.loads((rollout_egress.policy_directory(policy_name) / "policy.json").read_text())
            if receipt["name"] != policy_name or receipt["network_id"] != network_id:
                raise ValueError("Rollout proxy receipt changed")
            proxy_id = receipt["proxy_id"]
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Could not identify rollout proxy for %s", policy_name, exc_info=True)
            return None
        with _readers_lock:
            reader = _readers.get(proxy_id)
            if reader is None:
                reader = _readers[proxy_id] = _ProxyLog(proxy_id)
        reader.ensure_started()
        return cls(reader, network_id)

    def __init__(self, reader, network_id):
        self.reader = reader
        self.network_id = network_id
        self.container_id = None
        self.client = None
        self.since = 0.0
        self.cursor = 0

    def collect(self, container_id, tool_started, *, grace=False):
        if not container_id:
            return []
        if self.container_id != container_id:
            self.container_id = container_id
            self.client = None
            try:
                container = rollout_egress.docker_json("inspect", container_id)
                endpoints = container["NetworkSettings"]["Networks"].values()
                self.client = next((ep["IPAddress"] for ep in endpoints if ep["NetworkID"] == self.network_id), None)
                started = datetime.fromisoformat(container["State"]["StartedAt"].replace("Z", "+00:00"))
                # The IP may have belonged to a different container earlier.
                self.since = max(started.timestamp(), int(tool_started * 1000) / 1000)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError):
                self.client = None
                logger.warning("Could not identify rollout sandbox %s in proxy log", container_id, exc_info=True)
        if not self.client:
            return []
        self.cursor, hosts = self.reader.collect(self.client, self.since, self.cursor, grace)
        return hosts
