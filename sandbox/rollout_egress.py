"""Host-owned Docker egress policy, explicitly selected by RL rollout requests.

No preparation, grader, or ordinary TaskPilot caller enters this module.
The proxy/network are provisioned separately; missing infrastructure fails closed.
"""

import hashlib
import json
from pathlib import Path
import re
import subprocess


LABEL = "frognano.rollout-egress"
STATE_ROOT = Path.home() / ".local/state/frognano-egress"


def policy_directory(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", name):
        raise ValueError("Invalid rollout network policy name")
    return STATE_ROOT / name


def docker_json(*args):
    result = subprocess.run(["docker", *args], check=True, capture_output=True,
                            text=True, timeout=15)
    return json.loads(result.stdout)[0]


def policy_overrides(name):
    """Validate the local deployment, then return trusted terminal overrides."""
    directory = policy_directory(name)
    policy = json.loads((directory / "policy.json").read_text())
    if policy["name"] != name or policy["version"] != 1:
        raise ValueError("Rollout network policy identity mismatch")
    digest = hashlib.sha256((directory / "squid.conf").read_bytes()).hexdigest()
    if digest != policy["sha256"]:
        raise ValueError("Rollout proxy configuration changed; redeploy the policy")
    network = docker_json("network", "inspect", policy["network_id"])
    if (not network["Internal"] or network["EnableIPv6"]
            or network["Driver"] != "bridge"
            or network["Options"].get("com.docker.network.bridge.gateway_mode_ipv4") != "isolated"
            or network.get("Labels", {}).get(LABEL) != digest):
        raise ValueError("Rollout network is not the registered isolated network")
    proxy = docker_json("inspect", policy["proxy_id"])
    endpoints = proxy["NetworkSettings"]["Networks"]
    if (not proxy["State"]["Running"]
            or proxy["Config"].get("Labels", {}).get(LABEL) != digest
            or proxy["Image"] != policy["image_id"]
            or endpoints[network["Name"]]["IPAddress"] != policy["proxy_ip"]
            or len(endpoints) != 2
            or proxy["HostConfig"]["Sysctls"].get("net.ipv4.ip_forward") != "0"):
        raise ValueError("Rollout egress proxy is unavailable or changed")
    proxy_url = "http://" + policy["proxy_ip"] + ":3128"
    return {
        "env_type": "docker",
        "network": True,
        "docker_env": {
            "HTTP_PROXY": proxy_url, "HTTPS_PROXY": proxy_url,
            "http_proxy": proxy_url, "https_proxy": proxy_url,
            "ALL_PROXY": "", "all_proxy": "",
            "NO_PROXY": "localhost,127.0.0.1,::1",
            "no_proxy": "localhost,127.0.0.1,::1",
        },
        "docker_extra_args": ["--network", policy["network_id"],
                              "--dns", "127.0.0.1", "--label", LABEL + "=" + digest],
        "docker_forward_env": [],
        "docker_mount_cwd_to_workspace": False,
        "mount_hermes_resources": False,
        "container_persistent": False,
        "docker_persist_across_processes": False,
    }
