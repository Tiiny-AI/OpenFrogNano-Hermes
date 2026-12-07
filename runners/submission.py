"""Validation for the trajectory service's request-scoped artifact submission.

The consumer owns artifact semantics. Hermes only checks the opt-in wire shape,
outer capture success and the consumer's verdict; it never interprets tool stdout
as a submission or adds this private tool to the shared registry.
"""

from copy import deepcopy
import hashlib
import json
import re


ARTIFACT_SUBMISSION_PROTOCOLS = (2,)
SUBMIT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_artifacts",
        "description": "Submit the finished artifacts for host validation. Call alone with {}. "
                       "If validation reports a recoverable error, fix it and submit again.",
        "strict": True,
        "parameters": {"type": "object", "properties": {}, "required": [],
                       "additionalProperties": False},
    },
}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def submission_spec(value, validator):
    if not callable(validator):
        raise ValueError("artifact_submission validator is not registered")
    if (not isinstance(value, dict)
            or set(value) != {"version", "role", "input_digest", "context"}
            or type(value.get("version")) is not int
            or value["version"] not in ARTIFACT_SUBMISSION_PROTOCOLS
            or not isinstance(value.get("role"), str) or not value["role"].strip()
            or not isinstance(value.get("input_digest"), str)
            or not _SHA256.fullmatch(value["input_digest"])
            or not isinstance(value.get("context"), dict)):
        raise ValueError("Invalid or unsupported artifact_submission specification")
    # No callable fields or caller-supplied Python state cross this interface.
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("artifact_submission must contain only JSON data") from exc


def submission_error(code, message, *, recoverable=False):
    return {"accepted": False, "recoverable": recoverable,
            "error": {"code": code, "message": message}}


def validate_capture(export, spec, validator):
    """Return a checked verdict and capture digest, or fail closed on bad hooks."""
    if (not isinstance(export, dict) or export.get("passed") is not True
            or export.get("status") != "passed" or type(export.get("exit_code")) is not int
            or export["exit_code"] != 0 or export.get("wait_timeout")
            or export.get("output_complete") is False or export.get("error")
            or not isinstance(export.get("output"), str)):
        return submission_error("capture_failed", "Artifact capture did not complete successfully."), None
    digest = hashlib.sha256(export["output"].encode("utf-8")).hexdigest()
    verdict = validator(deepcopy(export), deepcopy(spec))
    if not isinstance(verdict, dict) or type(verdict.get("accepted")) is not bool:
        raise ValueError("Invalid artifact validator verdict")
    if verdict["accepted"]:
        digests = verdict.get("artifact_digests")
        if (not isinstance(digests, dict) or not digests
                or any(not isinstance(name, str) or not name
                       or not isinstance(sha, str) or not _SHA256.fullmatch(sha)
                       for name, sha in digests.items())):
            raise ValueError("Invalid artifact validator digests")
        return {"accepted": True, "artifact_digests": deepcopy(digests)}, digest
    error = verdict.get("error")
    if (type(verdict.get("recoverable")) is not bool or not isinstance(error, dict)
            or not isinstance(error.get("code"), str) or not error["code"]
            or not isinstance(error.get("message"), str)):
        raise ValueError("Invalid artifact validator error")
    return submission_error(error["code"][:100], error["message"][:500],
                            recoverable=verdict["recoverable"]), digest
