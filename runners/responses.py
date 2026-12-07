"""Responses transport for the trajectory server's existing native tool loop.

Keep the provider's output items verbatim for stateless continuation. Only the
view consumed by the existing tool executor is normalized to Chat format.
"""

from types import SimpleNamespace

from agent.codex_responses_adapter import (
    _chat_content_to_responses_parts,
    _normalize_codex_response,
    _responses_tools,
)


class ResponsesSession:
    def __init__(self, client, config):
        self.client = client
        self.reasoning = config.get("reasoning_config")
        self.configured_submission = config.get('artifact_submission') is not None
        self.input = []
        self.responses = []
        self.instructions = None
        self.message_count = 0

    def create(self, *, model, messages, tools, **kwargs):
        # The loop's assistant messages are a display/execution view. Replay the
        # original response.output instead, retaining reasoning and call IDs.
        if not self.message_count:
            self.instructions = "\n\n".join(
                m["content"] for m in messages if m["role"] in {"system", "developer"}
            )
        for message in messages[self.message_count:]:
            role = message["role"]
            if role == "tool":
                self.input.append(dict(type="function_call_output",
                    call_id=message["tool_call_id"], output=message["content"]))
            elif role == "user":
                content = message["content"]
                self.input.append(dict(role=role, content=(
                    _chat_content_to_responses_parts(content) if isinstance(content, list) else content)))
        self.message_count = len(messages)

        request = dict(model=model, instructions=self.instructions, input=list(self.input),
            tools=_responses_tools(tools) or [], store=False,
            include=["reasoning.encrypted_content"])
        if self.configured_submission:
            for tool in request['tools']:
                if tool['name'] == 'submit_artifacts':
                    tool['strict'] = True
        if self.reasoning:
            request["reasoning"] = {k: self.reasoning[k] for k in ('effort', 'summary') if k in self.reasoning}
        if kwargs.get("max_tokens") is not None:
            request["max_output_tokens"] = kwargs["max_tokens"]
        if "timeout" in kwargs:
            request["timeout"] = kwargs["timeout"]
        if "tool_choice" in kwargs:
            choice = kwargs["tool_choice"]
            if isinstance(choice, dict) and choice.get("type") == "function":
                choice = dict(type="function", name=choice["function"]["name"])
            request["tool_choice"] = choice
        # Reasoning models reject sampling knobs; vLLM-only extra_body fields
        # also have no place in this request. Forward sampling only when the
        # caller explicitly disables reasoning on a model that supports it.
        if self.reasoning and self.reasoning.get("effort") == "none":
            for key in ("temperature", "top_p"):
                if key in kwargs:
                    request[key] = kwargs[key]

        response = self.client.responses.create(**request)
        self.responses.append(response.model_dump(mode="json", exclude_none=True))
        error = None
        if response.status != "completed":
            error = (f"Responses status={response.status}: "
                f"{response.error or response.incomplete_details}")
        # Never execute partially generated arguments, even if a proxy labels
        # the enclosing response completed.
        if any(getattr(item, "status", None) in {"incomplete", "in_progress", "queued"}
               for item in response.output):
            error = "Responses contains incomplete output items"
        assistant, finish_reason = (None, "incomplete") if error else _normalize_codex_response(response)
        # The shared normalizer retains text/reasoning but drops refusal parts.
        # Preserve the provider's actual refusal for host-side submission gates.
        refusals = [part.refusal for item in response.output
                    if getattr(item, 'type', None) == 'message'
                    for part in (getattr(item, 'content', None) or [])
                    if getattr(part, 'type', None) == 'refusal' and getattr(part, 'refusal', None)]
        if assistant is None:
            assistant = SimpleNamespace(content='', tool_calls=[])
        assistant.refusal = '\n'.join(refusals) if refusals else None
        if not error and finish_reason not in {"stop", "tool_calls"}:
            error = f"Responses did not finish: {finish_reason}"
        if not error:
            self.input.extend(item.model_dump(mode="json", exclude_none=True) for item in response.output)
        usage = response.usage
        return SimpleNamespace(
            choices=[SimpleNamespace(message=assistant, finish_reason=finish_reason)],
            error=error,
            usage=None if usage is None else SimpleNamespace(
                prompt_tokens=usage.input_tokens, completion_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens),
        )
