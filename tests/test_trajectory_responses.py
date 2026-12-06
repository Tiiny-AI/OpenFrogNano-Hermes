"""Exercise the native Responses loop through the real OpenAI SDK transport."""

from copy import deepcopy
import json

import httpx
from openai import OpenAI
import pytest

import trajectory_server as server


TOOLS = [dict(type="function", function=dict(name="terminal", description="Run a command",
    parameters=dict(type="object", properties=dict(command=dict(type="string")), required=["command"])))]


def response(output, **overrides):
    value = dict(id="resp_1", object="response", created_at=0, model="test", status="completed",
        error=None, incomplete_details=None, output=output, parallel_tool_calls=True,
        tool_choice="auto", tools=[], usage=dict(input_tokens=10, output_tokens=4, total_tokens=14,
            input_tokens_details=dict(cached_tokens=0), output_tokens_details=dict(reasoning_tokens=2)))
    value.update(overrides)
    return value


def tool(call_id="call_actual", **overrides):
    value = dict(type="function_call", id="fc_item", call_id=call_id, name="terminal",
                 arguments='{"command":"echo marker"}', status="completed")
    value.update(overrides)
    return value


def final():
    return response([dict(type="message", id="msg_final", role="assistant", status="completed",
        content=[dict(type="output_text", text="marker", annotations=[])])], id="resp_final")


@pytest.fixture
def episode(monkeypatch):
    requests, executed, cleanup = [], [], []

    def run(replies, **overrides):
        replies = iter(replies)

        def handle(request):
            assert request.url.path == "/v1/responses"
            requests.append(json.loads(request.content))
            reply = next(replies)
            if isinstance(reply, int):
                return httpx.Response(reply, json={"error": {"message": "test failure"}})
            return httpx.Response(200, json=reply)

        client = OpenAI(base_url="http://proxy/v1", api_key="test", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(handle)))
        monkeypatch.setattr(server, "_openai_client", lambda config: client)
        monkeypatch.setattr(server, "get_tool_definitions", lambda **kwargs: deepcopy(TOOLS))
        monkeypatch.setattr(server, "_register_task_environment", lambda *args: None)
        monkeypatch.setattr(server, "_cleanup_task_environment", lambda *args: cleanup.append("cleanup"))
        monkeypatch.setattr(server, "_run_patch_export", lambda *args, **kwargs:
                            cleanup.append("export") or dict(passed=True))

        def execute(name, arguments, **kwargs):
            executed.append((name, arguments, kwargs["tool_call_id"]))
            return json.dumps(dict(output="marker", exit_code=0))

        monkeypatch.setattr(server, "handle_function_call", execute)
        settings = dict(runner="openai_tool_call", api_mode="responses", reward_mode="none",
            model="test", distribution="terminal_only", visible_reasoning=False,
            max_turns=2, max_tokens=64, max_total_tokens=128, max_time_seconds=60,
            request_timeout=10, reasoning_effort="high", temperature=.7, top_p=.95, top_k=-1)
        settings.update(overrides)
        try:
            return server._run_openai_tool_rollout(0, dict(task_id="test", prompt="read marker",
                patch_export=dict(command="export")), server._build_config(settings))
        finally:
            client.close()

    return run, requests, executed, cleanup


def test_roundtrip_preserves_reasoning_call_ids_and_usage(episode):
    run, requests, executed, cleanup = episode
    reasoning = dict(type="reasoning", id="rs_original", encrypted_content="opaque", summary=[])
    first_output = [reasoning, tool()]
    result = run([response(first_output), final()])
    assert result["success"] and result["completed"] and not result["partial"]
    assert executed == [("terminal", {"command": "echo marker"}, "call_actual")]
    assert cleanup == ["export", "cleanup"]
    first, second = requests
    assert first["input"] == [{"role": "user", "content": "read marker"}]
    assert second["input"][:1] == first["input"]  # prior input is unchanged
    assert second["input"][1:3] == first_output  # replay original items, not reconstructed text
    assert second["input"][3]["type"] == "function_call_output"
    assert second["input"][3]["call_id"] == "call_actual"  # not fc_item
    assert json.loads(second["input"][3]["output"])["output"] == "marker"
    assert first["instructions"] == second["instructions"]
    assert first["tools"] == second["tools"]
    assert first["tools"][0]["name"] == "terminal" and first["tools"][0]["strict"] is False
    assert "function" not in first["tools"][0]
    assert first["reasoning"] == {"effort": "high"}
    assert first["store"] is False and first["include"] == ["reasoning.encrypted_content"]
    assert first["max_output_tokens"] == 64
    assert not {"temperature", "top_p", "top_k", "max_tokens", "extra_body", "messages"} & first.keys()
    usage = result["metadata"]["policy_usage"]
    assert (usage["api_calls"], usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (2, 20, 8, 28)
    assert len(result["metadata"]["responses"]) == 2


def test_multiple_tools_execute_sequentially_and_return_all_results(episode):
    run, requests, executed, _ = episode
    result = run([response([tool("call_a"), tool("call_b", id="fc_b")]), final()])
    assert result["completed"]
    assert [call[2] for call in executed] == ["call_a", "call_b"]
    assert [item["call_id"] for item in requests[1]["input"] if item.get("type") == "function_call_output"] == ["call_a", "call_b"]


def test_consecutive_rounds_replay_all_reasoning_messages_calls_and_results(episode):
    run, requests, executed, cleanup = episode
    first_output = [
        dict(type="reasoning", id="rs_first", encrypted_content="opaque-first",
             summary=[dict(type="summary_text", text="Inspect the first file")]),
        dict(type="message", id="msg_progress", role="assistant", status="completed", phase="commentary",
             content=[dict(type="output_text", text="Reading the first file.", annotations=[])]),
        tool("call_first", id="fc_first"),
    ]
    second_output = [
        dict(type="reasoning", id="rs_second", encrypted_content="opaque-second", summary=[]),
        tool("call_second", id="fc_second", arguments='{"command":"cat next-file"}'),
    ]
    result = run([response(first_output), response(second_output, id="resp_second"), final()], max_turns=3)
    assert result["success"] and result["completed"] and not result["partial"]
    assert [call[2] for call in executed] == ["call_first", "call_second"]
    first, second, third = requests
    assert second["input"] == first["input"] + first_output + [dict(
        type="function_call_output", call_id="call_first", output=json.dumps(dict(output="marker", exit_code=0)))]
    assert third["input"] == second["input"] + second_output + [dict(
        type="function_call_output", call_id="call_second", output=json.dumps(dict(output="marker", exit_code=0)))]
    assert [item["encrypted_content"] for item in third["input"] if item.get("type") == "reasoning"] == ["opaque-first", "opaque-second"]
    assert all(request["tools"] == first["tools"] and request["instructions"] == first["instructions"]
               for request in requests)
    assert len(result["metadata"]["responses"]) == 3
    assert result["metadata"]["policy_usage"]["api_calls"] == 3
    assert cleanup == ["export", "cleanup"]


@pytest.mark.parametrize("bad_response", [
    response([tool()], status="incomplete", incomplete_details=dict(reason="max_output_tokens")),
    response([tool(status="incomplete")]),
    response([], status="failed", error=dict(code="server_error", message="provider failed")),
])
def test_incomplete_or_failed_response_cannot_execute_tools_or_finish(episode, bad_response):
    run, requests, executed, cleanup = episode
    result = run([bad_response])
    assert not result["success"] and not result["completed"] and result["partial"]
    assert len(requests) == 1 and not executed
    assert cleanup == ["export", "cleanup"]
    assert result["metadata"]["policy_usage"]["completion_tokens"] == 4
    assert result["metadata"]["responses"][0]["status"] == bad_response["status"]


def test_http_failure_is_not_retried_and_still_cleans_up(episode):
    run, requests, executed, cleanup = episode
    result = run([429])
    assert not result["success"] and "RateLimitError" in result["error"]
    assert len(requests) == 1 and not executed
    assert cleanup == ["export", "cleanup"]


def test_total_budget_counts_reasoning_output_tokens(episode):
    run, requests, _, cleanup = episode
    result = run([response([tool()])], max_tokens=None, max_total_tokens=4)
    assert requests[0]["max_output_tokens"] == 4
    assert not result["completed"] and result["error"] == "max_total_tokens_exhausted"
    assert cleanup == ["export", "cleanup"]


def test_responses_selection_is_explicit_and_native_only():
    assert server._build_config({})["api_mode"] == "chat_completions"
    with pytest.raises(ValueError, match="OpenAI tool runner"):
        server._build_config(dict(api_mode="responses"))
    with pytest.raises(ValueError, match="api_mode"):
        server._build_config(dict(api_mode="typo"))


def test_reasoning_summary_is_forwarded(episode):
    run, requests, _, _ = episode
    result = run([response([tool()]), final()], reasoning_summary='auto')
    assert result['completed']
    assert all(r['reasoning']==dict(effort='high',summary='auto') for r in requests)


def test_credentials_resolve_only_on_server_and_errors_are_redacted(monkeypatch):
    monkeypatch.setenv('PRIVATE_TEACHER_KEY','test-private-value')
    payload=dict(runner='openai_tool_call',api_mode='responses',model_api_key_env='PRIVATE_TEACHER_KEY')
    config=server._build_config(payload)
    assert config['api_key']=='test-private-value'
    assert 'test-private-value' not in json.dumps(payload)
    assert server._safe_model_error(ValueError('echo test-private-value'),config)=='ValueError: echo [REDACTED]'
    with pytest.raises(ValueError,match='not both'):
        server._build_config(dict(payload,model_api_key='EMPTY'))
    monkeypatch.delenv('PRIVATE_TEACHER_KEY')
    with pytest.raises(ValueError,match='missing or invalid'):
        server._build_config(payload)


@pytest.mark.parametrize('use_reference',[False,True])
def test_native_client_sends_resolved_or_empty_bearer_key(monkeypatch,use_reference):
    monkeypatch.setenv('PRIVATE_TEACHER_KEY','test-private-value')
    monkeypatch.setenv('OPENAI_API_KEY','unrelated-host-key')
    fields=({'model_api_key_env':'PRIVATE_TEACHER_KEY'} if use_reference else {'model_api_key':'EMPTY'})
    config=server._build_config(dict(runner='openai_tool_call',api_mode='responses',
        model_base_url='http://proxy/v1',**fields))
    requests=[]
    def handle(request):
        requests.append(request)
        return httpx.Response(200,json=final())
    original=server._openai_client(config)
    mock_http=httpx.Client(transport=httpx.MockTransport(handle))
    client=original.with_options(http_client=mock_http)
    try:
        client.responses.create(model='test',input='test')
        expected='test-private-value' if use_reference else 'EMPTY'
        assert requests[0].headers['authorization']=='Bearer '+expected
        assert requests[0].url.path=='/v1/responses' and client.max_retries==0
    finally:
        client.close();original.close()


@pytest.mark.parametrize('value',['', 'bad-name', 'KEY\n'])
def test_invalid_credential_reference_is_rejected(value):
    with pytest.raises(ValueError,match='environment variable'):
        server._build_config(dict(model_api_key_env=value))


def test_responses_client_disables_sdk_retries():
    client = server._openai_client(server._build_config(dict(runner="openai_tool_call", api_mode="responses")))
    try:
        assert client.max_retries == 0
    finally:
        client.close()
