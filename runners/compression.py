"""Request-scoped standard Hermes compression for native Chat trajectories."""

from copy import deepcopy
import json
import math
import time


def resolve_compression(payload, runner, api_mode, max_tokens):
    """Use Hermes compression option names, with no process-global overrides."""
    context = payload.get('max_context_tokens')
    if context is not None and (type(context) is not int or context <= 0):
        raise ValueError('max_context_tokens must be a positive integer')
    options = payload.get('compression', {})
    allowed = {'enabled', 'threshold', 'target_ratio', 'protect_first_n', 'protect_last_n'}
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError('Unsupported trajectory compression settings')
    native = str(runner).lower() in {'openai', 'openai_tool_call', 'native_openai_tools', 'sglang_openai'}
    enabled = options.get('enabled', native and context is not None)
    if type(enabled) is not bool:
        raise ValueError('compression.enabled must be a boolean')
    if not enabled:
        return None
    if not native or api_mode != 'chat_completions':
        raise ValueError('Trajectory compression requires the native Chat Completions runner')
    if context is None or context <= (max_tokens or 0):
        raise ValueError('Compression requires max_context_tokens greater than max_tokens')
    settings = dict(threshold=0.50, target_ratio=0.20, protect_first_n=3, protect_last_n=20)
    settings.update({k: v for k, v in options.items() if k != 'enabled'})
    for name in ('threshold', 'target_ratio'):
        value = settings[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f'compression.{name} must be between zero and one')
    if not 0.10 <= settings['target_ratio'] <= 0.80:
        raise ValueError('compression.target_ratio must be between 0.10 and 0.80')
    for name in ('protect_first_n', 'protect_last_n'):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f'compression.{name} must be a positive integer')
    return settings


class TrajectoryCompression:
    def __init__(self, config, client, deadline, metadata, on_summary_response):
        from agent.context_compressor import ContextCompressor
        from agent.transports.chat_completions import ChatCompletionsTransport

        self.config, self.client, self.deadline = config, client, deadline
        self.on_summary_response = on_summary_response
        self.transport = ChatCompletionsTransport()
        self.last_real_tokens = self.last_rough_tokens = 0
        self.remaining_output_tokens = None
        self.stats = dict(engine='hermes.ContextCompressor', summary_calls=0,
                          summary_completion_tokens=0, events=[])
        metadata['compression'] = self.stats
        client.max_retries = 0
        options = config['compression']
        self.engine = ContextCompressor(
            model=config['model'], base_url=config['base_url'], api_key=config['api_key'],
            provider='custom', api_mode='chat_completions',
            config_context_length=config['max_context_tokens'], max_tokens=config.get('max_tokens'),
            threshold_percent=options['threshold'], summary_target_ratio=options['target_ratio'],
            protect_first_n=options['protect_first_n'], protect_last_n=options['protect_last_n'],
            abort_on_summary_failure=True, quiet_mode=True, summary_call=self._summary_call,
            preserve_first_user=True,
        )

    def api_messages(self, messages):
        # Keep summary provenance internally; strict providers must never see
        # Hermes bookkeeping keys. Use the same converter as the Agent loop.
        converted = self.transport.convert_messages(messages, model=self.config['model'])
        if self.config.get('thinking') is True:
            # Retained turns keep their original reasoning. Newly synthesized
            # summary assistants have no reasoning, but strict thinking APIs
            # still require the field whenever tools are supplied.
            return [dict(m, reasoning_content=m.get('reasoning_content') or '')
                    if m.get('role') == 'assistant' else m for m in converted]
        return converted

    @staticmethod
    def rough_tokens(messages, tools):
        from agent.context_compressor import estimate_messages_tokens_rough, estimate_tokens_rough
        return estimate_messages_tokens_rough(messages) + estimate_tokens_rough(json.dumps(tools, ensure_ascii=False))

    def observe(self, response, messages, tools):
        usage = getattr(response, 'usage', None)
        prompt = getattr(usage, 'prompt_tokens', 0) or 0
        if prompt > 0:
            self.last_real_tokens = prompt
            self.last_rough_tokens = self.rough_tokens(messages, tools)
            self.engine.update_from_response(dict(prompt_tokens=prompt,
                completion_tokens=getattr(usage, 'completion_tokens', 0) or 0))

    def _remaining_time(self):
        if self.deadline is None:
            return self.config['request_timeout']
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Trajectory episode deadline exceeded during compression')
        return min(self.config['request_timeout'], remaining)

    def _summary_call(self, **kwargs):
        timeout = self._remaining_time()
        cap = self.config.get('max_tokens')
        if self.remaining_output_tokens is not None:
            if self.remaining_output_tokens <= 0:
                raise RuntimeError('Episode generation budget exhausted during compression')
            cap = min(cap, self.remaining_output_tokens) if cap else self.remaining_output_tokens
        request = dict(model=self.config['model'], messages=kwargs['messages'], timeout=timeout)
        if self.config.get('thinking') is not None:
            request['extra_body'] = dict(thinking=dict(
                type='enabled' if self.config['thinking'] else 'disabled'))
            effort = (self.config.get('reasoning_config') or {}).get('effort')
            if effort:
                request['reasoning_effort'] = effort
        if cap is not None:
            request['max_tokens'] = cap
        self.stats['summary_calls'] += 1
        started = time.monotonic()
        try:
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            # ContextCompressor logs failures; never pass provider credentials
            # through its exception strings or auxiliary routing/fallbacks.
            text = str(exc)
            key = self.config.get('api_key')
            if key and key != 'EMPTY':
                text = text.replace(key, '[REDACTED]')
            raise RuntimeError(f'{type(exc).__name__}: {text}') from None
        spent = self.on_summary_response(response, time.monotonic() - started)
        self.stats['summary_completion_tokens'] += spent
        if self.remaining_output_tokens is not None:
            self.remaining_output_tokens -= spent
        self._remaining_time()
        choice = response.choices[0]
        if choice.finish_reason != 'stop' or getattr(choice.message, 'tool_calls', None):
            raise RuntimeError('Compression summary did not finish as plain text')
        return response

    def before_request(self, messages, tools, remaining_output_tokens):
        self.remaining_output_tokens = remaining_output_tokens
        rough = self.rough_tokens(messages, tools)
        tokens = max(rough, self.last_real_tokens + max(0, rough - self.last_rough_tokens))
        if not self.engine.should_compress(tokens):
            return messages
        event = dict(input_tokens_before=tokens, messages_before=len(messages), status='started')
        self.stats['events'].append(event)
        try:
            # Standard compression has a deterministic pre-pass. Work on a copy
            # so even that pre-pass cannot discard history on summary failure.
            compacted = self.engine.compress(deepcopy(messages), current_tokens=tokens)
            self._remaining_time()
            if self.engine._last_compress_aborted or self.engine._last_summary_fallback_used:
                error = self.engine._last_summary_error or 'summary unavailable'
                raise RuntimeError(f'Context summary failed; original history retained: {error}')
            event.update(status='compressed' if compacted != messages else 'unchanged',
                         messages_after=len(compacted), input_tokens_after=self.rough_tokens(compacted, tools),
                         summary_calls=self.stats['summary_calls'])
            if compacted != messages:
                self.last_real_tokens = self.last_rough_tokens = 0
                event['messages'] = deepcopy(self.api_messages(compacted))
            return compacted
        except Exception as exc:
            event['status'] = 'failed'
            event['error'] = str(exc)
            raise
