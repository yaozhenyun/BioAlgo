"""Responses protocol with shared request accounting and no SDK-specific assumptions."""
from __future__ import annotations

import json
import io
import os
import threading
import time
import random
import uuid
import errno
import http.client
import socket
import linecache
import urllib.request as urllib_request
import ssl
import traceback
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler, getproxies, proxy_bypass
from urllib.parse import urlsplit
from .response_stream import read_response_stream, StreamProtocolError, StreamGenerationTimeout, StreamDisconnected, remember_api_error
from .role_budget import RoleBudget, RoleBudgetExceeded


MAX_OVERLOAD_RETRY_DELAY_SECONDS = 120.0


def retry_after_seconds(value):
    if not isinstance(value, str) or len(value) > 64:
        return None
    value = value.strip()
    if value.isascii() and value.isdecimal():
        return float(int(value))
    try:
        deadline = parsedate_to_datetime(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if deadline is None or deadline.tzinfo is None:
        return None
    return max(0.0, (deadline - datetime.now(timezone.utc)).total_seconds())


def is_explicit_stream_overload(data, stats):
    if not isinstance(data, dict) or data.get('status') != 'failed':
        return False
    error = data.get('error')
    return (stats.get('last_event') == 'response.failed'
            and isinstance(error, dict)
            and error.get('code') == 'server_is_overloaded'
            and error.get('type') == 'service_unavailable_error')


class ProviderError(RuntimeError):
    """Operational provider failure, separate from scientific/algorithmic failure."""
    def __init__(self, category: str, message: str, *, diagnostic=None, original_exception=None):
        self.category = category
        self.diagnostic = diagnostic
        # Retain the original object/chain in memory only; never serialize or print it.
        self.original_exception = original_exception
        super().__init__(f"{category}: {message}")


def exception_chain(exc):
    pending, seen, chain = [exc], set(), []
    while pending and len(chain) < 12:
        item = pending.pop(0)
        if not isinstance(item, BaseException) or id(item) in seen:
            continue
        seen.add(id(item))
        chain.append(item)
        pending.extend([item.__cause__, item.__context__, getattr(item, 'reason', None), getattr(item, 'original_exception', None)])
    return chain


def classify_error(exc, phase):
    # A role deadline can wrap a socket timeout. Preserve the scope-level cause
    # so neither provider nor outer session retry logic treats it as transient.
    if isinstance(exc, RoleBudgetExceeded) or (isinstance(exc, ProviderError) and
                                               exc.category in {'role_deadline', 'role_request_limit'}):
        return exc.category
    if isinstance(exc, StreamProtocolError):
        return 'protocol'
    if isinstance(exc, HTTPError):
        return ('authentication' if exc.code in (401, 403) else 'quota' if exc.code == 429
                else 'unsupported_capability' if exc.code in (400, 404, 405, 422) else 'http_error')
    chain = exception_chain(exc)
    if any(isinstance(e, TimeoutError) or getattr(e, 'errno', None) == errno.ETIMEDOUT for e in chain):
        return 'timeout'
    if any(isinstance(e, ssl.SSLError) for e in chain):
        return 'tls'
    if any(isinstance(e, http.client.HTTPException) for e in chain):
        return 'protocol'
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return 'parsing'
    if isinstance(exc, ProviderError):
        return exc.category
    if isinstance(exc, (URLError, ConnectionError, OSError)):
        return 'network'
    return 'application'


def safe_address(value, *, include_path=False, secret=''):
    """No userinfo, query, fragment, or exception messages enter diagnostics."""
    try:
        parts = urlsplit(value if '://' in value else 'http://' + value)
        result = {'scheme': parts.scheme, 'hostname': parts.hostname, 'port': parts.port}
        if include_path:
            result['path'] = parts.path
        return {k: v.replace(secret, '[REDACTED]') if secret and isinstance(v, str) else v for k, v in result.items()}
    except (TypeError, ValueError):
        return {'invalid_address': True}


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[dict]
    output: list[dict]
    response_id: str | None
    model: str | None
    usage: dict


class CompletedActionError(ProviderError):
    """A completed response whose entire native action group was rejected.

    Exact output is diagnostic data only. Never replay it as native tool calls.
    This type is created only after the completed envelope has been checked.
    """
    def __init__(self, data, *, original_exception):
        try:
            self.raw_output = json.dumps(data['output'], ensure_ascii=True, allow_nan=True)
        except (TypeError, ValueError, RecursionError) as error:
            raise ProviderError('model_output', 'Invalid action output cannot be retained',
                                original_exception=error) from None
        self.response_id = data.get('id') if isinstance(data.get('id'), str) else None
        super().__init__('model_output', 'Completed native action group is invalid',
                         original_exception=original_exception)


class CompletedEmptyResponseError(ProviderError):
    """An explicitly completed response carrying an empty output array.

    This signal does not cover refusals, missing output fields, incomplete
    responses, unknown output types or any transport failure.
    """
    def __init__(self, data):
        if (not isinstance(data, dict) or data.get('status') != 'completed'
                or 'output' not in data or not isinstance(data['output'], list) or data['output']):
            raise ValueError('Expected an explicitly completed empty output array')
        self.raw_output = json.dumps(data['output'], ensure_ascii=True)
        self.response_id = data.get('id') if isinstance(data.get('id'), str) else None
        super().__init__('model_output', 'No assistant text or supported function calls')


MANAGER_OUTPUT_RECOVERY_CAP = 4096
REVIEW_OUTPUT_RECOVERY_CAP = 32768
DEVELOPER_OUTPUT_RECOVERY_CAP = 32768
_OUTPUT_LIMIT_RECOVERY = {
    'experiment_manager': ('manager', 24576, MANAGER_OUTPUT_RECOVERY_CAP),
    'code_reviewer': ('reviewer', REVIEW_OUTPUT_RECOVERY_CAP, REVIEW_OUTPUT_RECOVERY_CAP),
    'developer': ('developer', DEVELOPER_OUTPUT_RECOVERY_CAP, DEVELOPER_OUTPUT_RECOVERY_CAP),
}
_MANAGER_OUTPUT_RECOVERY_INSTRUCTION = (
    '\nThe preceding model response reached the output limit and was discarded. '
    'Return only the shortest valid next action using the currently allowed tool schema. '
    'For JSON actions emit one compact object on a single line. '
    'Do not repeat evidence, quote source passages, add blank lines, or explain the action outside its arguments.'
)


def parse_response(data: dict) -> ModelResponse:
    """Only assistant output_text counts as output; retain reasoning/tool protocol items."""
    if isinstance(data, dict) and data.get('status') == 'failed':
        # The provider has explicitly rejected generation. Partial assistant
        # text/tools are not a completed model submission or correction target.
        raise ProviderError('upstream_response_failed',
                            'Upstream API returned a failed response; no output is executable')
    if not isinstance(data, dict) or data.get("status") != "completed":
        raise ProviderError("model_output", "Responses status is not completed")
    texts, calls = [], []
    output = data.get("output", [])
    if not isinstance(output, list):
        raise ProviderError("model_output", "Responses output must be an array")
    if any(not isinstance(item, dict) for item in output):
        raise ProviderError("model_output", "Malformed Responses output item")
    call_ids = set()
    for item in output:
        if item.get("type") == "message" and item.get("role") == "assistant":
            texts.extend(p["text"] for p in item.get("content", []) if isinstance(p, dict) and p.get("type") == "output_text" and isinstance(p.get("text"), str))
        elif item.get("type") == "function_call":
            try:
                args = (json.loads(item["arguments"], object_pairs_hook=_strict_json_pairs,
                                   parse_constant=_strict_json_constant, parse_float=_strict_json_float)
                        if isinstance(item["arguments"], str) else item["arguments"])
                if (not isinstance(args, dict)
                        or not isinstance(item.get("call_id"), str) or not item["call_id"].strip()
                        or not isinstance(item.get("name"), str) or not item["name"].strip()
                        or item["call_id"] in call_ids
                        or item.get("status") not in (None, "completed")):
                    raise ValueError('Invalid native call identity, arguments or status')
                # Also validate already-decoded arguments. Preserve exact strings,
                # but never pass NaN/Infinity or invalid Unicode to tools/history.
                json.dumps(args, ensure_ascii=False, allow_nan=False).encode('utf-8')
                call_ids.add(item["call_id"])
                calls.append({"id": item["call_id"], "name": item["name"], "args": args})
            except (KeyError, ValueError, TypeError, RecursionError) as exc:
                raise CompletedActionError(data, original_exception=exc) from None
    if not texts and not calls:
        if 'output' in data and not output:
            raise CompletedEmptyResponseError(data)
        raise ProviderError("model_output", "No assistant text or supported function calls")
    return ModelResponse("\n".join(texts), calls, output, data.get("id"), data.get("model"), data.get("usage") or {})


def _strict_json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON object key')
        result[key] = value
    return result


def _strict_json_constant(value):
    raise ValueError('Nonfinite JSON constant')


def _strict_json_float(value):
    import math
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError('Nonfinite JSON number')
    return parsed


def parse_json_action(text: str, *, strict_json: bool = False) -> dict:
    """Explicit fallback; optional strict raw decode preserves structured design keys.

    Default behavior is unchanged. Strict mode rejects duplicate keys and
    nonfinite numbers BEFORE converting to dicts, without repairing any text.
    """
    try:
        if strict_json:
            try:
                obj = json.loads(text, object_pairs_hook=_strict_json_pairs,
                                 parse_constant=_strict_json_constant, parse_float=_strict_json_float)
                # All tool-bound text must survive the same UTF-8 encoding
                # used by files, SQLite and the next provider request.
                json.dumps(obj, ensure_ascii=False, allow_nan=False).encode('utf-8')
            except RecursionError:
                raise ValueError('JSON nesting exceeds decoder limit') from None
        else:
            obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError()
        if set(obj) == {"final"} and isinstance(obj["final"], str):
            return obj
        if set(obj) == {"tool", "arguments"} and isinstance(obj["tool"], str) and isinstance(obj["arguments"], dict):
            return obj
    except (TypeError, ValueError):
        pass
    raise ProviderError("model_output", "Expected one JSON action or final object")


def is_local_relay_outage(context):
    """Identify relay I/O failure, never infer whether upstream execution began.

    Studio still admits the invocation/profile. Only a literal relay target and
    identified transport failures qualify for this optional pause trigger.
    """
    if (not isinstance(context, dict) or context.get('event') != 'request_failed'
            or context.get('relay_target') is not True or context.get('phase') != 'transport'):
        return False
    category = context.get('category')
    classes = set(context.get('exception_classes') or ())
    if context.get('timeout_kind') in {'generation_deadline', 'role_deadline'} or 'StreamGenerationTimeout' in classes:
        return False
    if category == 'network':
        return True
    if category == 'timeout':
        return context.get('timeout_kind') == 'socket_or_transport' and 'TimeoutError' in classes
    if category == 'http_error':
        return context.get('http_status') in {502, 503, 504, 520}
    return category == 'protocol' and bool(classes & {'StreamDisconnected', 'RemoteDisconnected', 'IncompleteRead'})



def is_generation_timeout(context):
    """A completed local generation deadline, never a socket or cumulative role deadline."""
    return (isinstance(context, dict) and context.get('event') == 'request_failed'
            and context.get('phase') == 'transport' and context.get('category') == 'timeout'
            and context.get('timeout_kind') == 'generation_deadline'
            and 'StreamGenerationTimeout' in (context.get('exception_classes') or ()))


def _vision_context(inputs,role):
    """Account encoded images separately; never count base64 as textual reasoning context."""
    import base64,io,copy,hashlib
    from PIL import Image
    if not isinstance(inputs,list):return inputs,None
    blocks=[block for message in inputs if isinstance(message,dict) and isinstance(message.get('content'),list)
            for block in message['content'] if isinstance(block,dict) and block.get('type')=='input_image']
    if not blocks:return inputs,None
    if role!='performance_analyst' or len(blocks)>6:raise ProviderError('context_budget','Images require the bounded analyst input contract')
    total=0;hashes=[];sizes=[]
    for block in blocks:
        url=block.get('image_url','')
        if not isinstance(url,str) or not url.startswith(('data:image/png;base64,','data:image/jpeg;base64,')):
            raise ProviderError('context_budget','Only embedded controller images are supported')
        if len(url)>1_400_000:raise ProviderError('context_budget','Image payload too large')
        try:
            raw=base64.b64decode(url.split(',',1)[1],validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in {'PNG','JPEG'} or max(im.size)>2000 or im.width*im.height>4_000_000:raise ValueError('dimensions')
                im.verify();sizes.append(list(im.size))
        except Exception as exc:raise ProviderError('context_budget','Invalid bounded image payload') from exc
        total+=len(raw)
        if len(raw)>1024*1024:raise ProviderError('context_budget','Image payload too large')
        hashes.append(hashlib.sha256(raw).hexdigest())
    safe=copy.deepcopy(inputs)
    for message in safe:
        if isinstance(message,dict) and isinstance(message.get('content'),list):
            for block in message['content']:
                if isinstance(block,dict) and block.get('type')=='input_image':block['image_url']='[bounded image bytes accounted separately]'
    return safe,{'image_count':len(blocks),'decoded_bytes':total,'sha256':hashes,'dimensions':sizes,
                 'reserved_context_characters':12000*len(blocks),'accounting':'Fixed conservative context reservation per bounded image, not an exact token estimate; base64 excluded from textual context.'}

class PromptCacheSession:
    """Controller-owned cache layout for one worker; no prompts or secrets in telemetry."""
    def __init__(self, provider, role):
        if not provider.prompt_cache_enabled:
            raise ValueError('Prompt cache layout is not enabled for this provider')
        self.provider, self.role = provider, role
        self.previous_response_id = None
        self.previous_boundary = None
        self.pending_boundary = None

    @staticmethod
    def digest(value):
        import hashlib
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                         separators=(',', ':')).encode()).hexdigest()

    @staticmethod
    def eligible(item):
        if not isinstance(item, dict):
            return False
        if item.get('type') == 'function_call_output':
            value = item.get('output')
        elif item.get('role') in {'user', 'developer', 'system'}:
            value = item.get('content')
        else:
            return False
        return (isinstance(value, str) and bool(value)) or (
            isinstance(value, list) and any(isinstance(b, dict) and
                b.get('type') == 'input_text' and isinstance(b.get('text'), str)
                and b['text'] for b in value))

    @staticmethod
    def mark(item):
        field = 'output' if item.get('type') == 'function_call_output' else 'content'
        value = item[field]
        if isinstance(value, str):
            value = [{'type': 'input_text', 'text': value}]
            item[field] = value
        block = next(b for b in reversed(value) if isinstance(b, dict)
                     and b.get('type') == 'input_text' and isinstance(b.get('text'), str) and b['text'])
        block['prompt_cache_breakpoint'] = {'mode': 'explicit'}

    def layout(self, payload, tail, *, role):
        import copy
        if role != self.role or not isinstance(tail, str):
            raise ValueError('Cache session role or controller suffix differs')
        if payload.get('model') not in {'gpt-6.1-sol', 'gpt-6.2-sol', 'gpt-6.1-terra'}:
            raise ValueError('Explicit cache layout requires a verified supported model')
        value = copy.deepcopy(payload)
        original = value.get('input')
        if isinstance(original, str):
            original = [{'role': 'user', 'content': original}]
        if not isinstance(original, list):
            raise ValueError('Cache layout requires message input')
        # Calculate boundaries before adding wire-only annotations. All text,
        # tool identities, outputs, images, order and original objects are retained.
        eligible = [i for i, item in enumerate(original) if self.eligible(item)]
        selected = set()
        if eligible:
            selected.update((eligible[0], eligible[-1]))
            self.pending_boundary = (eligible[-1], self.digest(original[:eligible[-1]+1]))
        else:
            self.pending_boundary = None
        previous_reusable = False
        if self.previous_boundary:
            index, digest = self.previous_boundary
            if index < len(original) and index in eligible and self.digest(original[:index+1]) == digest:
                selected.add(index)
                previous_reusable = True
        for index in selected:
            self.mark(original[index])
        instructions = value.pop('instructions', '')
        messages = []
        if instructions:
            messages.append({'role': 'developer', 'content': [{
                'type': 'input_text', 'text': instructions,
                'prompt_cache_breakpoint': {'mode': 'explicit'}}]})
        messages.extend(original)
        if tail:
            messages.append({'role': 'developer', 'content': tail})
        value['input'] = messages
        options = {'mode': 'explicit', 'ttl': '30m'}
        if self.previous_response_id:
            options['comparison_response_id'] = self.previous_response_id
        value['prompt_cache_options'] = options
        return value, {
            'policy': 'stable_worker_prefix_v1', 'mode': 'explicit', 'ttl': '30m',
            'breakpoints': len(selected) + bool(instructions),
            'fixed_instructions_sha256': self.digest(instructions),
            'tool_definitions_sha256': self.digest(value.get('tools', [])),
            'history_boundary_indices': sorted(selected),
            'previous_history_boundary_preserved': previous_reusable,
            'dynamic_control_characters': len(tail), 'dynamic_control_cached': False,
            'comparison_requested': bool(self.previous_response_id),
        }

    def observe(self, data):
        if not isinstance(data, dict) or data.get('status') != 'completed':
            return {}
        identifier = data.get('id')
        if isinstance(identifier, str) and re.fullmatch(r'resp_[A-Za-z0-9_-]{1,200}', identifier):
            self.previous_response_id = identifier
            self.previous_boundary = self.pending_boundary
        diagnostic = data.get('prompt_cache_diagnostics')
        if not isinstance(diagnostic, dict):
            return {'type': 'not_returned'}
        allowed_types = {'cache_hit', 'cache_miss', 'comparison_response_not_found', 'unavailable'}
        allowed_reasons = {'model_changed', 'prompt_cache_key_changed', 'service_tier_changed',
                           'tools_changed', 'text_format_changed', 'reasoning_effort_changed',
                           'verbosity_changed', 'context_compacted', 'input_changed'}
        kind = diagnostic.get('type')
        output = {'type': kind if isinstance(kind, str) and kind in allowed_types else 'other'}
        reason = diagnostic.get('reason')
        if isinstance(reason, str):
            output['reason'] = reason if reason in allowed_reasons else 'other'
        for key in ('comparison_reusable_tokens', 'cache_missed_tokens'):
            number = diagnostic.get(key)
            if type(number) is int and 0 <= number < 2**63:
                output[key] = number
        return output


def prompt_cache_usage(records):
    """Aggregate each returned field independently; missing values are not zero."""
    fields = ('input_tokens', 'cached_tokens', 'cache_write_tokens')
    sums = dict.fromkeys(fields, 0)
    counts = dict.fromkeys(fields, 0)
    rows = paired_input = paired_cached = paired_count = 0
    reasons = {}
    for row in records:
        if row.get('event') != 'request_end':
            continue
        rows += 1
        usage = row.get('usage')
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get('input_tokens_details')
        details = details if isinstance(details, dict) else {}
        values = (usage.get('input_tokens'), details.get('cached_tokens'), details.get('cache_write_tokens'))
        valid = [type(v) is int and 0 <= v < 2**63 for v in values]
        for key, number, known in zip(fields, values, valid):
            if known:
                sums[key] += number
                counts[key] += 1
        if valid[0] and valid[1] and values[1] <= values[0]:
            paired_input += values[0]
            paired_cached += values[1]
            paired_count += 1
        diagnostic = row.get('diagnostic') or {}
        diagnostic = diagnostic.get('transport_observation', {}).get('prompt_cache_diagnostics', {})
        reason = diagnostic.get('reason')
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {**{key: sums[key] if counts[key] else None for key in fields},
            'requests_with_usage': counts['input_tokens'],
            'requests_without_usage': rows - counts['input_tokens'],
            'requests_with_field': counts,
            'requests_with_paired_hit_rate': paired_count,
            'token_hit_rate': paired_cached / paired_input if paired_input else None,
            'hit_rate_input_tokens': paired_input if paired_count else None,
            'miss_reasons': reasons}


class Provider:
    """One instance is shared across all roles, children, retries, and capability probes."""
    def __init__(self, log_path: Path | str | None = None, request_limit: int | None = 24,
                 timeout: float = 60, max_retries: int = 1, streaming: bool = False,
                 generation_timeout: float = 300, reasoning_effort: str | None = None,
                 max_output_tokens: int | None = None, retry_http_statuses=(), retry_stream_disconnects: bool = False,
                 stream_wire_limit_bytes: int = 8 * 1024 * 1024, tool_backend: str = "auto",
                 max_input_characters: int = 180000, unrestricted: bool = False,
                 prompt_cache: bool = False, role_reasoning_efforts: dict | None = None):
        if not isinstance(tool_backend, str) or tool_backend not in {"auto", "native", "json_action"}:
            raise ValueError('tool_backend must be auto, native, or json_action')
        if type(unrestricted) is not bool:
            raise ValueError('unrestricted must be explicit boolean')
        self.unrestricted = unrestricted
        if not (unrestricted and max_input_characters is None) and (type(max_input_characters) is not int or not 32000 <= max_input_characters <= 1000000):
            raise ValueError('Input context character limit must be an integer in 32000..1000000')
        self.max_input_characters = max_input_characters
        self.tool_backend = tool_backend
        self._key = os.environ.get("LLM_API_KEY", "")
        self.base_url = os.environ.get("LLM_BASE_URL", "https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1").rstrip("/")
        if type(prompt_cache) is not bool:
            raise ValueError('prompt_cache must be an explicit boolean')
        self.prompt_cache_enabled = prompt_cache and self.base_url in {
            'https://api.openai.com/v1', 'http://127.0.0.1:18765/v1'}
        self.role_models = None
        if role_reasoning_efforts is not None and (
                not isinstance(role_reasoning_efforts,dict) or
                any(role not in {'idea_generator','experiment_manager','developer','code_reviewer',
                                 'performance_analyst','researcher','literature_researcher','visualization_agent','planner'}
                    or not isinstance(effort,str) or effort not in {'low','medium','high','max'}
                    for role,effort in role_reasoning_efforts.items())):
            raise ValueError('Invalid role reasoning effort policy')
        self.role_reasoning_efforts = dict(role_reasoning_efforts or {})

        self.model = os.environ.get("LLM_MODEL", "glm-5.3")
        self.request_limit, self.timeout, self.max_retries = (None if unrestricted else request_limit), timeout, max_retries
        self.streaming = streaming
        if not (unrestricted and stream_wire_limit_bytes is None) and (type(stream_wire_limit_bytes) is not int or not 8*1024*1024 <= stream_wire_limit_bytes <= 32*1024*1024):
            raise ValueError('Stream wire limit must be between 8 and 32 MiB')
        self.stream_wire_limit_bytes = stream_wire_limit_bytes
        if type(retry_stream_disconnects) is not bool:
            raise ValueError('retry_stream_disconnects must be boolean')
        self.retry_stream_disconnects = retry_stream_disconnects
        if not isinstance(retry_http_statuses, (list, tuple)) or any(type(s) is not int or s not in {502, 503, 504} for s in retry_http_statuses):
            raise ValueError('Only explicit transient gateway statuses 502, 503 and 504 can be retried')
        self.retry_http_statuses = tuple(sorted(set(retry_http_statuses)))
        if reasoning_effort not in {None, 'low', 'medium', 'high', 'max'}:
            raise ValueError('Unsupported reasoning effort')
        if max_output_tokens is not None and (type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 131072):
            raise ValueError('Output token limit must be an integer between 1 and 131072')
        self.reasoning_effort, self.max_output_tokens = reasoning_effort, max_output_tokens
        if not (unrestricted and generation_timeout is None) and (not isinstance(generation_timeout, (int, float)) or not 0 < generation_timeout <= 600):
            raise ValueError('Generation timeout must be finite and between zero and 600 seconds')
        self.generation_timeout = generation_timeout
        self._transport_state = threading.local()
        # A private standard urllib opener makes the recorded proxy configuration
        # the one actually used; do not change process/global proxy settings.
        self._proxy_config = getproxies()
        self._opener = build_opener(ProxyHandler(self._proxy_config))
        # The recoverable server-local relay and the provider use ordered deadlines.
        max_socket_timeout = 900 if unrestricted and self.base_url == 'http://127.0.0.1:18765/v1' else 300
        if (request_limit is not None and (type(request_limit) is not int or request_limit < 0)) or not 0 < timeout <= max_socket_timeout or not 0 <= max_retries <= 3:
            raise ValueError(f"Request limit must be nonnegative, timeout <={max_socket_timeout} seconds, and retries between zero and three")
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.RLock()
        self._role_budget: RoleBudget | None = None
        # Optional controller hook; bind before use. Default behavior is unchanged.
        self.transport_pause_handler = None
        self._active_request_calls = 0
        self._pause_request_owner = None
        self._pause_request_thread = None
        self._pause_checkpoint_active = False
        self.records: list[dict] = []
        if self.log_path and self.log_path.exists():
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(lines):
                if line.strip():
                    try:
                        self.records.append(json.loads(line))
                    except json.JSONDecodeError:
                        if index != len(lines) - 1:
                            raise ValueError("Corrupted request ledger before its final interrupted line") from None
                        # Conservatively count the interrupted write as a possible request.
                        self.records.append({"event": "request_start", "request_id": "interrupted_ledger_write", "role": "unknown"})
                        repaired = self.log_path.with_suffix(self.log_path.suffix + ".recovered")
                        with repaired.open("w", encoding="utf-8") as stream:
                            stream.write("".join(json.dumps(item, sort_keys=True) + "\n" for item in self.records))
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(repaired, self.log_path)
        # No external tracing without an explicit future policy implementation.
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"

    @property
    def configured(self) -> bool:
        return bool(self._key)

    @property
    def request_count(self) -> int:
        return sum(r["event"] == "request_start" for r in self.records)

    def summary(self) -> dict:
        finished = {r["request_id"] for r in self.records if r["event"] == "request_end" and r.get("completion") != "unknown"}
        unknown = [r["request_id"] for r in self.records if r["event"] == "request_start" and r["request_id"] not in finished]
        tokens = {}
        for row in self.records:
            for k, v in row.get("usage", {}).items():
                if isinstance(v, (int, float)):
                    tokens[k] = tokens.get(k, 0) + v
        return {"request_count": self.request_count, "request_limit": self.request_limit,
                "reported_token_usage": tokens, "unknown_completion": unknown,
                **({'prompt_cache_usage': prompt_cache_usage(self.records)} if self.prompt_cache_enabled else {}),
                "monetary_cost": None, "pricing_configured": False,
                "retry_note": "Network retries can duplicate remote work and cost; every attempt consumes the shared budget"}

    def _record(self, record: dict):
        with self._lock:
            self.records.append(record)
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())

    @contextmanager
    def role_budget(self, role: str, *, max_requests: int | None, timeout_seconds: float | None, unrestricted: bool = False):
        """Wrap the entire model stage, including its outer session retries.

        Shared state (not thread-local state) also bounds requests dispatched by
        a graph's worker threads. Overlapping scopes on one Provider are rejected
        rather than silently resetting the active allowance.
        """
        budget = RoleBudget(role, max_requests=max_requests, timeout_seconds=timeout_seconds, unrestricted=unrestricted)
        with self._lock:
            if self._role_budget is not None:
                raise ValueError('A Provider already has an active role budget')
            self._role_budget = budget
            self._record({'event': 'role_budget_start', 'role_budget': budget.snapshot()})
        outcome = 'completed'
        try:
            yield budget
            self._check_role_budget()
        except BaseException as exc:
            outcome = exc.category if isinstance(exc, ProviderError) else 'failed'
            raise
        finally:
            with self._lock:
                self._role_budget = None
                self._record({'event': 'role_budget_end', 'outcome': outcome,
                              'role_budget': budget.snapshot()})

    def role_budget_snapshot(self) -> dict | None:
        """Inspect the active role allowance without charging or enforcing it.

        The detached snapshot is safe to read from graph worker threads. It may
        describe an exhausted allowance; only request/role exit checks enforce
        limits. A snapshot is observation, never a reservation for a new request.
        """
        with self._lock:
            return self._role_budget.snapshot() if self._role_budget is not None else None

    @contextmanager
    def suspend_role_budget(self):
        """Freeze the same allowance only during a serial controller wait.

        Never hold Provider._lock while waiting. During an active request this
        API is restricted to its checkpoint; another thread or live transport
        cannot suspend the shared clock.
        """
        manager = None
        with self._lock:
            if self._active_request_calls and not (
                    self._active_request_calls == 1 and self._pause_checkpoint_active
                    and self._pause_request_thread == threading.get_ident()):
                raise RuntimeError('Role suspension requires the serial transport checkpoint')
            budget = self._role_budget
            if budget is not None:
                manager = budget.suspend()
                manager.__enter__()
        try:
            yield budget
        finally:
            if manager is not None:
                with self._lock:
                    # Always thaw on discard/error; the manager never suppresses exceptions.
                    manager.__exit__(None, None, None)

    def _transport_pause_checkpoint(self, context):
        handler = self.transport_pause_handler
        if handler is None:
            return
        if not callable(handler):
            raise ValueError('Transport pause handler must be a controller callback or None')
        with self._lock:
            if (self._active_request_calls != 1 or self._pause_request_thread != threading.get_ident()
                    or self._pause_checkpoint_active):
                raise ProviderError('transport_pause_concurrency', 'Transport pause supports only one serial request')
            self._pause_checkpoint_active = True
        try:
            return handler(context)
        finally:
            with self._lock:
                self._pause_checkpoint_active = False

    def _pause_context(self, *, event, role, logical_id, attempt, request_id=None,
                       category=None, phase='before_physical_request', completion=None, diagnostic=None):
        diagnostic = diagnostic or {}
        snapshot = self.role_budget_snapshot()
        context = {'event': event, 'category': category, 'phase': phase,
                   'completion': completion, 'request_id': request_id,
                   'logical_request_id': logical_id, 'role': role,
                   'role_budget_id': snapshot['id'] if snapshot is not None else None,
                   'attempt': attempt, 'relay_target': self.base_url == 'http://127.0.0.1:18765/v1',
                   'exception_classes': list(diagnostic.get('exception_classes') or ()),
                   'http_status': diagnostic.get('http_status'),
                   'timeout_kind': diagnostic.get('transport_observation', {}).get('timeout_kind')}
        context['is_quota_exhausted'] = diagnostic.get('transport_observation', {}).get('api_quota_exhausted') is True
        context['is_relay_outage'] = is_local_relay_outage(context)
        # A manual continuation must still fit the original finite request/time budget.
        context['is_generation_timeout'] = is_generation_timeout(context)
        context['generation_pause_eligible'] = bool(
            self.unrestricted and context['is_generation_timeout'] and snapshot is not None
            and snapshot['remaining_seconds'] is not None and snapshot['remaining_seconds'] > 0
            and snapshot['max_requests'] is not None and snapshot['requests'] < snapshot['max_requests']
            and (self.request_limit is None or self.request_count < self.request_limit))
        return context

    def _check_role_budget(self, *, for_request=False, delay_seconds=0.0):
        with self._lock:
            budget = self._role_budget
            if budget is not None:
                try:
                    budget.check(for_request=for_request, delay_seconds=delay_seconds)
                except RoleBudgetExceeded as exc:
                    raise ProviderError(exc.category, str(exc),
                                        diagnostic={'role_budget': budget.snapshot()}) from None
            return budget

    def _socket_timeout(self, upper_bound=None):
        budget = self._check_role_budget()
        timeout = self.timeout if upper_bound is None else min(self.timeout, upper_bound)
        if budget is not None and budget.remaining_seconds is not None:
            timeout = min(timeout, budget.remaining_seconds)
        return max(timeout, 1e-6)

    def _bound_response_read(self, response, upper_bound=None):
        timeout = self._socket_timeout(upper_bound)
        # Standard urllib HTTPS responses expose their socket through fp.raw.
        # Do not claim enforcement when another transport hides it.
        applied = False
        for path in (('fp', 'raw', '_sock'), ('fp', '_sock'), ('_sock',), ('sock',)):
            target = response
            for name in path:
                target = getattr(target, name, None)
            if callable(getattr(target, 'settimeout', None)):
                target.settimeout(timeout)
                applied = True
                break
        stats = self._transport_state.stats
        stats['read_socket_timeout_seconds'] = timeout
        stats['read_socket_timeout_applied'] = applied

    def _transport(self, payload: dict) -> dict:
        request = Request(self.base_url + "/responses", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"}, method="POST")
        with self._opener.open(request, timeout=self._socket_timeout()) as response:
            stats = self._transport_state.stats
            stats['headers_seconds'] = time.monotonic() - self._transport_state.started
            headers = getattr(response, 'headers', {}) or {}
            stats['response_headers'] = self._safe_response_headers(headers)
            retry_after = retry_after_seconds(headers.get('Retry-After'))
            if retry_after is not None:
                stats['retry_after_seconds'] = retry_after
            if payload.get('stream'):
                content_type = response.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
                if content_type != 'text/event-stream':
                    raise StreamProtocolError('Streaming request did not receive text/event-stream')
                return read_response_stream(response, stats, seconds=self.generation_timeout, limit=self.stream_wire_limit_bytes,
                                            before_read=lambda remaining: self._bound_response_read(response, remaining),
                                            **({"event_limit": None} if self.unrestricted else {}))
            # read(n) and readline(n) can repeatedly refill an internal buffer.
            # read1 permits a clock/socket-bound check between response chunks.
            chunks, used, limit = [], 0, None if self.unrestricted else 8 * 1024 * 1024
            while True:
                self._bound_response_read(response)
                chunk = response.read1(65536 if limit is None else min(65536, limit - used + 1))
                self._check_role_budget()
                if not chunk:
                    break
                chunks.append(chunk)
                used += len(chunk)
                stats['response_bytes'] = used
                if limit is not None and used > limit:
                    raise ProviderError("model_output", "Response exceeds bounded size")
            return json.loads(b''.join(chunks))

    def _retained_relay_response(self, observed):
        """Read one completed result from the authenticated local relay after resume."""
        relay_id = observed.get('x-relay-request-id', '')
        upstream_id = observed.get('x-request-id', '')
        if (self.base_url != 'http://127.0.0.1:18765/v1'
                or not re.fullmatch(r'[a-f0-9]{32}', relay_id)
                or not re.fullmatch(r'[A-Za-z0-9_.-]{1,160}', upstream_id)
                or observed.get('content-type', '').split(';', 1)[0].strip().lower() != 'text/event-stream'):
            return None

        # The job store authenticates the original bearer. Use the fixed loopback
        # listener directly so a redirect or environment proxy cannot receive it.
        limit = 64 * 1024 * 1024
        if self.stream_wire_limit_bytes is not None:
            limit = min(limit, self.stream_wire_limit_bytes)
        deadline = time.monotonic() + 45
        body = io.BytesIO()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            conn = http.client.HTTPConnection('127.0.0.1', 18766, timeout=self._socket_timeout(min(remaining, 6)))
            try:
                offset = body.tell()
                conn.request('GET', f'/relay-jobs/{relay_id}?offset={offset}',
                             headers={'Authorization': 'Bearer ' + self._key})
                with conn.getresponse() as response:
                    if (response.status != 200
                            or response.getheader('X-Job-State') != 'complete'
                            or response.getheader('X-Job-Offset') != str(offset)
                            or response.getheader('X-Job-Status') != '200'
                            or response.getheader('X-Job-x-request-id') != upstream_id
                            or (response.getheader('X-Job-Content-Type') or '').split(';', 1)[0].strip().lower() != 'text/event-stream'):
                        return None
                    length = response.getheader('Content-Length', '')
                    if not length.isascii() or not length.isdecimal() or len(length)>6:
                        return None
                    size = int(length)
                    if size > 65536 or offset + size > limit:
                        return None
                    chunk = response.read(size + 1)
                    if len(chunk) != size:
                        return None
                    body.write(chunk)
            except (OSError, http.client.HTTPException):
                return None
            finally:
                conn.close()
            if size < 65536:
                break
        body.seek(0)
        stats = {}
        try:
            data = read_response_stream(body, stats, seconds=self.generation_timeout,
                                        limit=limit, before_read=lambda _: self._check_role_budget(),
                                        **({'event_limit': None} if self.unrestricted else {}))
            if stats.get('last_event') != 'response.completed' or data.get('status') != 'completed':
                return None
            result = parse_response(data)
        except (ProviderError, StreamProtocolError, ValueError):
            self._check_role_budget()
            return None
        self._check_role_budget()
        return data, result, stats

    def _safe_response_headers(self, headers):
        allowed = {}
        for name in ('x-request-id', 'x-relay-request-id', 'request-id', 'x-correlation-id', 'cf-ray', 'server', 'content-type'):
            value = headers.get(name) if headers else None
            if value and re.fullmatch(r'[A-Za-z0-9_.:/;= +\-]{1,160}', value) and self._key not in value:
                allowed[name] = value
        return allowed

    def request_metadata(self, payload):
        endpoint = self.base_url + '/responses'
        parsed = urlsplit(endpoint)
        selected = self._proxy_config.get(parsed.scheme)
        bypass = bool(parsed.hostname and proxy_bypass(parsed.hostname))
        return {'endpoint': safe_address(endpoint, include_path=True, secret=self._key),
                'transport': 'urllib.request.OpenerDirector.open (standard handlers)', 'streaming': self.streaming,
                'timeouts': {'socket_seconds': self.timeout, 'connect_read_write': 'shared socket timeout',
                             'pool': 'not supported', 'total_deadline': 'not supported',
                             'stream_generation_seconds': self.generation_timeout if self.streaming else None,
                             'generation_enforcement': 'checks around read1 chunks; exposed response socket '
                                                       'uses remaining time; DNS/urllib framing are not a hard deadline'},
                'reasoning_effort': payload.get('reasoning',{}).get('effort'), 'max_output_tokens': self.max_output_tokens,
                'response_limit_bytes': None if self.unrestricted else 8 * 1024 * 1024,
                'stream_wire_limit_bytes': self.stream_wire_limit_bytes if self.streaming else None,
                'stream_event_limit_bytes': None if self.unrestricted else 8 * 1024 * 1024 if self.streaming else None,
                'provider_max_retries': self.max_retries, 'sdk_retries': 0,
                'retry_http_statuses': list(self.retry_http_statuses),
                'relay_acknowledged_retry_http_statuses': [520] if self.transport_pause_handler is not None else [],
                'retry_stream_disconnects': self.retry_stream_disconnects,
                'proxy': {'source': 'urllib getproxies/proxy_bypass in current process',
                          'bypassed': bypass, 'selected': safe_address(selected, secret=self._key) if selected and not bypass else None},
                'message_count': len(payload['input']) if isinstance(payload['input'], list) else 1,
                'tool_count': len(payload.get('tools', []))}

    def request(self, inputs: list[dict] | str, *, instructions: str = "", tools: list[dict] | None = None,
                role: str = "worker", tool_choice: Any = None, task: str | None = None,
                stage: str | None = None, request_instruction_prefix=None,
                prompt_cache_session=None, request_tail_instructions="") -> ModelResponse:
        pause_owner = None
        with self._lock:
            if self.transport_pause_handler is not None or self._pause_request_owner is not None:
                if self._active_request_calls:
                    raise ProviderError('transport_pause_concurrency', 'Transport pause supports only one serial request')
                pause_owner = object()
                self._pause_request_owner = pause_owner
                self._pause_request_thread = threading.get_ident()
            self._active_request_calls += 1
        try:
            if not self.configured:
                raise ProviderError("authentication", "LLM_API_KEY is missing")
            if request_instruction_prefix is not None and not callable(request_instruction_prefix):
                raise ValueError('Request instruction prefix must be a controller callback')
            cache_session = prompt_cache_session
            if cache_session is not None and (not isinstance(cache_session, PromptCacheSession)
                    or cache_session.provider is not self or cache_session.role != role
                    or not self.prompt_cache_enabled):
                raise ValueError('Invalid controller-owned cache session')
            if not isinstance(request_tail_instructions, str) or (request_tail_instructions and cache_session is None):
                raise ValueError('Trailing controller instructions require cache layout')
            primary_roles = {'idea_generator', 'experiment_manager', 'performance_analyst',
                             'researcher', 'literature_researcher', 'code_reviewer', 'planner',
                             'capability_primary_native', 'capability_primary_json_action'}
            tier = 'primary' if role in primary_roles else 'secondary'
            requested_model = self.role_models[tier] if self.role_models else self.model
            payload = {"model": requested_model, "input": inputs, "stream": self.streaming, "store": False}
            effective_effort = self.role_reasoning_efforts.get(role,self.reasoning_effort)
            if effective_effort is not None:
                payload['reasoning'] = {'effort': effective_effort}
            if self.max_output_tokens is not None:
                payload['max_output_tokens'] = self.max_output_tokens
            if instructions:
                payload["instructions"] = instructions
            if tools:
                payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
            from .worker_context import request_characters
            context_inputs,image_transport = _vision_context(inputs,role)
            input_characters = request_characters(context_inputs, instructions, tools)+(image_transport['reserved_context_characters'] if image_transport else 0)
            if self.max_input_characters is not None and input_characters > self.max_input_characters:
                diagnostic = {'input_characters': input_characters, 'maximum_characters': self.max_input_characters,
                              'phase': 'context_preflight', 'scientific_measurement': False}
                self._record({'event': 'context_preflight_rejected', 'role': role, **diagnostic})
                raise ProviderError('context_budget', 'Request exceeds local context transport limit; no model request was sent',
                                    diagnostic=diagnostic)
            logical_id = uuid.uuid4().hex
            task = task or ('planning' if role == 'planner' else role)
            stage = stage or ('plan' if role == 'planner' else 'capability' if role.startswith('capability_') else role)
            metadata = self.request_metadata(payload)
            if image_transport:metadata['vision_transport']=image_transport
            if self.role_models:
                metadata["model_tier"] = tier
            metadata['context_transport'] = {'input_characters': input_characters, 'maximum_characters': self.max_input_characters,
                                             'unit': 'Unicode characters, conservative transport guard; not exact model tokens'}
            original_payload = dict(payload)
            compact_output_retry = False
            recovery_kind, initial_cap, recovery_cap = _OUTPUT_LIMIT_RECOVERY.get(role, ('', None, None))
            retry_field = f'explicit_{recovery_kind}_output_retry'
            cap_field = f'one_time_{recovery_kind}_output_retry_cap'
            for attempt in count():
                if self.transport_pause_handler is not None:
                    self._transport_pause_checkpoint(self._pause_context(
                        event='before_physical_request', role=role, logical_id=logical_id, attempt=attempt))
                with self._lock:
                    budget = self._check_role_budget(for_request=True)
                    if self.request_limit is not None and self.request_count >= self.request_limit:
                        raise ProviderError("budget", "Shared model request limit exhausted")
                    wire_base = original_payload
                    recovery_instruction = ""
                    if compact_output_retry:
                        wire_base = dict(original_payload, max_output_tokens=recovery_cap)
                        recovery_instruction = _MANAGER_OUTPUT_RECOVERY_INSTRUCTION
                        if recovery_kind == 'reviewer':
                            recovery_instruction += (' For a review, keep every supported blocker and required field. '
                                                     'Cite a minimal concrete witness for each distinct finding.')
                        elif recovery_kind == 'developer':
                            recovery_instruction += (
                                ' Keep the existing workspace and previously accepted edits. '
                                'If the current schema permits an edit, use the smallest exact source span '
                                'that advances the implementation. Do not replace an entire file in one edit. '
                                'Make further focused edits in later allowed calls. '
                                'If submission is required now, use the existing draft and include every required field.'
                            )
                    payload = dict(wire_base)
                    metadata['max_output_tokens'] = payload.get('max_output_tokens')
                    prefix = ""
                    if request_instruction_prefix is not None:
                        # Rebuild the callback prefix for each charged attempt.
                        prefix = request_instruction_prefix(budget.snapshot() if budget is not None else None)
                        if not isinstance(prefix, str):
                            raise ValueError('Request instruction prefix must return text')
                    if request_instruction_prefix is not None or recovery_instruction:
                        final_instructions = prefix + instructions + recovery_instruction
                        final_characters = request_characters(context_inputs, final_instructions, tools)+(image_transport['reserved_context_characters'] if image_transport else 0)
                        if self.max_input_characters is not None and final_characters > self.max_input_characters:
                            diagnostic = {'input_characters': final_characters,
                                'maximum_characters': self.max_input_characters,
                                'phase': 'context_preflight', 'scientific_measurement': False}
                            self._record({'event': 'context_preflight_rejected', 'role': role, **diagnostic})
                            raise ProviderError('context_budget', 'Request exceeds local context transport limit; no model request was sent',
                                                diagnostic=diagnostic)
                        if final_instructions:
                            payload['instructions'] = final_instructions
                        else:
                            payload.pop('instructions', None)
                        metadata['context_transport'] = {**metadata['context_transport'],
                                                         'input_characters': final_characters}
                    if cache_session is not None:
                        payload, layout = cache_session.layout(wire_base,
                            prefix + request_tail_instructions + recovery_instruction, role=role)
                        cache_context, cache_images = _vision_context(payload['input'], role)
                        final_characters = request_characters(cache_context, '', tools) + (
                            cache_images['reserved_context_characters'] if cache_images else 0)
                        if self.max_input_characters is not None and final_characters > self.max_input_characters:
                            diagnostic = {'input_characters': final_characters,
                                'maximum_characters': self.max_input_characters,
                                'phase': 'context_preflight', 'scientific_measurement': False}
                            self._record({'event': 'context_preflight_rejected', 'role': role, **diagnostic})
                            raise ProviderError('context_budget', 'Cache request exceeds local context transport limit; no model request was sent',
                                                diagnostic=diagnostic)
                        metadata['prompt_cache_layout'] = layout
                        metadata['message_count'] = len(payload['input'])
                        metadata['context_transport'] = {**metadata['context_transport'],
                                                         'input_characters': final_characters}
                    if budget is not None:
                        budget.requests += 1
                        metadata['role_budget'] = budget.snapshot()
                    request_id = uuid.uuid4().hex
                    self._record({"event": "request_start", "request_id": request_id, "role": role,
                                  "task": task, "stage": stage, 'logical_request_id': logical_id,
                                  "attempt": attempt, "timestamp": time.time(), "requested_model": requested_model,
                                  **metadata})
                started = time.monotonic()
                self._transport_state.stats = {}
                self._transport_state.started = started
                category, result, status, data, failure = None, None, None, None, None
                phase, request_bytes = 'serialize', None
                try:
                    request_bytes = len(json.dumps(payload).encode())
                    phase = 'transport'
                    data = self._transport(payload)
                    if cache_session is not None:
                        self._transport_state.stats['prompt_cache_diagnostics'] = cache_session.observe(data)
                    phase = 'parse'
                    if isinstance(data, dict) and data.get('status') == 'failed':
                        self._transport_state.stats['terminal_response_status'] = 'failed'
                        remember_api_error(self._transport_state.stats, data.get('error'))
                        if self._transport_state.stats.get('api_quota_exhausted'):
                            raise ProviderError('quota', 'API credits or quota exhausted')
                    result = parse_response(data)
                    self._check_role_budget()
                except Exception as exc:
                    failure = exc
                    result = None
                    # A timeout/network exception may arrive precisely at the role
                    # deadline. It must not start a fresh ordinary transport retry.
                    try:
                        self._check_role_budget()
                    except ProviderError as budget_error:
                        budget_error.original_exception = exc
                        failure = budget_error
                    if isinstance(exc, HTTPError):
                        try:
                            raw = exc.read(65537)
                            if len(raw) <= 65536:
                                body = json.loads(raw)
                                if isinstance(body, dict):
                                    remember_api_error(self._transport_state.stats, body.get('error'))
                        except Exception:
                            pass
                    status = exc.code if isinstance(exc, HTTPError) else None
                    category = classify_error(failure, phase)
                    if isinstance(exc, StreamGenerationTimeout):
                        self._transport_state.stats['timeout_kind'] = 'generation_deadline'
                    elif category == 'timeout':
                        self._transport_state.stats['timeout_kind'] = 'socket_or_transport'
                    if category == 'role_deadline':
                        self._transport_state.stats['timeout_kind'] = 'role_deadline'
                    if isinstance(exc, HTTPError):
                        self._transport_state.stats['response_headers'] = self._safe_response_headers(exc.headers)
                chain = exception_chain(failure) if failure else []
                diagnostic = {**metadata, 'task': task, 'stage': stage, 'role': role, 'request_id': request_id,
                              'logical_request_id': logical_id, 'attempt': attempt, 'phase': phase,
                              'exception_classes': [type(e).__name__ for e in chain], 'http_status': status,
                              'exception_frames': [[{'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
                                                    for f in traceback.extract_tb(e.__traceback__)] for e in chain],
                              'os_error_numbers': [e.errno for e in chain if isinstance(getattr(e, 'errno', None), int)],
                              'elapsed_seconds': time.monotonic() - started, 'request_bytes': request_bytes,
                              'transport_observation': self._transport_state.stats}
                if self._role_budget is not None:
                    diagnostic['role_budget'] = self._role_budget.snapshot()
                uncertain = (category in {'network', 'timeout', 'protocol', 'tls'} or
                             (category == 'role_deadline' and phase == 'transport') or
                             (self.streaming and failure is not None and status is None and data is None) or
                             (status is not None and status >= 500) or (category == 'application' and phase == 'transport'))
                definitely_not_sent = (phase == 'serialize' or _initial_direct_connection_refused(
                    self, failure, phase=phase, status=status, data=data, metadata=metadata))
                completion = 'not_sent' if definitely_not_sent else 'unknown' if uncertain else 'received'
                exhausted = self.request_limit is not None and self.request_count >= self.request_limit
                quota_observed = self._transport_state.stats.get('api_quota_exhausted', False)
                overload_delay = None
                if (attempt == 0 and self.max_retries > 0 and not exhausted and not quota_observed
                        and completion == 'received' and phase == 'parse' and category == 'upstream_response_failed'
                        and is_explicit_stream_overload(data, self._transport_state.stats)):
                    requested_delay = self._transport_state.stats.get('retry_after_seconds', 0.0)
                    if requested_delay <= MAX_OVERLOAD_RETRY_DELAY_SECONDS:
                        if self.unrestricted and self.base_url == 'http://127.0.0.1:18765/v1':
                            # A complete service-overload event allows one retry.
                            # Leave time for upstream to recover before the retry,
                            # even when a stream carries no Retry-After header.
                            cooldown = 45.0 + 5.0 * random.random()
                        else:
                            cooldown = 2.0 + random.random()
                        delay = max(requested_delay, cooldown)
                        try:
                            self._check_role_budget(for_request=True, delay_seconds=delay)
                        except ProviderError:
                            pass
                        else:
                            overload_delay = delay
                            diagnostic['one_time_overload_retry_delay_seconds'] = delay
                observation = self._transport_state.stats
                incomplete = data.get('incomplete_details') if isinstance(data, dict) else None
                explicit_output_limit = (
                    isinstance(incomplete, dict) and incomplete.get('reason') == 'max_output_tokens'
                    and data.get('status') == 'incomplete' and observation.get('last_event') == 'response.incomplete'
                )
                if explicit_output_limit:
                    observation['incomplete_reason'] = 'max_output_tokens'
                schedule_compact_retry = (
                    explicit_output_limit and attempt == 0 and self.unrestricted and self.max_retries > 0
                    and recovery_kind and category == 'model_output' and phase == 'parse'
                    and completion == 'received' and metadata['max_output_tokens'] == initial_cap
                    and not exhausted and not quota_observed
                )
                if schedule_compact_retry:
                    try:
                        remaining = self._check_role_budget(for_request=True, delay_seconds=0.25)
                    except ProviderError:
                        schedule_compact_retry = False
                    else:
                        schedule_compact_retry = remaining is not None and remaining.role == role
                if schedule_compact_retry:
                    diagnostic[cap_field] = recovery_cap
                self._record({"event": "request_end", "request_id": request_id, "role": role,
                              "latency_seconds": time.monotonic() - started, "category": category,
                              "http_status": status, "returned_model": data.get("model") if isinstance(data, dict) else None,
                              "usage": (data.get("usage") or {}) if isinstance(data, dict) else {},
                              "completion": completion,
                              'diagnostic': diagnostic})
                if result is not None:
                    return result
                authorized_relay_retry = False
                authorized_generation_retry = False
                authorized_quota_retry = False
                if self.transport_pause_handler is not None:
                    pause_context = self._pause_context(
                        event='request_failed', role=role, logical_id=logical_id, attempt=attempt,
                        request_id=request_id, category=category, phase=phase,
                        completion=completion, diagnostic=diagnostic)
                    resumed = self._transport_pause_checkpoint(pause_context)
                    authorized_quota_retry = pause_context['is_quota_exhausted'] and resumed is True
                    # Each authorized relay recovery grants this physical retry.
                    # Other errors still use the ordinary transport retry policy.
                    authorized_relay_retry = (
                        self.unrestricted and pause_context['is_relay_outage'] and resumed is True
                    )
                    authorized_generation_retry = (
                        pause_context['generation_pause_eligible'] and resumed is True
                    )
                if authorized_relay_retry and not quota_observed and self.streaming and phase == 'transport':
                    recovered = self._retained_relay_response(observation.get('response_headers', {}))
                    if recovered is not None:
                        received, parsed, stats = recovered
                        if cache_session is not None:
                            stats['prompt_cache_diagnostics'] = cache_session.observe(received)
                        self._record({'event': 'retained_response_recovered', 'logical_request_id': logical_id,
                                      'request_id': request_id, 'role': role, 'stage': stage,
                                      'upstream_request_id': observation['response_headers']['x-request-id'],
                                      'relay_job_id': observation['response_headers']['x-relay-request-id'],
                                      'new_model_posts': 0, 'returned_model': received.get('model'),
                                      'usage': received.get('usage') or {}, 'transport_observation': stats})
                        return parsed
                disconnected = isinstance(failure, StreamDisconnected) and self.retry_stream_disconnects
                retryable = category == 'network' or (phase == 'transport' and (status in self.retry_http_statuses or (status == 520 and self.transport_pause_handler is not None) or disconnected))
                # An explicit credit/quota rejection must not cause a retry,
                # including when its following terminal envelope was not received.
                ordinary_retry = (schedule_compact_retry or overload_delay is not None
                                  or retryable and attempt < self.max_retries and not quota_observed)
                authorized_relay_retry = authorized_relay_retry and not quota_observed
                authorized_generation_retry = authorized_generation_retry and not quota_observed
                if exhausted or not (authorized_relay_retry or authorized_generation_retry or authorized_quota_retry or ordinary_retry):
                    detail = ('API credits or quota exhausted; restore API availability before retrying'
                              if category == 'quota' and quota_observed else
                              f'HTTP {status}' if status is not None else 'Model request failed')
                    raise ProviderError(category or "model_output", detail + '; safe diagnostics retained in request ledger',
                                        diagnostic=diagnostic, original_exception=failure) from None
                backoff = 2 ** min(attempt, 2)
                delay = 2 * backoff if status is not None or disconnected or authorized_relay_retry else 0.25 * backoff
                if overload_delay is not None:
                    delay = overload_delay
                self._check_role_budget(for_request=True, delay_seconds=delay)
                retry_record = {'event': 'retry_scheduled', 'logical_request_id': logical_id,
                                'after_request_id': request_id, 'next_attempt': attempt + 1,
                                'http_status': status, 'delay_seconds': delay,
                                'note': ('Previous attempt was not sent; retry still consumes shared budget'
                                         if completion == 'not_sent' else
                                         'Previous remote completion remains unknown; retry consumes shared budget')}
                if overload_delay is not None:
                    retry_record['explicit_terminal_overload_retry'] = True
                    retry_record['note'] = 'Previous request received explicit model overload; retry consumes shared budget'
                if schedule_compact_retry:
                    retry_record[retry_field] = True
                    retry_record['max_output_tokens'] = recovery_cap
                    retry_record['note'] = 'Received terminal output-limit response; retry consumes the existing budget'
                if authorized_relay_retry:
                    retry_record['authorized_relay_resume'] = True
                if authorized_quota_retry:
                    retry_record['authorized_quota_resume'] = True
                    retry_record['note'] = 'Explicit manual continuation after quota hold; original completion and request charges retained'
                if authorized_generation_retry:
                    retry_record['authorized_generation_resume'] = True
                self._record(retry_record)
                compact_output_retry = compact_output_retry or schedule_compact_retry
                time.sleep(delay)
        finally:
            with self._lock:
                self._active_request_calls -= 1
                if pause_owner is not None and self._pause_request_owner is pause_owner:
                    self._pause_request_owner = None
                    self._pause_request_thread = None

    def capability_check(self, allow_json_fallback: bool = True) -> dict:
        if not self.role_models:
            return self._probe_backend('capability', self.tool_backend, allow_json_fallback)

        start = self.request_count
        checks = {}
        def probe(tier, backend):
            prefix = 'capability_primary' if tier == 'primary' else 'capability'
            result = self._probe_backend(prefix, backend, allow_json_fallback)
            checks[tier] = {'model': self.role_models[tier], **result}
            return result

        primary = probe('primary', self.tool_backend)
        result = primary
        failed_tier = 'primary'
        if primary['supported']:
            if self.role_models['primary'] == self.role_models['secondary']:
                checks['secondary'] = {**checks['primary'], 'reused_from': 'primary', 'requests': 0}
            else:
                # The worker uses one backend for the lane. If primary needed JSON,
                # probe secondary on JSON directly. Otherwise auto may still fall back.
                backend = 'json_action' if primary['backend'] == 'json_action' else self.tool_backend
                result = probe('secondary', backend)
                failed_tier = 'secondary'
                if result['supported'] and result['backend'] != primary['backend']:
                    # Secondary needed JSON; verify primary can actually use it too.
                    result = probe('primary', 'json_action')
                    checks['primary']['previous_probe'] = primary
                    failed_tier = 'primary'
        report = {**result, 'tier_checks': checks, 'requests': self.request_count - start}
        if not result['supported']:
            report['failed_tier'] = failed_tier
        return report

    def _probe_backend(self, role_prefix, backend, allow_json_fallback) -> dict:
        if not self.configured:
            return {"supported": False, "backend": None, "reason": "LLM_API_KEY is missing", "category": "authentication", "requests": 0}
        start = self.request_count
        nonce = uuid.uuid4().hex
        function = {"type": "function", "name": "local_echo", "description": "Return the supplied string unchanged.",
                    "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"], "additionalProperties": False}}
        prompt = "Call local_echo with value '" + nonce + "', then return exactly the tool result as final text."
        native_failure = {}
        if backend != "json_action":
            try:
                first = self.request(prompt, tools=[function], tool_choice={"type": "function", "name": "local_echo"}, role=role_prefix + '_native')
                if len(first.tool_calls) != 1 or first.tool_calls[0]["name"] != "local_echo" or first.tool_calls[0]["args"] != {"value": nonce}:
                    raise ProviderError("unsupported_capability", "Native action was not followed")
                tool_result = first.tool_calls[0]["args"]["value"]  # actual harmless local tool execution
                follow = [{"role": "user", "content": prompt}] + first.output + [{"type": "function_call_output", "call_id": first.tool_calls[0]["id"], "output": tool_result}]
                final = self.request(follow, tools=[function], role=role_prefix + '_native')
                if final.tool_calls or final.text.strip() != nonce:
                    raise ProviderError("unsupported_capability", "Native tool return was not consumed")
                return {"supported": True, "backend": "native", "roundtrip": "local_echo_verified", "requests": self.request_count - start,
                        "streaming": "untested", "vision": "untested", "structured_outputs": "untested"}
            except ProviderError as exc:
                native_error = exc.category
                if backend == "native" or not allow_json_fallback or native_error not in {"unsupported_capability", "model_output"}:
                    return {"supported": False, "backend": None, "category": native_error, "reason": str(exc), "requests": self.request_count - start}
                native_failure = {"native_failure": native_error}
        try:
            rule = 'Return one JSON object only: {"tool":"local_echo","arguments":{"value":"STRING"}} or {"final":"STRING"}. After the tool result, return it unchanged in final.'
            first = self.request(prompt, instructions=rule, role=role_prefix + '_json_action')
            action = parse_json_action(first.text)
            if action != {"tool": "local_echo", "arguments": {"value": nonce}}:
                raise ProviderError("unsupported_capability", "JSON tool action was not followed")
            tool_result = action["arguments"]["value"]
            final = self.request([{"role": "user", "content": prompt}, {"role": "assistant", "content": first.text},
                                  {"role": "user", "content": "local_echo returned: " + tool_result}], instructions=rule, role=role_prefix + '_json_action')
            if parse_json_action(final.text) != {"final": nonce}:
                raise ProviderError("unsupported_capability", "JSON tool result was not consumed")
            return {"supported": True, "backend": "json_action", "roundtrip": "local_echo_verified", **native_failure,
                    "requests": self.request_count - start, "vision": "untested", "streaming": "untested", "structured_outputs": "untested"}
        except ProviderError as exc:
            return {"supported": False, "backend": None, **native_failure, "category": exc.category,
                    "reason": str(exc), "requests": self.request_count - start}


# Diagnostic-only evidence for the tested standard-library transport. Capture
# function identities once; altered transports/handlers must remain unknown.
_STANDARD_PROVIDER_TRANSPORT = Provider._transport
_STANDARD_PROVIDER_REQUEST = Provider.request
_STANDARD_OPENER_CLASS = urllib_request.OpenerDirector
_STANDARD_OPENER_OPEN = urllib_request.OpenerDirector.open
_STANDARD_REQUEST_CLASS = urllib_request.Request
_STANDARD_CONNECTION_CLASS = http.client.HTTPConnection
_STANDARD_SOCKET_CLASS = socket.socket
_STANDARD_SOCKET_CONNECT = socket.socket.connect
_STANDARD_CREATE_CONNECTION = socket.create_connection
_DIRECT_OPENER_TEMPLATE = build_opener(ProxyHandler({}))
_STANDARD_HANDLER_TYPES = tuple(type(h) for h in _DIRECT_OPENER_TEMPLATE.handlers)
_REFUSAL_OUTER_CODES = tuple(f.__code__ for f in (
    Provider.request, Provider._transport, urllib_request.OpenerDirector.open,
    urllib_request.OpenerDirector._open, urllib_request.OpenerDirector._call_chain,
    urllib_request.HTTPHandler.http_open, urllib_request.AbstractHTTPHandler.do_open))
_REFUSAL_INNER_CODES = tuple(f.__code__ for f in (
    urllib_request.AbstractHTTPHandler.do_open, http.client.HTTPConnection.request,
    http.client.HTTPConnection._send_request, http.client.HTTPConnection.endheaders,
    http.client.HTTPConnection._send_output, http.client.HTTPConnection.send,
    http.client.HTTPConnection.connect, socket.create_connection, socket.create_connection))


def _direct_opener_shape(opener):
    """Include dispatch tables and callable identities, not merely class names."""
    if type(opener) is not _STANDARD_OPENER_CLASS:
        return None
    if (getattr(opener.open, '__func__', None) is not _STANDARD_OPENER_OPEN or
            any(callable(v) for v in vars(opener).values())):
        return None
    handlers = tuple(opener.handlers)
    if tuple(type(h) for h in handlers) != _STANDARD_HANDLER_TYPES:
        return None
    identities = {id(h): i for i, h in enumerate(handlers)}
    methods = []
    for handler in handlers:
        if handler.parent is not opener:
            return None
        functions = []
        for name in dir(handler):
            if name.startswith('__'):
                continue
            value = getattr(handler, name)
            if callable(value):
                if getattr(value, '__self__', None) is not handler:
                    return None
                functions.append((name, getattr(value, '__func__', None)))
        methods.append(tuple(functions))
    def table(value):
        if type(value) is dict:
            return tuple((key, table(item)) for key, item in value.items())
        if type(value) is list:
            return tuple(table(item) for item in value)
        return identities[id(value)]
    return tuple(methods), tuple(table(getattr(opener, name)) for name in (
        'handle_open', 'handle_error', 'process_request', 'process_response'))


_DIRECT_OPENER_SHAPE = _direct_opener_shape(_DIRECT_OPENER_TEMPLATE)


def _initial_direct_connection_refused(provider, exc, *, phase, status, data, metadata):
    """Prove one initial direct HTTP loopback connect failed before header send.

    Any missing/changed evidence returns False. In particular, errno alone,
    empty response observations, and HTTPConnection's request state are not
    transmission evidence. Inspect frame objects only in memory; never log locals.
    """
    try:
        if (type(provider) is not Provider or phase != 'transport' or status is not None or
                data is not None or type(exc) is not URLError or provider._transport_state.stats):
            return False
        if (getattr(provider._transport, '__func__', None) is not _STANDARD_PROVIDER_TRANSPORT or
                getattr(provider.request, '__func__', None) is not _STANDARD_PROVIDER_REQUEST or
                type(provider._proxy_config) is not dict or provider._proxy_config or
                _DIRECT_OPENER_SHAPE is None or
                _direct_opener_shape(provider._opener) != _DIRECT_OPENER_SHAPE):
            return False
        proxy = metadata.get('proxy')
        if type(proxy) is not dict or 'selected' not in proxy:
            return False
        endpoint = provider.base_url + '/responses'
        address = urlsplit(endpoint)
        if (address.scheme != 'http' or address.hostname != '127.0.0.1' or
                address.username is not None or address.password is not None or
                metadata.get('proxy', {}).get('selected') is not None):
            return False
        refusal = exc.reason
        chain = exception_chain(exc)
        if (type(refusal) is not ConnectionRefusedError or refusal.errno != errno.ECONNREFUSED or
                len(chain) != 2 or chain[0] is not exc or chain[1] is not refusal):
            return False
        outer = tuple(traceback.walk_tb(exc.__traceback__))
        inner = tuple(traceback.walk_tb(refusal.__traceback__))
        if (tuple(frame.f_code for frame, _ in outer) != _REFUSAL_OUTER_CODES or
                tuple(frame.f_code for frame, _ in inner) != _REFUSAL_INNER_CODES):
            return False
        # The inner connect stack alone is also possible after a redirect.
        # The exact outer stack above rules out earlier HTTP responses/re-entry.
        for index, expected in ((4, 'self.send(msg)'), (5, 'self.connect()'), (-1, 'sock.connect(sa)')):
            frame, line = inner[index]
            if linecache.getline(frame.f_code.co_filename, line).strip() != expected:
                return False
        request = outer[1][0].f_locals['request']
        connection = inner[0][0].f_locals['h']
        connect_frame = inner[-1][0]
        sock = connect_frame.f_locals['sock']
        port = address.port or 80
        return bool(
            type(request) is _STANDARD_REQUEST_CLASS and request.full_url == endpoint and
            request.get_method() == 'POST' and type(request.data) is bytes and not request.has_proxy() and
            inner[0][0].f_locals['req'] is request and
            outer[0][0].f_locals['self'] is provider and
            outer[2][0].f_locals['self'] is provider._opener and
            type(connection) is _STANDARD_CONNECTION_CLASS and connection.sock is None and
            connection._tunnel_host is None and connection.host == '127.0.0.1' and connection.port == port and
            connection._create_connection is _STANDARD_CREATE_CONNECTION and
            inner[6][0].f_locals['self'] is connection and
            type(sock) is _STANDARD_SOCKET_CLASS and type(sock).connect is _STANDARD_SOCKET_CONNECT and
            connect_frame.f_locals['address'] == ('127.0.0.1', port) and
            connect_frame.f_locals['sa'] == ('127.0.0.1', port))
    except Exception:
        # Classification must not replace the original operational failure.
        return False
