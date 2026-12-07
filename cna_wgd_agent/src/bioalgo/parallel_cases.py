"""Bounded case execution with deterministic evidence order and resource headroom.

Only independent candidate cases run concurrently. Model stages, sealing, scoring
aggregation and release decisions stay ordered. There is no implicit job retry.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext
import math
import re


def parallel_configuration(config):
    raw = config.get('execution_parallelism', {})
    if not isinstance(raw, dict) or set(raw) - {'max_workers', 'cpu_budget', 'memory_budget_gib'}:
        raise ValueError('Invalid execution_parallelism fields')
    result = {'max_workers': 1, 'cpu_budget': 2, 'memory_budget_gib': 32, **raw}
    for key, upper in [('max_workers', 16), ('cpu_budget', 128), ('memory_budget_gib', 512)]:
        value = result[key]
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError('Invalid execution_parallelism.' + key)
    return result


def memory_gib(value):
    match = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([kmg])', str(value).lower())
    if not match:
        raise ValueError('Explicit k/m/g memory limit required for resource scheduling')
    return float(match[1]) * {'k': 1 / 1024**2, 'm': 1 / 1024, 'g': 1}[match[2]]


def case_workers(configuration, limits):
    """Reserve a matching host-side allowance for preparation and score arrays."""
    cpus = limits.get('cpu_limit', 2)
    ram = memory_gib(limits.get('memory_limit', '6g'))
    if type(cpus) not in (int, float) or not math.isfinite(cpus) or cpus <= 0:
        raise ValueError('Invalid case CPU requirement')
    capacity = min(configuration['max_workers'], int(configuration['cpu_budget'] // cpus),
                   int(configuration['memory_budget_gib'] // (2 * ram)))
    if capacity < 1:
        raise ValueError('Parallel budget cannot fit one case plus host-side memory allowance')
    return capacity


def bounded_map(items, operation, *, max_workers=1, deadline=None, progress=None):
    """Keep at most max_workers tasks in flight; cancel queued work on error.

    Active jobs are drained before propagating errors, preserving their terminal
    receipts. Each operation must bound its external execution timeout itself.
    Results and progress snapshots use source order, never completion order.
    """
    items = list(items)
    if type(max_workers) is not int or not 1 <= max_workers <= 16:
        raise ValueError('Case workers must be an integer in 1..16')
    values = {}
    def record(index, value):
        values[index] = value
        if progress:
            progress([values[i] for i in sorted(values)])
    if max_workers == 1:
        for index, item in enumerate(items):
            if deadline is not None:
                deadline.remaining()
            record(index, operation(item))
        return [values[i] for i in range(len(items))]
    try:
        from threadpoolctl import threadpool_limits
        native_threads = threadpool_limits(limits=1)
    except ImportError:
        native_threads = nullcontext()
    with native_threads, ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='bioalgo-case') as pool:
        pending = {}
        next_index = 0
        failure = None
        while pending or next_index < len(items):
            while failure is None and next_index < len(items) and len(pending) < max_workers:
                try:
                    if deadline is not None:
                        deadline.remaining()
                    pending[pool.submit(operation, items[next_index])] = next_index
                    next_index += 1
                except BaseException as exc:
                    failure = exc
            if not pending:
                break
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                index = pending.pop(future)
                try:
                    record(index, future.result())
                except BaseException as exc:
                    if failure is None:
                        failure = exc
            if failure is not None:
                for future in pending:
                    future.cancel()
                # Drain running work. Cancelled futures have no scientific result.
                for future, index in list(pending.items()):
                    if not future.cancelled():
                        try:
                            record(index, future.result())
                        except BaseException:
                            pass
                pending.clear()
                raise failure
    if failure is not None:
        raise failure
    return [values[i] for i in range(len(items))]
