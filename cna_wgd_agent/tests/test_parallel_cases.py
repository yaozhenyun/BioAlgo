"""Scheduling tests: bound resource use, preserve identity/order, stop new work on failure."""
import threading
import time

import pytest

from bioalgo.parallel_cases import bounded_map, case_workers, parallel_configuration
from bioalgo.campaign_limits import RoundDeadline, RoundDeadlineExceeded
from bioalgo.dual_campaign import lane_configurations


def test_parallel_work_is_bounded_and_results_are_input_order():
    lock=threading.Lock();active=0;peak=0;snapshots=[]
    def task(value):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active)
        time.sleep(.01*(4-value%4))
        with lock:active-=1
        return value*value
    result=bounded_map(range(9),task,max_workers=3,progress=snapshots.append)
    assert result==[i*i for i in range(9)] and peak==3 and active==0
    assert all(snapshot==sorted(snapshot) for snapshot in snapshots)
    assert snapshots[-1]==result


def test_failure_drains_running_case_and_does_not_enqueue_remaining_work():
    started=[];finished=[];barrier=threading.Barrier(2)
    def task(value):
        started.append(value);barrier.wait(timeout=1)
        if value==0:raise ValueError('source integrity failure')
        time.sleep(.03);finished.append(value);return value
    with pytest.raises(ValueError,match='source integrity'):
        bounded_map(range(20),task,max_workers=2)
    assert set(started)=={0,1} and finished==[1]


def test_expired_deadline_starts_no_case():
    clock=[0];deadline=RoundDeadline(1,clock=lambda:clock[0]);clock[0]=2;calls=[]
    with pytest.raises(RoundDeadlineExceeded):bounded_map(range(2),calls.append,max_workers=2,deadline=deadline)
    assert calls==[]


def test_case_memory_reserves_equal_host_allowance():
    config=parallel_configuration({'execution_parallelism':{'max_workers':8,'cpu_budget':8,'memory_budget_gib':64}})
    assert case_workers(config,{'memory_limit':'6g','cpu_limit':2})==4
    assert case_workers(config,{'memory_limit':'16g','cpu_limit':2})==2
    with pytest.raises(ValueError):case_workers(config,{'memory_limit':'40g','cpu_limit':2})


def test_dual_lanes_share_explicit_total_budget_without_parent_context_leakage():
    config={'execution_parallelism':{'max_workers':8,'cpu_budget':16,'memory_budget_gib':128},
        'qualification_seeds':{'parent':1001,'denovo':1002},'seed_candidate':{'code_artifact':'prior.py'},
        'lessons_file':'old.md','research_synthesis':'prior.json',
        'supplemental_real':{'candidate_execution_limits':{'memory_limit':'16g','cpu_limit':2}}}
    lanes=lane_configurations(config)
    for key in config['execution_parallelism']:
        assert sum(lane['execution_parallelism'][key] for lane in lanes.values())==config['execution_parallelism'][key]
    assert lanes['parent']['seed_candidate']==config['seed_candidate']
    assert not {'seed_candidate','lessons_file','research_synthesis'} & set(lanes['denovo'])
    assert lanes['parent']['qualification_seed']!=lanes['denovo']['qualification_seed']
    assert 'seed_candidate' in config


def test_dual_lanes_reject_shared_qualification_seed():
    with pytest.raises(ValueError):lane_configurations({'qualification_seeds':{'parent':1,'denovo':1}})


def test_parallel_image_limit_restores_global_state_on_success_and_error():
    from PIL import Image
    from bioalgo.copykat_capabilities import _source_image_limit, MAX_SOURCE_PIXELS
    initial=Image.MAX_IMAGE_PIXELS;active=0;peak=0
    def decode(index):
        nonlocal active,peak
        try:
            with _source_image_limit():
                active+=1;peak=max(peak,active)
                assert Image.MAX_IMAGE_PIXELS==MAX_SOURCE_PIXELS
                time.sleep(.005)
                active-=1
                if index==2:raise ValueError('decode fixture')
        except ValueError:
            pass
        return index
    assert bounded_map(range(6),decode,max_workers=3)==list(range(6))
    assert peak==1 and Image.MAX_IMAGE_PIXELS==initial
