from bioalgo.copykat_campaign import implementation_review_prompt


def test_initial_review_checks_control_flow_and_diagnostic_identity():
    task_contract = 'Original observation-only contract and all frozen gates.'
    prompt = implementation_review_prompt(task_contract)
    before_repair = prompt.index('Perform this check before asking for the first repair.')
    findings = prompt.index('Submit only the findings')
    for detail in ('a reference flag on one withheld row',
                   'when all training rows are unchanged',
                   'each stage and mechanism ID has one meaning',
                   'including inherited emitters',
                   'every source-supported blocker'):
        assert before_repair < prompt.index(detail) < findings
    assert prompt.endswith(task_contract)
