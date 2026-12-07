"""Role-scoped developer context; retain every original requirement and fact."""
RESERVED = {'development_task.md', 'research_context.md'}


def focused_developer_handoff(prompt, initial, context):
    if not isinstance(prompt, str) or not isinstance(initial, dict):
        raise ValueError('Developer handoff requires task text and initial files')
    if RESERVED.intersection(initial):
        raise ValueError('Developer handoff reserved filename collision')
    if context is not None and not isinstance(context, str):
        raise ValueError('Developer research context must be text')
    files = {**initial, 'development_task.md': prompt,
             'research_context.md': context or 'No additional research context supplied.'}
    task = (
        'Your role is to implement the already selected experiment, not to restart method selection. '
        'First read development_task.md and experiment.json completely, including continued pages. '
        'They contain the unchanged authoritative task and proposed intervention. '
        'Read proposal_review_notes.json when present, and the relevant candidate.py source and dependencies. '
        'Check implementability early: a named numerical solver must match the actual objective, '
        'coefficient shapes, boundary conditions and mask connectivity in the plan. '
        'Ordinary coding details are yours to resolve; a missing mathematical specification that '
        'would require choosing a different experiment belongs to the planner. '
        'For a repair task, read the named review files and apply its evidenced corrections. '
        'The original research context is retained in research_context.md; consult it for the selected '
        'mechanism or assumptions rather than re-evaluating all alternative research agendas. '
        'All original feedback and comparison files remain available. Check candidate identity before '
        'using a measurement. An unrelated branch result is not a reason to redesign this experiment. '
        'Implement in small coherent edits as dependencies become clear; avoid solving every possible '
        'research question before the first edit. Preserve the full original scientific, input/output '
        'and execution contracts. Do not substitute an easier algorithm or invent missing measurements. '
        'Document unresolved scientific uncertainty in design.md. Concrete implementation ambiguity '
        'must be reported explicitly, not silently resolved into a different experiment. '
        'Use request_plan_clarification with a verbatim plan/task quote and the exact decision needed '
        'before the final submission reserve if that ambiguity prevents faithful implementation. '
        'Finish through submit_candidate; syntax acceptance is not scientific qualification.'
    )
    if initial.get('candidate.py') == '' and 'parent_feedback.json' not in initial:
        task=task.replace('All original feedback and comparison files remain available.',
            'This is the initial de novo implementation: candidate.py is empty, there is no parent implementation, '
            'and no measured feedback or comparison files exist. Use the accepted experiment and literature.')
    if 'review.json' in initial:
        task += (' This is a repair under the same experiment.json, not a new hypothesis. '
                 'When the blocker is documentation-only, preserve candidate.py byte for byte '
                 'and correct the documentation. Read review.json and development_task.md.')
    return task, files, None
