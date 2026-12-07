"""Four-role workflow policy and source-backed, deterministic knowledge handoff."""
import json
from pathlib import Path

MODE = 'four-role-v1'
ROLE_NAMES = {'idea_generator': 'research_planner', 'experiment_manager': 'research_planner',
              'developer': 'developer', 'code_reviewer': 'reviewer', 'performance_analyst': 'analyst'}

def enabled(config):
    value = config.get('agent_workflow', 'legacy')
    if value not in ('legacy', MODE):
        raise ValueError('Unknown agent workflow')
    if value == MODE and config.get('research_synthesis') is not None:
        raise ValueError('Four-role workflow reads frozen sources directly; remove research_synthesis')
    return value == MODE

READING_GUIDE = """Frozen knowledge base: when feedback contains knowledge_base, start with its index and
reading_packet, then its source_cards keyed by source_id. Follow feedback paging references.
Otherwise start with knowledge/index.json and sources/reading-packet.md, then the exact
source cards. knowledge_base.research_context or knowledge/research-context.json is
background material, not a current measurement or proof of a selected parent mechanism.
The research/planning role owns literature interpretation and the testable design in one session.
Source availability and hashes establish provenance, not scientific validity. Distinguish original
reported results, your adaptation hypotheses, and controller-measured results. Missing methods
or full text remain unavailable. Prior-run analyses are not automatically treated as facts.
The task contract is authoritative; the independent reviewer and fixed evaluators retain their roles.
"""

def knowledge_files(context, literature, files):
    if not literature or not literature.get('sources'):
        raise ValueError('Four-role workflow requires a verified frozen literature catalog')
    index = {'kind': 'bioalgo_knowledge_index_v1', 'source_count': len(literature['sources']),
             'sources': literature['sources'], 'file_bindings': literature['file_bindings'],
             'scope': 'frozen literature and supplied research package; no historical candidate results',
             'method_cards_path': 'knowledge/methods.json',
             'method_card_count': len(context.get('method_library',{}).get('cards',[])),
             'gaps': ['method-card transfer limits are interpretations, not validated applicability tests',
                      'full methods available only where source cards explicitly contain them',
                      'cross-run experiment lessons are not a validated global knowledge base'],
             'evidence_rules': ['paper-reported results are not local validation',
                                'hypotheses are not measured facts', 'unknown remains unknown']}
    return {**files, 'knowledge/index.json': json.dumps(index, ensure_ascii=False),
            'knowledge/methods.json': json.dumps(context.get('method_library',{}), ensure_ascii=False),
            'knowledge/research-context.json': json.dumps(context, ensure_ascii=False),
            'knowledge/README.md': READING_GUIDE}

COMBINED_INSTRUCTION = """You are the research and planning agent. Read the frozen primary sources directly;
there is no separate literature-summary agent. Submit ONE design-proposal.json using submit_ideas.
Alongside the normal design fields include literature_review, an object with sources and synthesis.
Each of at least three distinct catalog sources needs source_id, algorithm, procedure (list),
assumptions (list), reported_evidence (list), limitations (list), and venue_context.
The synthesis compares assumptions, input requirements, unavailable methods and transfer limits.
Link the alternatives to these exact source IDs. Separate original evidence from proposed adaptations.
The complete combined document remains within the existing 24000-character submission limit.
Revisions must preserve and correct literature_review together with the complete design.
"""

def validate_combined(document, source_ids):
    from .denovo_campaign import validate_design, validate_literature
    validate_design(document, source_ids)
    validate_literature(document.get('literature_review'), source_ids)
    reviewed = {row['source_id'] for row in document['literature_review']['sources']}
    if any(set(row['source_ids']) - reviewed for row in document['alternatives']):
        raise ValueError('Design alternatives cite sources absent from their integrated review')
    return document

def extract_literature(design_path, source_ids):
    from .util import sha256, write_json
    design_path = Path(design_path)
    document = validate_combined(json.loads(design_path.read_text()), source_ids)
    output = design_path.parent / 'derived-literature-review.json'
    if output.exists():
        raise ValueError('Derived literature artifact already exists')
    write_json(output, {**document['literature_review'], 'provenance': {
        'kind': 'exact_field_extraction', 'source_design': str(design_path),
        'source_sha256': sha256(design_path), 'json_pointer': '/literature_review'}})
    return output

def report_narrative(feedback, *, partial=False):
    if partial:
        return 'Partial measured results; missing measurements are unavailable. No qualification claim.'
    interpretation = feedback.get('analyst_interpretation') or {}
    return interpretation.get('text') or (
        'Controller-generated measurement figures. Qualification is determined by the recorded fixed gates. '
        'The research-round analysis, when available, is the single interpretation of these results; '
        'no separate visualization-agent opinion was generated.')


def attach_result_analysis(report, output, feedback, *, partial=False):
    """One analyst narrative or an explicitly attributed controller-only notice."""
    from .round_visualization import attach_visualization_interpretation
    from .util import write_json
    interpretation = feedback.get('analyst_interpretation') or {}
    authored = bool(interpretation.get('text')) and not partial
    result = attach_visualization_interpretation(report, output,
        text=report_narrative(feedback, partial=partial))
    result['authorship'] = 'performance_analyst' if authored else 'controller_generated_notice'
    if not authored:
        path = Path(result['index_html'])
        path.write_text(path.read_text().replace('Model-authored interpretation;', 'Controller-generated notice;'))
    write_json(Path(output)/'manifest.json', result)
    return result


def analyst_figure_inputs(initial, feedback, report):
    """Preserve the analyst's allowlisted, losslessly paged feedback contract."""
    from .feedback_paging import feedback_initial_files
    from .round_visualization import restore_report_context
    figure_context = {'render_manifest_sha256': report['manifest_sha256'],
                      'context': restore_report_context(report['worker_initial_files'])}
    files = {name: content for name, content in initial.items()
             if name != 'feedback.json' and not (name.startswith('feedback.part-') and name.endswith('.json'))}
    files.update(feedback_initial_files({**feedback, 'visualization_context': figure_context}))
    return files


def planner_knowledge_inputs(initial, feedback, knowledge):
    """Supply frozen knowledge through the planner's existing read-only feedback contract."""
    from .feedback_paging import feedback_initial_files
    source_cards = {}
    for name,text in knowledge.items():
        if name.startswith(('sources/PMID-','sources/KB-')) and name.endswith('.json'):
            document=json.loads(text)
            source_cards[document['source_id']]=document
    packet={'kind':'frozen_knowledge_not_measurements',
            'index':json.loads(knowledge['knowledge/index.json']),
            'methods':json.loads(knowledge['knowledge/methods.json']),
            'research_context':json.loads(knowledge['knowledge/research-context.json']),
            'reading_packet':knowledge.get('sources/reading-packet.md','Unavailable'),
            'source_cards':source_cards}
    files={name:content for name,content in initial.items()
           if name!='feedback.json' and not (name.startswith('feedback.part-') and name.endswith('.json'))}
    files.update(feedback_initial_files({**feedback,'knowledge_base':packet}))
    return files
