import json
from pathlib import Path
from html.parser import HTMLParser
import numpy as np
import pytest
from bioalgo.round_visualization import render_round_report, attach_visualization_interpretation, _native_baseline_view, _observation_view
from bioalgo.visualization_contract import CONTRACT_VERSION, NARRATIVE_SECTIONS, STYLE, selected_cases, interpretation_prompt
from bioalgo.util import sha256
from test_round_visualization import fixture_case


def manifest(report):
    return json.loads(Path(report['manifest']).read_text())


def test_contract_selection_is_score_independent_covers_all_groups_and_real():
    cases=[('simulation',{'id':f'{f}-{s}-{m}-{seed}', 'family':f,'scenario':s,'reference_mode':m,'seed':seed,'candidate':{'PCC':seed/10}})
        for f in ('nb','resample') for s in ('cna','negative') for m in ('supplied','inferred') for seed in (1,2,3)]
    cases += [('real',{'id':f'patient-{i}','patient_id':str(i)}) for i in range(9)]
    chosen=selected_cases(cases)
    selected=[cases[i] for i in chosen]
    assert len(selected)==8+9
    assert {c['seed'] for k,c in selected if k=='simulation'}=={1,2,3}
    assert len({(c['family'],c['scenario'],c['reference_mode']) for k,c in selected if k=='simulation'})==8
    for kind,case in cases:case['candidate']={'PCC':-99}
    assert selected_cases(cases)==chosen
    reverse=list(reversed(cases))
    assert {reverse[i][1]['id'] for i in selected_cases(reverse)}=={cases[i][1]['id'] for i in chosen}


def test_contract_has_direct_images_complete_inventory_and_no_private_context(tmp_path):
    case=fixture_case(tmp_path/'inputs')
    case['negative_rmse']=.2;case['negative_altered_fraction']=.03
    report=render_round_report(tmp_path/'report',candidate_id='candidate',simulation_rows=[case])
    data=manifest(report)
    assert data['figure_contract_version']==CONTRACT_VERSION
    assert data['visualization_status']=='complete'
    assert data['coverage_summary']['seeds']==['1']
    assert data['coverage_summary']['reference_modes']=={'supplied':1}
    assert data['cases'][0]['metrics']['negative_rmse']==.2
    assert {f['type'] for f in data['figure_inventory']}=={'cna_heatmap','spatial','accuracy','coverage_negative_controls'}
    page=Path(report['index_html']).read_text()
    assert page.index('CNA comparison heatmap')<page.index('<details>')
    assert page.index('src="000-')<page.index('<details>')
    assert 'Gray means unavailable' in page
    packet=report['worker_initial_files']['report_context.json']
    assert str(tmp_path) not in packet
    context=json.loads(packet)
    assert len(context['figure_inventory'])==len(data['figure_inventory'])
    prompt=interpretation_prompt(packet)
    assert len(prompt)<16000
    assert all('## '+s in prompt for s in NARRATIVE_SECTIONS)
    assert 'negative_rmse' in prompt and '0.2' in prompt


def test_companion_direct_embed_verifies_paths_hashes_and_preserves_assets(tmp_path):
    case=fixture_case(tmp_path/'inputs',real=True)
    report=render_round_report(tmp_path/'render',candidate_id='candidate',real_cases=[case])
    before={p.name:sha256(p) for p in Path(report['index_html']).parent.iterdir() if p.is_file()}
    companion=attach_visualization_interpretation(report,tmp_path/'companion',status='interpretation_unavailable')
    class Images(HTMLParser):
        def __init__(self):super().__init__();self.sources=[]
        def handle_starttag(self,tag,attrs):
            if tag=='img':self.sources.append(dict(attrs)['src'])
    images=Images();images.feed(Path(companion['index_html']).read_text())
    assert len(images.sources)==report['figures']
    assert all((Path(companion['index_html']).parent/src).is_file() for src in images.sources)
    assert before=={p.name:sha256(p) for p in Path(report['index_html']).parent.iterdir() if p.is_file()}
    figure=manifest(report)['figure_inventory'][0]
    (Path(report['manifest']).parent/figure['file']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='integrity'):attach_visualization_interpretation(report,tmp_path/'bad')


def test_invalid_coordinates_excluded_without_losing_rna_rows(tmp_path,monkeypatch):
    case=fixture_case(tmp_path/'inputs',real=True)
    observation=Path(case['observation_manifest']);meta=json.loads(observation.read_text());archive=observation.parent/meta['arrays_file']
    with np.load(archive) as saved:arrays={k:saved[k] for k in saved.files}
    arrays['spatial_valid_mask']=np.array([True,False,True,False,True,False,True,False])
    arrays['coordinates'][~arrays['spatial_valid_mask']]=9999
    np.savez_compressed(archive,**arrays)
    meta.update(arrays_sha256=sha256(archive),source_quality_policy='rna_only_spatial_unverified');observation.write_text(json.dumps(meta))
    from bioalgo import round_visualization as renderer
    save=renderer._save_figure
    def inspect(fig,output,stem,title,caption):
        if stem.endswith('-spatial'):
            for ax in fig.axes:
                for collection in ax.collections:
                    positions=collection.get_offsets()
                    if positions.size:assert not np.any(np.asarray(positions)==9999)
        return save(fig,output,stem,title,caption)
    monkeypatch.setattr(renderer,'_save_figure',inspect)
    report=render_round_report(tmp_path/'report',candidate_id='candidate',real_cases=[case])
    sampling=manifest(report)['cases'][0]['display_sampling']
    assert sampling['spots_displayed']==8 and sampling['spatial_spots_displayed']==4
    assert sampling['spatial_valid_total']==4


def test_no_coordinates_keeps_heatmap_and_explicit_unavailable(tmp_path):
    case=fixture_case(tmp_path/'inputs',real=True)
    observation=Path(case['observation_manifest']);meta=json.loads(observation.read_text());archive=observation.parent/meta['arrays_file']
    with np.load(archive) as saved:arrays={k:saved[k] for k in saved.files if k!='coordinates'}
    np.savez_compressed(archive,**arrays);meta['arrays_sha256']=sha256(archive);observation.write_text(json.dumps(meta))
    report=render_round_report(tmp_path/'report',candidate_id='candidate',real_cases=[case])
    data=manifest(report)
    assert any(f['type']=='cna_heatmap' for f in data['figure_inventory'])
    assert not any(f['type']=='spatial' for f in data['figure_inventory'])
    assert any(r['type']=='spatial' and r['status']=='unavailable' for r in data['required_figures'])
    assert report['status']=='completed' and report['visualization_status']=='incomplete'


def test_fixed_scale_and_clipping_survive_cross_round_extremes(tmp_path):
    case=fixture_case(tmp_path/'inputs',offset=4.)
    report=render_round_report(tmp_path/'report',candidate_id='extreme',simulation_rows=[case])
    scales=manifest(report)['cases'][0]['display_sampling']['color_scales']
    assert scales['truth']['range']==scales['current']['range']==STYLE['log2_range']
    assert scales['CopyKAT']['range']==STYLE['copykat_native_range']
    assert scales['current']['clipped_values']==96
    assert scales['truth']['clipped_values']==0
    assert scales['current']['spatial_range']==STYLE['spatial_log2_range']


def test_existing_native_raw_stream_maps_ids_not_raw_coordinates(tmp_path):
    case=fixture_case(tmp_path/'inputs')
    _,_,axes,rows,cols=_observation_view(case['observation_manifest'])
    raw=tmp_path/'native.tsv'
    raw.write_text('chromosome_name\tstart_position\tensembl_gene_id\ts0\ts2\n99\t999\tg0\t.1\t.2\n99\t888\tg1\t.3\t.4\n')
    result=_native_baseline_view({'path':str(raw),'sha256':sha256(raw)},axes,rows,cols)
    assert result[0,0]==.1 and result[2,1]==.4
    assert np.isnan(result[1]).all() and np.isnan(result[:,2:]).all()
    with pytest.raises(ValueError,match='changed'):_native_baseline_view({'path':str(raw),'sha256':'bad'},axes,rows,cols)


def test_actual_paired_measurements_appear_with_exact_deltas(tmp_path):
    case=fixture_case(tmp_path/'inputs',real=True)
    a={**case,'id':'section-with_he','pair_id':'section','pairing_domain_id':'same-domain','paired_inputs_verified':True,'paired_mode':'with_he','candidate':{'PCC':.7,'Macro_AUC':.8}}
    b={**case,'id':'section-without_he','pair_id':'section','pairing_domain_id':'same-domain','paired_inputs_verified':True,'paired_mode':'without_he','candidate':{'PCC':.5,'Macro_AUC':.9}}
    report=render_round_report(tmp_path/'report',candidate_id='candidate',real_cases=[a,b])
    data=manifest(report)
    assert any(f['type']=='he_paired' for f in data['figure_inventory'])
    row=data['measured_summary']['paired_he'][0]
    assert row['delta']['PCC']==pytest.approx(.2) and row['delta']['Macro_AUC']==pytest.approx(-.1)
    assert row['delta']['Gain_AUC'] is None
    packet=json.loads(report['worker_initial_files']['report_context.json'])
    assert packet['measured_summary']['paired_he']==data['measured_summary']['paired_he']


def test_failed_prediction_is_incomplete_but_truth_and_fixed_baseline_remain(tmp_path):
    case=fixture_case(tmp_path/'inputs');case.pop('prediction');case['failure']='not measured'
    report=render_round_report(tmp_path/'report',candidate_id='failed',simulation_rows=[case])
    data=manifest(report)
    assert data['cases'][0]['display_sampling']['panel_states']=={'truth':'rendered','current':'unavailable','CopyKAT':'rendered'}
    assert any(f['type']=='cna_heatmap' for f in data['figure_inventory'])
    assert report['status']=='completed' and report['visualization_status']=='incomplete'


def test_one_family_render_failure_preserves_other_core_figures(tmp_path, monkeypatch):
    from bioalgo import round_visualization as renderer
    case=fixture_case(tmp_path/'inputs')
    save=renderer._save_figure
    def fail_spatial(fig,output,stem,title,caption):
        if stem.endswith('-spatial'):raise ValueError('fixture spatial render failure')
        return save(fig,output,stem,title,caption)
    monkeypatch.setattr(renderer,'_save_figure',fail_spatial)
    report=render_round_report(tmp_path/'report',candidate_id='candidate',simulation_rows=[case])
    data=manifest(report)
    assert any(f['type']=='cna_heatmap' for f in data['figure_inventory'])
    assert any(f['type']=='accuracy' for f in data['figure_inventory'])
    assert any(r['type']=='spatial' and r['status']=='render_failed' for r in data['required_figures'])
    assert report['visualization_status']=='incomplete'


def test_metrics_only_patient_has_no_invented_genome_or_spot_figure(tmp_path):
    report=render_round_report(tmp_path/'report',candidate_id='candidate',real_cases=[{
        'id':'supplemental-patient','patient_aggregate':True,'metrics_only':True,'measurement_phase':'development',
        'data_group':'supplemental_real','metrics':{'candidate':{'PCC':.5},'CopyKAT':{'PCC':.4}},
        'description':'Separate region DNA; metric mean only.'}])
    data=manifest(report)
    assert data['cases'][0]['measurement_phase']=='development'
    assert data['measured_summary']['real'][0]['measurement_phase']=='development'
    assert json.loads(report['worker_initial_files']['report_context.json'])['cases'][0]['measurement_phase']=='development'
    assert not data['cases'][0]['figures']
    assert all(r['status']=='not_applicable' for r in data['required_figures'] if r['case_id']=='supplemental-patient')


def test_bin25_display_stays_bounded_and_missing_calls_are_distinct(tmp_path, monkeypatch):
    from bioalgo.binning import build_gene_bins, BIN_LAYOUT, binning_policy
    from bioalgo import round_visualization as renderer
    case=fixture_case(tmp_path/'inputs')
    prediction=Path(case['prediction']);meta=json.loads(prediction.read_text());archive=prediction.parent/meta['arrays_file']
    with np.load(archive) as saved:axes={k:saved[k] for k in ('spot_ids','gene_ids','chromosomes','starts','ends')}
    bins=build_gene_bins(axes,25)
    values=np.tile([.5,-.3],(8,1));called=np.ones((8,2),dtype=bool);called[0,0]=False
    axes['section_ids']=np.repeat('fixture-section',8)
    axis_file=prediction.parent/'bin_axes.npz'
    np.savez_compressed(axis_file,**axes,**bins)
    np.savez_compressed(archive,relative_cna=values,callable_mask=called)
    meta.update(arrays_sha256=sha256(archive),axes_file=axis_file.name,axes_sha256=sha256(axis_file),
        prediction_layout=BIN_LAYOUT,output_resolution='bin',genes_per_bin=25,binning_policy=binning_policy(25))
    prediction.write_text(json.dumps(meta));original=sha256(archive)
    sample=renderer._sample_matrix;shapes=[]
    def inspect(path,key,rows,cols,shape):
        if Path(path)==archive:shapes.append((key,shape,len(rows),len(cols)))
        return sample(path,key,rows,cols,shape)
    monkeypatch.setattr(renderer,'_sample_matrix',inspect)
    report=render_round_report(tmp_path/'report',candidate_id='candidate',simulation_rows=[case])
    data=manifest(report);case_record=data['cases'][0]
    assert case_record['display_sampling']['output_resolution']=='bin'
    assert case_record['display_sampling']['genes_per_bin']==25
    assert all(shape==(8,2) and n<=256 and g<=512 for key,shape,n,g in shapes)
    display=Path(report['manifest']).parent/case_record['candidate_display']['file']
    with np.load(display) as view:
        assert view['candidate'].shape==(8,12)
        assert np.isnan(view['candidate'][0,:6]).all()
    assert sha256(archive)==original
    assert 'Bin25 output' in Path(report['index_html']).read_text()


def test_campaign_size_packet_keeps_complete_inventory_and_coverage(tmp_path,monkeypatch):
    from bioalgo import round_visualization as renderer
    def matrices(case,identity,kind,output,**kwargs):
        figures=[{'id':identity+'-'+family,'file':identity+'-'+family+'.png','sha256':'fixture','title':family,'type':family,'caption':'fixture caption '*30}
                 for family in ('cna_heatmap','spatial')]
        return figures,{'family_states':{'cna_heatmap':'rendered','spatial':'rendered','he_image':'not_applicable'},
            'spots_displayed':256,'genes_displayed':512,'spots_total':10000,'genes_total':30000,
            'color_scales':{'current':{'range':[-1,1],'clipped_values':123}}},None
    monkeypatch.setattr(renderer,'_case_matrices',matrices)
    monkeypatch.setattr(renderer,'_real_dna',lambda *a:([],None))
    monkeypatch.setattr(renderer,'_metric_figure',lambda *a:[])
    monkeypatch.setattr(renderer,'_coverage_figures',lambda *a:[])
    candidate={'PCC':.234567890123,'Gain_AUC':.345678901234,'Loss_AUC':.456789012345,'Macro_AUC':.4012339567895}
    simulations=[{'id':f'{f}-{s}-{m}-{seed}','family':f,'scenario':s,'reference_mode':m,'seed':seed,
        'candidate':candidate,'CopyKAT':candidate,'negative_rmse':.041236087679862976,
        'negative_altered_fraction':.0008663221004755014,'full_coverage':1.,'domain_coverage':1.}
        for f in ('empirical_nb','empirical_resample') for s in ('ambient','batch','cna','low_depth','mixed','no_cna','nonidentifiable','reference_contamination','transcriptional','wgd')
        for m in ('supplied','inferred') for seed in (206003,306007,306108)]
    real=[{'id':f'real-{i}','patient_id':str(i//3),'candidate':candidate,'CopyKAT':candidate,
        'data_group':'supplemental_real' if i>27 else 'main_real','description':'Fixture scientific source limitation. '*10,
        'metric_domain_description':'Explicit frozen common CopyKAT domain.','full_coverage':1.,'domain_coverage':1.} for i in range(42)]
    report=render_round_report(tmp_path/'report',candidate_id='campaign-fixture',simulation_rows=simulations,real_cases=real)
    data=manifest(report);packet=report['worker_initial_files']['report_context.json'];context=json.loads(packet)
    assert len(packet.encode('utf-8'))<=240000
    assert context['coverage_summary']['simulation_cases']==120 and context['coverage_summary']['real_cases']==42
    assert context['coverage_summary']['seeds']==['206003','306007','306108']
    assert len(context['figure_inventory'])==len(data['figure_inventory'])==164
    assert len(context['measured_summary']['simulation'])==120
    assert len(context['measured_summary']['real'])==42
    assert context['measured_summary']['coverage_and_negative_controls']['metric_sources']==['/measured_summary/simulation/*/metrics','/measured_summary/real/*/metrics']
    ledger=context['required_figure_status_ledger']
    decoded=[{'case_id':ledger['case_ids'][row[0]],'type':ledger['types'][row[1]],'status':ledger['statuses'][row[2]],'required_for_selected_detail':row[3]} for row in ledger['rows']]
    assert decoded==[{key:row[key] for key in decoded[0]} for row in data['required_figures']]
    assert {row['id']:row['metrics'] for row in context['measured_summary']['simulation']}=={row['id']:row['metrics'] for row in data['cases'] if row['kind']=='simulation'}
    assert len(interpretation_prompt(packet))<16000


@pytest.mark.parametrize('missing_layer',['current','CopyKAT','incumbent'])
def test_missing_array_marks_spatial_and_he_unavailable_and_labels_gray_panels(tmp_path,monkeypatch,missing_layer):
    from bioalgo import round_visualization as renderer, copykat_capabilities
    from matplotlib.colors import to_rgba
    case=fixture_case(tmp_path/'inputs',real=True)
    monkeypatch.setattr(copykat_capabilities,'multimodal_arrays',lambda observation,axes:{
        'image_available':np.array(True),'image_rgb':np.full((30,40,3),200,np.uint8),
        'image_coordinates':axes['coordinates']*7,'image_mask':np.ones(8,dtype=bool)})
    incumbent=None
    if missing_layer=='incumbent':
        incumbent=render_round_report(tmp_path/'incumbent',candidate_id='prior',real_cases=[case])
        prior=manifest(incumbent)
        (Path(incumbent['manifest']).parent/prior['cases'][0]['candidate_display']['file']).unlink()
    else:
        source=Path(case['prediction' if missing_layer=='current' else 'baseline'])
        (source.parent/json.loads(source.read_text())['arrays_file']).unlink()
    captured={};save=renderer._save_figure
    def inspect(fig,output,stem,title,caption):
        if stem.endswith('-spatial') or stem.endswith('-he'):
            key='spatial' if stem.endswith('-spatial') else 'he_image'
            labels=[ax.get_title() for ax in fig.axes]
            wanted={'current':'Current candidate','CopyKAT':'Fixed CopyKAT','incumbent':'Pre-round incumbent'}[missing_layer]
            panel=next(ax for ax in fig.axes if ax.get_title().startswith(wanted))
            assert 'unavailable' in panel.get_title()
            assert len(panel.collections)>=2
            np.testing.assert_allclose(panel.collections[0].get_facecolors()[0],to_rgba(STYLE['missing_color']))
            assert len(panel.collections[0].get_offsets())==8
            captured[key]=labels
        return save(fig,output,stem,title,caption)
    monkeypatch.setattr(renderer,'_save_figure',inspect)
    report=render_round_report(tmp_path/'report',candidate_id='current',real_cases=[case],
        incumbent_id='prior' if incumbent else None,incumbent_report=incumbent)
    data=manifest(report)
    assert set(captured)=={'spatial','he_image'}
    assert all(data['cases'][0]['display_sampling']['family_states'][key]=='unavailable' for key in ('cna_heatmap','spatial','he_image'))
    assert all(next(entry for entry in data['required_figures'] if entry['case_id']==case['id'] and entry['type']==key)['status']=='unavailable' for key in ('cna_heatmap','spatial','he_image'))
    assert {'cna_heatmap','spatial','he_image'}<={f['type'] for f in data['cases'][0]['figures']}
    assert report['status']=='completed' and report['visualization_status']=='incomplete'


@pytest.mark.parametrize('defect',['disjoint_metrics','different_domains','different_descriptions','different_phase','different_patient','unverified','duplicate_arm'])
def test_he_deltas_require_verified_matching_domains_and_shared_metrics(tmp_path,defect):
    from bioalgo.round_visualization import _paired_figures
    a={'id':'a','pair_id':'P','paired_mode':'with_he','pairing_domain_id':'same-domain','paired_inputs_verified':True,
        'patient_id':'P','region_id':'R','data_group':'main_real','measurement_phase':'development',
        'metrics':{'candidate':{'PCC':.7}},'metric_domain_description':'same frozen domain'}
    b={**a,'id':'b','paired_mode':'without_he','metrics':{'candidate':{'PCC':.4}}}
    rows=[a,b]
    if defect=='disjoint_metrics':b['metrics']={'candidate':{'Macro_AUC':.8}}
    elif defect=='different_domains':b['pairing_domain_id']='another-domain'
    elif defect=='different_descriptions':b['metric_domain_description']='different declared domain'
    elif defect=='different_phase':b['measurement_phase']='qualification'
    elif defect=='different_patient':b['patient_id']='another-patient'
    elif defect=='unverified':b['paired_inputs_verified']=False
    elif defect=='duplicate_arm':rows.append(dict(a,id='duplicate'))
    figures,measured,required=_paired_figures(rows,tmp_path)
    assert figures==[]
    assert measured[0]['paired_measurement_available'] is False
    assert all(value is None for value in measured[0]['delta'].values())
    assert required[0]['status']=='unavailable'
    assert measured[0]['pairing_provenance']['with_he']['id']=='a'
    assert measured[0]['pairing_provenance']['without_he']['id']=='b'


def test_pruned_details_keep_every_simulation_accuracy_and_figure_status():
    from bioalgo.round_visualization import _bounded_interpretation_context
    cases=[{'id':f'sim-{i}','kind':'simulation','family':'nb','scenario':'cna','reference_mode':'supplied','seed':i,
        'description':'fixture '*300,'metrics':{'candidate':{'PCC':i/1000},'CopyKAT':{'PCC':.2}}} for i in range(100)]
    requirements=[{'case_id':c['id'],'type':'cna_heatmap','status':'unavailable','required_for_selected_detail':False} for c in cases]
    context=json.loads(_bounded_interpretation_context({'cases':cases,'figure_inventory':[],
        'required_figures':requirements,'measured_summary':{'real':[],'paired_he':[],'coverage_and_negative_controls':{'rows':[{'id':c['id'],'full_coverage':1.} for c in cases]}}}))
    assert context['n_cases_included']<100
    assert len(context['measured_summary']['simulation'])==100
    assert context['required_figures']==requirements
    retained={c['id']:c['metrics'] for c in context['measured_summary']['simulation']}
    assert retained=={c['id']:c['metrics'] for c in cases}


@pytest.mark.parametrize('metadata_error',['missing','invalid_json'])
def test_unreadable_prediction_manifest_keeps_valid_truth_and_baseline(tmp_path,metadata_error):
    case=fixture_case(tmp_path/'inputs')
    prediction=Path(case['prediction'])
    if metadata_error=='missing':prediction.unlink()
    else:prediction.write_text('broken JSON')
    report=render_round_report(tmp_path/'report',candidate_id='missing-manifest',simulation_rows=[case])
    data=manifest(report);sampling=data['cases'][0]['display_sampling']
    assert sampling['panel_states']=={'truth':'rendered','current':'unavailable','CopyKAT':'rendered'}
    assert sampling['family_states']['cna_heatmap']==sampling['family_states']['spatial']=='unavailable'
    assert {'cna_heatmap','spatial'}<={f['type'] for f in data['cases'][0]['figures']}
    assert report['visualization_status']=='incomplete'
