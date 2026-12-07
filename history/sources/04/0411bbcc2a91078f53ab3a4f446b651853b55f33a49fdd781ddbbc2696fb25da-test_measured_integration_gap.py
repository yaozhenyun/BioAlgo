from bioalgo import partition_pilot as pilot

def packet(ordinary, *, source='same-source', compared=4, truth=12, base=4):
    by={'planned':4,'compared':compared,'identical_partitions':0,
        'module_matches':base,'full_candidate_matches':ordinary,'truth':truth,
        'spots_entering_or_leaving_groups':120}
    positive=dict(planned=4,evaluated=4,matched=ordinary,predicted=6,truth=12)
    return {'module_comparison':{'module':source,'by_reference':{'supplied':by}},
            'supplied':positive,'inferred':positive.copy(),'null':{'planned':2,'evaluated':2,'called':0}}

def test_paired_complete_measurement_names_the_missing_control():
    loss=packet(0);other=packet(1)
    bound=pilot.attach_competitor({'partition_pilot':loss},other)
    assert bound['missing_module_control']=={'module':'same-source','by_reference':{'supplied':{
        'truth':12,'standalone':4,'ordinary':0,'alternative':1,'ordinary_changed_spots':120}}}
    assert 'missing_module_control' not in pilot.attach_competitor({'partition_pilot':loss},packet(5))
    assert pilot.missing_module_control(packet(1,compared=2))=={}
    assert pilot.missing_module_control(loss,packet(5,source='unrelated'))['by_reference']['supplied']['alternative'] is None

def test_repeated_loss_gets_one_more_edit_even_if_a_few_groups_survive():
    assert pilot.needs_second_edit(packet(2),packet(2))
    assert not pilot.needs_second_edit(packet(2),packet(4))
    assert not pilot.needs_second_edit(packet(2),packet(2,source='different'))
    assert not pilot.needs_second_edit(packet(2),packet(2,compared=2))
