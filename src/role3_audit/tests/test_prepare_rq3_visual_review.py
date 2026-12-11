"""Synthetic review sampling/display tests; no study observations."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('reviewprep',Path(__file__).resolve().parents[1]/'prepare_rq3_visual_review.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_selection_is_reproducible_and_probabilities_explicit():
    frame=pd.DataFrame({'source_id':[str(i) for i in range(15)],
      'zone_0p2':['zone1']+['zone2']*14,'zone_0p3':['zone1']+['zone2']*14,
      'any_count_above_1m':[1]*11+[0]*4,'any_count_above_2m':[0]+[1]*10+[0]*4,'valid_pixels':[20]*15})
    a=m.select_cases(frame,3,2,731);b=m.select_cases(frame,3,2,731)
    assert a.equals(b) and len(a)==6
    assert a.source_id.nunique()==6
    assert a[a.selection_stratum=='far_positive_census'].inclusion_probability.iloc[0]==1
    assert (a[a.selection_stratum=='near_above_2m_srs'].inclusion_probability==.3).all()
    assert (a[a.selection_stratum=='near_no_above_1m_srs'].inclusion_probability==.5).all()


def test_display_stretch_is_joint_across_dates_and_raw_immutable():
    a=np.full((3,5,5),100,dtype='float32');b=np.full((3,5,5),200,dtype='float32')
    before=a.copy();images,bounds=m.joint_stretch([a,b])
    assert np.array_equal(a,before)
    assert images[0].shape==(5,5,3)
    assert np.all(images[0]==0) and np.all(images[1]==1)
    assert bounds==[[100.,200.]]*3


def test_main_subset_preserves_case_identity():
    frame=pd.DataFrame({'source_id':[str(i) for i in range(15)],
      'zone_0p2':['zone1']+['zone2']*14,'zone_0p3':['zone1']+['zone2']*14,
      'any_count_above_1m':[1]*11+[0]*4,'any_count_above_2m':[0]+[1]*10+[0]*4,'valid_pixels':[20]*15})
    cases=m.select_cases(frame,8,4,731)
    main=m.main_review_subset(cases)
    assert len(main)==8
    for row in main.itertuples():
        original=cases[cases.case_id==row.case_id].iloc[0]
        assert row.source_id==original.source_id
    assert set(main[main.selection_stratum=='far_positive_census'].source_id)=={'0'}
