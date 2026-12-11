"""Synthetic road sampling tests; not Bucharest observations."""
import sys
from pathlib import Path
import geopandas as gpd
import pytest
from shapely.geometry import LineString,box
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from expand_rq3_road_controls import parse_width, segment_roads, spatial_sample, read_roads


def test_width_units_and_invalid():
    assert parse_width('7')==7
    assert parse_width('7 m')==7
    assert parse_width('7ft') is None
    assert parse_width('3;4') is None
    assert parse_width('nan') is None
    assert parse_width('-1') is None


def roads():
    return gpd.GeoDataFrame({'source_id':['a','b'],'osm_id':[1,2]},geometry=[LineString([(0,0),(100,0)]),LineString([(0,100),(100,100)])],crs=32635)


def test_segment_buffer_building_and_extent():
    f=segment_roads(roads(),box(-10,-10,110,110),length_m=30,sampling_widths=[1.2,2.4],buildings=box(40,-2,42,2))
    assert len(f)==5
    assert not f.source_id.str.startswith('a:segment:30').any()
    assert f.geometry.length.eq(30).all()


def test_spatial_sample_deterministic():
    f=segment_roads(roads(),box(-10,-10,110,110),length_m=30,sampling_widths=[1.2],buildings=None)
    a=spatial_sample(f,3,cell_m=50,seed=1)
    b=spatial_sample(f.iloc[::-1],3,cell_m=50,seed=1)
    assert a.source_id.tolist()==b.source_id.tolist()
    assert len(a)==3
    with pytest.raises(ValueError):spatial_sample(f,0,cell_m=50,seed=1)


def test_osm_classes_bridges_and_missing_nodes(tmp_path):
    p=tmp_path/'map.osm';p.write_text('''<osm><node id="1" lon="26" lat="44"/><node id="2" lon="26.001" lat="44"/>
    <way id="1"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/><tag k="width" v="7"/></way>
    <way id="2"><nd ref="1"/><nd ref="2"/><tag k="highway" v="footway"/></way>
    <way id="3"><nd ref="1"/><nd ref="2"/><tag k="highway" v="primary"/><tag k="bridge" v="yes"/></way>
    <way id="4"><nd ref="1"/><nd ref="99"/><tag k="highway" v="residential"/></way></osm>''')
    f,info=read_roads([p],'EPSG:32635')
    assert len(f)==1 and f.width_m.iloc[0]==7
    assert str(f.crs)=='EPSG:32635'
    assert info['exclusions']['incomplete_coordinates']==1


def test_empty_source_and_nonfinite_parameters(tmp_path):
    p=tmp_path/'empty.osm';p.write_text('<osm/>')
    with pytest.raises(ValueError,match='No complete eligible'):
        read_roads([p],'EPSG:32635')
    with pytest.raises(ValueError):
        segment_roads(roads(),box(-10,-10,110,110),length_m=float('nan'),sampling_widths=[1.2],buildings=None)
    with pytest.raises(ValueError):
        segment_roads(roads(),box(-10,-10,110,110),length_m=30,sampling_widths=[float('nan')],buildings=None)
