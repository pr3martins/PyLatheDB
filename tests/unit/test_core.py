"""Unit tests that need neither PostgreSQL nor the demo datasets."""
import json
from unittest.mock import MagicMock

import pytest

from pylathedb.keyword_match import KeywordMatch
from pylathedb.query_match import QueryMatch, QueryMatchHandler
from pylathedb.utils import Tokenizer, ConfigHandler
from pylathedb.lathe import Lathe


# ---------------------------------------------------------------- tokenizer
def test_tokenizer_drops_stop_words_and_punctuation():
    assert Tokenizer().keywords("The Godfather, part II!") == ['godfather', 'part', 'ii']


def test_tokenizer_keeps_will():
    assert Tokenizer().keywords('will smith') == ['will', 'smith']


def test_tokenizer_compound_keywords():
    assert Tokenizer().compound_keywords('"julia roberts" films') == [['julia', 'roberts']]
    assert Tokenizer().compound_keywords('julia roberts films') == []


# ------------------------------------------------------------ keyword match
def test_keyword_match_str_and_json_roundtrip():
    km = KeywordMatch('person', value_filter={'name': {'julia', 'roberts'}})
    assert str(km) == 'PERSON.v(name{' + ','.join(next(iter(km.value_filter))[1]) + '})'
    assert KeywordMatch.from_json_serializable(json.loads(km.to_json())) == km


def test_keyword_match_has_mappings():
    km = KeywordMatch('movie', schema_filter={'*': {'films'}})
    assert km.has_schema_mmapings() and not km.has_value_mmapings()


def test_keyword_match_from_str():
    km = KeywordMatch.from_str('MOVIE.s(*{films})')
    assert km == KeywordMatch('movie', schema_filter={'*': {'films'}})


def test_query_match_json_roundtrip():
    qm = QueryMatch({KeywordMatch('movie', schema_filter={'*': {'films'}}),
                     KeywordMatch('person', value_filter={'name': {'julia', 'roberts'}})})
    assert QueryMatch.from_json(qm.to_json()).keyword_matches == qm.keyword_matches


# ------------------------------------------------------------ query matches
def test_minimal_total_cover():
    h = QueryMatchHandler()
    a = KeywordMatch('movie', schema_filter={'*': {'films'}})
    b = KeywordMatch('person', value_filter={'name': {'julia', 'roberts'}})
    c = KeywordMatch('person', value_filter={'name': {'julia'}})
    kws = ['julia', 'roberts', 'films']
    assert h.has_minimal_cover((a, b), kws)
    assert not h.has_minimal_cover((a,), kws)            # not total
    assert not h.has_minimal_cover((a, b, c), kws)       # not minimal


def test_generate_query_matches_respects_max_size():
    h = QueryMatchHandler()
    kms = [KeywordMatch('movie', schema_filter={'*': {'films'}}),
           KeywordMatch('person', value_filter={'name': {'julia'}}),
           KeywordMatch('person', value_filter={'name': {'roberts'}})]
    kws = ['julia', 'roberts', 'films']
    assert len(h.generate_query_matches(kws, kms, max_qm_size=3)) == 1
    assert h.generate_query_matches(kws, kms, max_qm_size=2) == []


# ------------------------------------------------------------------- config
def _write_config(tmp_path):
    d = tmp_path / 'config'
    (d / 'queryset_configs').mkdir(parents=True)
    (d / 'dataset_configs').mkdir()
    (d / 'config.json').write_text(json.dumps({
        'connection': {'database': 'x'}, 'logging_mode': 'INFO',
        'queryset_config_filepath': 'queryset_configs/a.json'}))
    for name in ('a', 'b'):
        (d / 'queryset_configs' / f'{name}.json').write_text(json.dumps({
            'queryset_name': f'qs_{name}',
            'dataset_config_filepath': 'dataset_configs/d.json'}))
    (d / 'dataset_configs' / 'd.json').write_text(json.dumps({'database': 'db1'}))
    return str(d) + '/'


def test_change_queryset_unknown_name_raises(tmp_path):
    cfg = ConfigHandler(config_directory=_write_config(tmp_path))
    with pytest.raises(ValueError, match='qs_a, qs_b'):
        cfg.change_queryset('nope')


def test_change_queryset_by_name_and_number(tmp_path):
    cfg = ConfigHandler(config_directory=_write_config(tmp_path))
    cfg.change_queryset('qs_b')
    assert cfg.queryset_name == 'qs_b'
    cfg.change_queryset(1)
    assert cfg.queryset_name == 'qs_a'


# -------------------------------------------- Lathe.keyword_search forwarding
def _lathe_with_mocks():
    lathe = Lathe.__new__(Lathe)
    lathe.max_qm_size, lathe.max_cjn_size, lathe.topk_cns = 3, 5, 5
    lathe.configuration = (5, 1, 9)
    lathe.tokenizer = Tokenizer()
    lathe.index_handler = MagicMock()
    lathe.database_handler = MagicMock()
    lathe.similarity = MagicMock()
    lathe.keyword_match_handler = MagicMock()
    lathe.keyword_match_handler.schema_keyword_match_generator.return_value = []
    lathe.keyword_match_handler.value_keyword_match_generator.return_value = []
    lathe.query_match_handler = MagicMock()
    lathe.query_match_handler.generate_query_matches.return_value = []
    lathe.query_match_handler.rank_query_matches.return_value = []
    lathe.candidate_network_handler = MagicMock()
    lathe.candidate_network_handler.generate_cns.return_value = []
    return lathe


def test_keyword_search_forwards_instance_attributes():
    lathe = _lathe_with_mocks()
    lathe.max_qm_size, lathe.max_cjn_size, lathe.topk_cns = 2, 4, 10
    lathe.keyword_search('julia roberts', use_result_class=False)
    qm_kwargs = lathe.query_match_handler.generate_query_matches.call_args.kwargs
    cn_kwargs = lathe.candidate_network_handler.generate_cns.call_args.kwargs
    assert qm_kwargs['max_qm_size'] == 2
    assert cn_kwargs['max_cn_size'] == 4
    assert cn_kwargs['topk_cns'] == 10


def test_keyword_search_per_call_overrides_and_old_name():
    lathe = _lathe_with_mocks()
    lathe.keyword_search('julia roberts', use_result_class=False, max_cjn_size=3, topk_cns=1)
    cn_kwargs = lathe.candidate_network_handler.generate_cns.call_args.kwargs
    assert cn_kwargs['max_cn_size'] == 3 and cn_kwargs['topk_cns'] == 1
    assert 'max_cjn_size' not in cn_kwargs


def test_keyword_search_eager_flag_follows_configuration():
    lathe = _lathe_with_mocks()
    lathe.keyword_search('julia roberts', use_result_class=False, configuration=(5, 1, 0))
    assert lathe.candidate_network_handler.generate_cns.call_args.kwargs['instance_based_pruning'] is False
    lathe.keyword_search('julia roberts', use_result_class=False)
    assert lathe.candidate_network_handler.generate_cns.call_args.kwargs['instance_based_pruning'] is True


def test_keyword_search_weight_scheme_is_honoured():
    lathe = _lathe_with_mocks()
    lathe.keyword_search('julia roberts', use_result_class=False, weight_scheme=2)
    assert lathe.query_match_handler.rank_query_matches.call_args.args[-1] == 2


def test_quoted_phrase_reaches_compound_filter():
    lathe = _lathe_with_mocks()
    lathe.keyword_search('"julia roberts" films', use_result_class=False)
    args = lathe.keyword_match_handler.filter_kwmatches_by_compound_keywords.call_args.args
    assert args[1] == [['julia', 'roberts']]


# ------------------------------------------------ optional BERT dependencies
def test_import_does_not_load_heavy_bert_dependencies():
    import sys
    already = {m for m in ('torch', 'sentence_transformers', 'sklearn', 'spacy') if m in sys.modules}
    import pylathedb.lathe, pylathedb.candidate_network  # noqa: F401
    loaded_now = {m for m in ('torch', 'sentence_transformers', 'sklearn', 'spacy') if m in sys.modules}
    assert loaded_now == already


def test_default_cjn_ranking_needs_no_bert_model():
    from pylathedb.candidate_network import CandidateNetworkHandler
    assert CandidateNetworkHandler(MagicMock()).get_bert_model(0) is None


def test_bert_ranking_without_extras_gives_clear_error():
    try:
        import sentence_transformers  # noqa: F401
        pytest.skip('bert extra is installed')
    except ImportError:
        pass
    from pylathedb.candidate_network import CandidateNetworkHandler
    with pytest.raises(ImportError, match=r"pylathedb\[bert\]"):
        CandidateNetworkHandler(MagicMock()).get_bert_model(1)


# ------------------------------------------------ index paths and DB engine
def _index_handler(**config):
    from types import SimpleNamespace
    from pylathedb.index import IndexHandler
    return IndexHandler(SimpleNamespace(**config), MagicMock())


def test_index_paths_from_dataset_directory():
    h = _index_handler(dataset_directory='cfg/datasets/imdb')
    assert h._index_path('value_index') == 'cfg/datasets/imdb/value_index'
    assert h._index_path('schema_graph') == 'cfg/datasets/imdb/schema_graph'


def test_index_paths_from_legacy_filepath_entries():
    h = _index_handler(schema_index_filepath='c/idx/imdb_schema_index.pickle',
                       value_index_filepath='c/idx/imdb_value_index.db',
                       schema_graph_filepath='c/idx/imdb_schema_graph.pickle')
    assert h._index_path('schema_index') == 'c/idx/imdb_schema_index.pickle'
    assert h._index_path('value_index') == 'c/idx/imdb_value_index.db'
    assert h._index_path('schema_graph') == 'c/idx/imdb_schema_graph.pickle'


def test_database_engine_url_uses_port_and_escapes_password():
    from types import SimpleNamespace
    from pylathedb.database import DatabaseHandler
    cfg = SimpleNamespace(connection={'user': 'u', 'password': 'p@ss/w:rd', 'host': 'h',
                                      'port': 5433, 'database': 'imdb'})
    db = DatabaseHandler(cfg)
    db.load_engine()
    url = db.engine.url
    assert (url.host, url.port, url.database, url.password) == ('h', 5433, 'imdb', 'p@ss/w:rd')


def test_database_engine_follows_database_change():
    from types import SimpleNamespace
    from pylathedb.database import DatabaseHandler
    cfg = SimpleNamespace(connection={'user': 'u', 'password': 'x', 'host': 'h', 'database': 'imdb'})
    db = DatabaseHandler(cfg)
    db.load_engine()
    first = db.engine
    cfg.connection['database'] = 'mondial'
    pandas_calls = []
    import pylathedb.database.database_handler as mod
    orig = mod.pd.read_sql_query
    mod.pd.read_sql_query = lambda sql, engine: pandas_calls.append(engine.url.database)
    try:
        db.get_dataframe('SELECT 1')
    finally:
        mod.pd.read_sql_query = orig
    assert db.engine is not first and pandas_calls == ['mondial']
