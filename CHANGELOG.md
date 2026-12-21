# Changelog

## Unreleased

### Added
- BERT-based CJN ranking (`cjn_ranking_method`, `bert_similarity`, `snapshot_method`, `snapshot_size`) and spaCy NER for compound keywords (`use_ner`). These need `pip install "pylathedb[bert]"`; the default ranking is unchanged and needs no extra dependencies.
- `CandidateNetworkHandler.get_bert_model()`, which loads the embedding model on first use. Before, creating the handler loaded it.
- `sqlalchemy` and `tqdm` are now dependencies.

### Changed
- Indexes can be located with a single `dataset_directory` entry in the dataset config. The older `schema_index_filepath`, `value_index_filepath` and `schema_graph_filepath` entries still work.
- `DatabaseHandler.get_dataframe` runs through SQLAlchemy with a statement timeout (100 s). The connection URL uses the configured port (default 5432) and escapes special characters in the password. The engine is rebuilt when the active database changes.

### Fixed
- `BERTHandler.encode` used an undefined `model` and `embeddings` for `multi-qa-mpnet-base-dot-v1`.
- `Graph.show()` and `CandidateNetwork.show()` import `display`.

## 1.0.10

### Fixed
- `max_qm_size`, `max_cjn_size` and `topk_cns` set on `Lathe` (or passed per call) are now forwarded to the generators. Before, they were silently ignored. `max_cjn_size` is translated to the generator's `max_cn_size`.
- A user-supplied `weight_scheme` is no longer overwritten with `0`.
- `"quoted phrases"` are now treated as compound keywords.
- `ConfigHandler.change_queryset('unknown')` raises `ValueError` instead of silently choosing the last query set. `set_logging_level` no longer raises `AttributeError`.
- `DatabaseHandler.exec_sql` no longer raises `UnboundLocalError` for statements that return no rows.
- `KeywordMatch.has_value_mmapings` and `has_schema_mmapings` no longer raise `NameError`.
- `schema_graph.show()` imports `display`.
- NLTK stop words are loaded (and downloaded if missing) on first use instead of at import.

### Changed
- `topk_cns` now defaults to `5`, as documented. The generator's own default of `20` used to apply when it was not passed explicitly. Set `lathe.topk_cns = 20` for the old behaviour.
- `Lathe.load_indexes(**kwargs)` forwards arguments such as `keywords=` to the index handler.
- `ipython` is a declared dependency, `requirements.txt` lists every dependency, and `python_requires` is `>=3.8`.
- License metadata is `GPL-3.0-or-later`.

### Added
- Unit tests that need no database (`tests/unit`), run in CI.
- `CITATION.cff`, documentation in `docs/`, and a rewritten README.
