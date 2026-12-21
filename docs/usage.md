# Usage guide

This guide is based on the library source (`src/pylathedb`) and on the [demo notebook](../demo/PyLatheDB_DEMO.ipynb).

- [1. Installation](#1-installation)
- [2. Configuration](#2-configuration)
- [3. Creating and loading indexes](#3-creating-and-loading-indexes)
- [4. Running a keyword search](#4-running-a-keyword-search)
- [5. Reading the results](#5-reading-the-results)
- [6. Parameters](#6-parameters)
- [7. Batch runs and evaluation](#7-batch-runs-and-evaluation)
- [8. Optional: BERT-based CJN ranking](#8-optional-bert-based-cjn-ranking)
- [9. Troubleshooting](#9-troubleshooting)

## 1. Installation

```bash
pip install pylathedb
```

Dependencies declared by the package: `nltk`, `psutil`, `psycopg2-binary`, `matplotlib`, `prettytable`, `pandas`, `graphviz`, `ipython`. Python 3.8 or later.

You also need:

| Need | Why |
|---|---|
| PostgreSQL | The database to search. Value matching uses PostgreSQL full-text search (`tsvector` columns) |
| Graphviz binary (`dot`) | `graphviz` is only a Python wrapper. Drawing graphs fails without the binary: `brew install graphviz` or `apt install graphviz` |
| Jupyter | `LatheResult` renders best in a notebook (it uses `IPython.display`) |
| NLTK data | `stopwords` is downloaded automatically on first use. The demo also downloads `wordnet` and `omw-1.4`, which the schema similarity needs |

## 2. Configuration

`Lathe` reads JSON files from a *config directory*:

```python
lathe = Lathe(config_directory='./config/')   # note the trailing slash
```

The directory has three kinds of files. The ready-made set for the demo is in the [shared Drive folder](https://drive.google.com/drive/folders/1Xz3mPN0NC7xdIETKZlFDTcqcU6lsVUYD?usp=sharing).

```text
config/
├── config.json                  # general settings, DB connection, and which queryset is active
├── queryset_configs/*.json      # one per query set (name, queryset file, golden standards, dataset config)
└── dataset_configs/*.json       # one per database (database name, index files, attributes file)
```

The entries the code recognises (`ConfigHandler.known_entries`) are:

| Key | Meaning |
|---|---|
| `connection` | `psycopg2.connect` kwargs: `host`, `port`, `user`, `password`, … The `database` value is filled in from the dataset config |
| `logging_mode` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `create_index` | If `false`, `create_indexes()` does nothing |
| `results_directory`, `plots_directory` | Output folders |
| `queryset_config_filepath`, `dataset_config_filepath` | Which queryset and dataset are active |
| `queryset_filepath`, `queryset_name` | The JSON list of `{"keyword_query": ...}` items |
| `attributes_filepath` | Optional JSON list `[{"table": ..., "attributes": [...]}]`. If `null`, attributes come from `information_schema` |
| `dataset_directory` | Folder that holds the indexes (`schema_graph`, `schema_index`, `value_index`) |
| `schema_index_filepath`, `value_index_filepath`, `schema_graph_filepath` | Older alternative to `dataset_directory`: one path per index. Still supported |

Any key ending in `_filepath` or `_directory` is automatically prefixed with the config directory.

You can switch dataset and queryset at run time. The call also reloads the indexes:

```python
lathe.change_queryset()      # no argument: lists the available query sets
# 01 - coffman_imdb
# 02 - coffman_mondial
lathe.change_queryset(2)     # by number
lathe.change_queryset('coffman_mondial')   # or by name
```

## 3. Creating and loading indexes

Lathe uses three structures:

| Index | Built from | Used for |
|---|---|---|
| **Schema graph** | Foreign keys (cardinality `1:1` or `N:1` is detected) | Joining tables into CJNs |
| **Schema index** | Table and attribute names | Matching schema keywords (SKMs) |
| **Value index** | Every attribute value in the database | Matching value keywords (VKMs), with TF/IAF weights |

```python
lathe.create_indexes()   # slow, once per database
lathe.load_indexes()     # every session
```

Creating the value index is the expensive step. It builds *partial* indexes on disk, merges them, and computes the norms. The memory cap defaults to 20 GB (`max_memory_allowed` in `IndexHandler.create_partial_value_indexes`).

## 4. Running a keyword search

```python
result = lathe.keyword_search('julia roberts films')
```

| Call | Behaviour |
|---|---|
| `keyword_search('some words')` | Runs the query |
| `keyword_search(12)` | Runs the 12th query of the active queryset |
| `keyword_search()` | Prints the numbered list of queries in the active queryset and returns `None` |

Per-call overrides are keyword arguments:

```python
lathe.keyword_search(
    'saint kitts cambodia organization',
    configuration=(5, 1, 9),   # num_qms, cjns_per_qm, max_database_accesses
)
```

Punctuation is stripped and the query is lower-cased. Stop words and one-letter words are removed (`will` is kept). Words inside `"quotes"` form a compound keyword: a value match may contain all of its words or none of them.

## 5. Reading the results

`keyword_search` returns a `LatheResult`.

| Method | Output |
|---|---|
| `result.kms()` | Schema KMs, then value KMs. Also `result.skms()` and `result.vkms()` |
| `result.qms(top_k=0)` | Ranked query matches |
| `result.cjns(...)` | Ranked CJNs, with the options below |
| `result.data` | The raw `dict`, which is JSON-serializable |

`result.cjns()` options:

| Option (aliases) | Default | Shows |
|---|---|---|
| `text` (`show_str`) | `False` | Indented text form of the CJN |
| `graph` (`show_graph`) | `True` | Graphviz drawing |
| `sql` (`show_sql`) | `False` | The generated SQL |
| `df` (`show_df`, `jnts`) | `True` | A pandas `DataFrame` with the first `head` rows (5) |
| `top_k` | `0` (all) | Stop after *k* CJNs |
| `head` | `5` | Rows shown per CJN |

`result.data` contains:

```text
keyword_query, keywords, query_matches, candidate_networks,
elapsed_time {km, skm, vkm, qm, cn, total}, num_keyword_matches,
num_query_matches, num_candidate_networks,
schema_keyword_matches, value_keyword_matches   (if show_kms_in_result)
```

Pass `use_result_class=False` to get this `dict` directly.

### Reading the notation

```text
PERSON.v(name{roberts,julia})     value match: both words found in PERSON.name
MOVIE.s(*{films})                 schema match: "films" refers to the MOVIE table
MOVIE.s(*{films}).v(title{...})   one QM node can carry both a schema and a value match
```

In the CJN text form, `<` and `>` show the edge direction. For example, `PERSON … <CASTING … >MOVIE` means that `CASTING` has a foreign key to each of `PERSON` and `MOVIE`.

## 6. Parameters

| Parameter | Set with | Default | Description |
|---|---|---|---|
| `max_qm_size` | `lathe.max_qm_size` or kwarg | 3 | Max KMs per QM |
| `max_cjn_size` | `lathe.max_cjn_size` or kwarg | 5 | Max tables per CJN |
| `topk_cns` | `lathe.topk_cns` or kwarg | 5 | CJNs returned overall |
| `configuration` | `lathe.configuration` or kwarg | `(5, 1, 9)` | See below |
| `repeat` | kwarg | 1 | Run the search *n* times and report the minimum time per phase (for benchmarking) |
| `assume_golden_qms` | kwarg | `False` | Skip KM/QM generation and use the golden-standard QMs (to evaluate CJN generation alone) |
| `input_desired_cn` | kwarg | `False` | Hand the golden CJN to the generator, for debugging |
| `skip_cn_generations` | kwarg | `False` | Stop after QMs |
| `show_kms_in_result` | kwarg | `True` | Keep SKMs/VKMs in the result |
| `use_result_class` | kwarg | `True` | Return a `LatheResult`, or a plain `dict` |

`configuration = (num_qms, num_cjns_per_qm, num_probed_cjns)`:

- `num_qms`: how many top QMs are turned into CJNs.
- `num_cjns_per_qm`: how many CJNs to produce for each QM.
- `num_probed_cjns`: the **eager evaluation** budget, meaning how many candidate CJNs per QM may be run against the database to check they return tuples. `0` turns eager evaluation off (`instance_based_pruning=False`).

Choosing them:

| Goal | Setting |
|---|---|
| Fast, no DB probing | `(5, 1, 0)`. Fast, but CJNs may be empty |
| Give the user several interpretations | `(5, 5, 0)` |
| Prefer CJNs that return rows | `(5, 1, 9)`, the default |

See the [`saint kitts cambodia organization` example](../README.md#why-eager-evaluation-matters).

## 7. Batch runs and evaluation

```python
data = lathe.run_queryset(export_results=True, approach='standard')
evaluated = lathe.evaluate_queryset(data)
```

- `run_queryset` runs every query in the active queryset. It loads only the index entries for the keywords used, which saves memory. With `export_results=True` it writes `results_directory/<queryset>-<approach>-NNN.json`.
- `evaluate_queryset` compares the results with the golden standards (the `coffman_*` query sets include them) and reports QM and CJN ranking quality (MRR and P@k up to `max_k`, default 10), plus performance and counts of KMs, QMs and CJNs.
- `preprocessed_results={query: result}` lets you reuse earlier results.

## 8. Optional: BERT-based CJN ranking

Besides the classic Lathe score, CJNs can be ranked by comparing the keyword query with a *snapshot* of the rows each CJN returns, using sentence embeddings (`all-mpnet-base-v2`). This needs extra dependencies, which are **not** installed by default because they are large (PyTorch):

```bash
pip install "pylathedb[bert]"
python -m spacy download en_core_web_sm   # only for use_ner=True
```

```python
result = lathe.keyword_search(
    'julia roberts films',
    cjn_ranking_method=1,     # 0 = classic score (default, no extra dependencies)
    bert_similarity='cos',    # 'cos', 'dot' or anything else for euclidean distance
    snapshot_method='first',  # 'first', 'max_length', 'bow_size' or 'random'
    snapshot_size=512,        # rows taken from each CJN's result
)
```

| `cjn_ranking_method` | CJN score |
|---|---|
| `0` | Classic Lathe score (query match score / CJN size). No embeddings |
| `1` | One sentence per row; the score is the mean similarity with the query |
| `2` | All rows joined into a single sentence |
| `3` | One sentence per CJN, listing the values of each attribute |
| `4` | The whole snapshot as plain text |

`use_ner=True` additionally finds compound keywords in the query with spaCy named-entity recognition. Without the extras, asking for these options raises an `ImportError` that names the missing package. The model is downloaded the first time it is used.

## 9. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `FileNotFoundError: ../config/config.json` | `config_directory` defaults to `../config/`. Pass `config_directory='./config/'` |
| NLTK `stopwords` missing | They are downloaded automatically on first use. Offline? Run `nltk.download('stopwords')` beforehand |
| `ExecutableNotFound: dot` | Install the Graphviz binary |
| CJN `df` is empty for all CJNs | Turn on eager evaluation (`configuration=(5,1,9)`) |
| `psycopg2.OperationalError` | Check `connection` in `config.json` and that the DB for the active dataset exists |
