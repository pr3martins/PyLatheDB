# Architecture

This page explains what happens between `lathe.keyword_search('julia roberts films')` and the rows you get back. The examples are the real outputs from the [demo notebook](../demo/PyLatheDB_DEMO.ipynb).

## Pipeline

```text
 keyword query
      │
      ▼
 1. Tokenizer ──────────────  lower-case, strip punctuation, drop stop words
      │
      ├─► 2a. Schema KM generation  (SchemaIndex)  ─┐
      └─► 2b. Value  KM generation  (ValueIndex)   ─┤
                                                    ▼
                                      3. Query Match generation
                                         (minimal, total covers of the keywords)
                                                    │
                                                    ▼
                                      4. QM ranking (TF/IAF, similarity)
                                                    │
                                                    ▼
                                      5. CJN generation over the SchemaGraph
                                         (+ optional eager evaluation on the DB)
                                                    │
                                                    ▼
                                      6. CJN → SQL → PostgreSQL → DataFrame
```

`Lathe.keyword_search` ([`lathe.py`](../src/pylathedb/lathe.py)) runs these steps and records the time of each phase (`km`, `skm`, `vkm`, `qm`, `cn`, `total`) in the result.

### Step 1. Tokenizing

[`utils/tokenizer.py`](../src/pylathedb/utils/tokenizer.py) lower-cases the query, replaces punctuation with spaces (it keeps `_` and `.`), and drops NLTK English stop words and one-letter tokens. `julia roberts films` becomes `['julia', 'roberts', 'films']`.

### Step 2. Keyword matches

A **keyword match** (KM) says that some keywords correspond to a database element.

- **SKM**: the keyword resembles a table or attribute name. It is found with the schema index and a similarity function. Here `films` matches the `MOVIE` table:

  ```text
  MOVIE.s(*{films})
  ```

- **VKM**: the keywords occur in the values of an attribute. They are found with the inverted value index. Each keyword, and each *group* of keywords that co-occur in the same attribute, produces a match:

  ```text
  PERSON.v(name{julia})        PERSON.v(name{roberts})       PERSON.v(name{roberts,julia})
  CHARACTER.v(name{julia})     MOVIEINFO.v(info{roberts,julia})
  MOVIE.v(title{films})        MOVIE.v(title{roberts,julia})   ...
  ```

The demo found 1 SKM and 15 VKMs for this query. `filter_kwmatches_by_compound_keywords` then filters the VKMs.

### Step 3. Query matches

A **query match** (QM) is a set of KMs that is a **total** cover (every keyword is explained) and **minimal** (removing any KM would leave a keyword uncovered). [`QueryMatchHandler.generate_query_matches`](../src/pylathedb/query_match/query_match_handler.py) enumerates combinations of KMs of size 1 to `max_qm_size` and keeps the covers.

### Step 4. Ranking QMs

QMs are scored with the TF/IAF weights stored in the value index and the schema similarity, then cut to `num_qms`. The top five for the example:

| # | Query match | Reading |
|---|---|---|
| 1 | `{MOVIE.s(*{films}), PERSON.v(name{roberts,julia})}` | movies of a person named *Julia Roberts* ✔ |
| 2 | `{MOVIE.s(*{films}).v(title{roberts,julia})}` | movies whose *title* contains the two words |
| 3 | `{MOVIE.s(*{films}), MOVIEINFO.v(info{roberts,julia})}` | movies whose *info* mentions them |
| 4 | `{MOVIE.s(*{films}), PERSON.v(name{julia}), PERSON.v(name{roberts})}` | two different people |
| 5 | `{MOVIE.v(title{films}), PERSON.v(name{roberts,julia})}` | a movie *titled* "films" |

### Step 5. Candidate Joining Networks

The QM says *what* to match. The CJN says *how* to connect it. [`CandidateNetworkHandler`](../src/pylathedb/candidate_network/candidate_network_handler.py) searches the schema graph for a join tree that includes every table in the QM, and that is *sound* (valid by the foreign keys), unique, and not larger than `max_cjn_size`. The search can add tables the user never mentioned, such as the bridge table `CASTING`.

The schema graph is built from foreign keys:

<p align="center"><img src="images/imdb-schema-graph.svg" alt="IMDb schema graph" /></p>

Here are the five CJNs, one per QM, for `julia roberts films`:

| QM | CJN |
|---|---|
| 1 | <img src="images/cjn-julia-roberts-films-1.svg" alt="PERSON - CASTING - MOVIE"/> |
| 2 | <img src="images/cjn-julia-roberts-films-2.svg" alt="MOVIE only"/> |
| 3 | <img src="images/cjn-julia-roberts-films-3.svg" alt="MOVIEINFO - MOVIE"/> |
| 4 | <img src="images/cjn-julia-roberts-films-4.svg" alt="PERSON - CASTING - MOVIE - CASTING - PERSON"/> |
| 5 | <img src="images/cjn-julia-roberts-films-5.svg" alt="PERSON - CASTING - MOVIE.v"/> |

CJN 4 shows why a QM with two keyword matches on the same table makes a bigger CJN: two different `PERSON` nodes must star in the same movie (the generated SQL adds `ctid <>` conditions so the two roles can't be the same tuple).

#### Eager evaluation

With `num_probed_cjns > 0` (`instance_based_pruning=True`), the handler checks candidate CJNs against the database with `SELECT EXISTS (...)` and discards empty ones, up to `max_database_accesses` probes per QM. This is the difference on the Mondial query `saint kitts cambodia organization`:

| Without (`(5,5,0)`): all 10 CJNs empty | With (`(5,1,9)`): rows returned |
|---|---|
| <img src="images/cjn-mondial-no-eager-1.svg" alt="COUNTRY - CITY - ORGANIZATION - IS_MEMBER - COUNTRY"/> | <img src="images/cjn-mondial-eager-1.svg" alt="COUNTRY - IS_MEMBER - ORGANIZATION - IS_MEMBER - COUNTRY"/> |

The second eager CJN uses `ORGANIZATION.v(name{organization})`, a *value* match, instead of a schema match:

<p align="center"><img src="images/cjn-mondial-eager-2.svg" alt="CJN with a value match on organization" /></p>

This matters because the user's word `organization` is ambiguous: it can be the table or part of an organization's name. Eager evaluation lets the data pick one.

### Step 6. SQL and tuples

[`CandidateNetwork.get_sql_from_cn`](../src/pylathedb/candidate_network/candidate_network.py) writes the SQL (joins from foreign keys, `tsvector @@ to_tsquery(...)` for value matches, `ILIKE` for non-text columns, `ctid <>` for repeated tables, `LIMIT 1000`). [`DatabaseHandler.get_dataframe`](../src/pylathedb/database/database_handler.py) runs it and returns a pandas `DataFrame`.

## Source map

| Package | Responsibility | Key classes |
|---|---|---|
| [`lathe.py`](../src/pylathedb/lathe.py) | Public entry point and orchestration | `Lathe` |
| [`index/`](../src/pylathedb/index) | Build, persist and load the three indexes | `IndexHandler`, `ValueIndex`, `SchemaIndex`, `SchemaGraph`, `BabelHash` |
| [`database/`](../src/pylathedb/database) | PostgreSQL access, FK discovery, table scanning for indexing | `DatabaseHandler`, `DatabaseIter` |
| [`keyword_match/`](../src/pylathedb/keyword_match) | SKM/VKM generation | `KeywordMatchHandler`, `KeywordMatch` |
| [`query_match/`](../src/pylathedb/query_match) | QM generation and ranking | `QueryMatchHandler`, `QueryMatch` |
| [`candidate_network/`](../src/pylathedb/candidate_network) | CJN search, pruning, scoring, SQL generation | `CandidateNetworkHandler`, `CandidateNetwork` |
| [`evaluation/`](../src/pylathedb/evaluation) | Golden standards, MRR/P@k, timing | `EvaluationHandler` |
| [`utils/`](../src/pylathedb/utils) | Config, tokenizer, similarity, TF/IAF, graph, result display, logging | `ConfigHandler`, `Tokenizer`, `Similarity`, `Graph`, `LatheResult` |

Further reading: [usage guide](usage.md)
