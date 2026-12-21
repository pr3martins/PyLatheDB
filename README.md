# PyLatheDB

[![PyPI](https://img.shields.io/pypi/v/pylathedb.svg)](https://pypi.org/project/pylathedb/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pr3martins/PyLatheDB/blob/main/demo/PyLatheDB_DEMO.ipynb)

**A Python library for Relational Keyword Search (R-KwS) with support to schema references.**

PyLatheDB lets you query a PostgreSQL database with plain keywords, such as `julia roberts films`, and get back SQL queries and the tuples they return. You don't write SQL or need to know the schema.

It is based on **Lathe**, an R-KwS framework that:

- generalizes **Query Matches (QMs)** and **Candidate Joining Networks (CJNs)** so keywords can refer to *schema elements* (tables and attributes) as well as *values*. In `julia roberts films`, `films` refers to the table `MOVIE`, while `julia roberts` refers to a value in `PERSON.name`.
- adds algorithms to generate QMs and CJNs.
- automatically selects the CJNs most likely to match the user's intent.

| | |
|---|---|
| 📦 PyPI | <https://pypi.org/project/pylathedb/> |
| 📓 Demo notebook | [Run on Colab](https://colab.research.google.com/github/pr3martins/PyLatheDB/blob/main/demo/PyLatheDB_DEMO.ipynb) · [static version](demo/PyLatheDB_DEMO.ipynb) |
| 🗄️ Datasets & configs | [Google Drive](https://drive.google.com/drive/folders/1Xz3mPN0NC7xdIETKZlFDTcqcU6lsVUYD?usp=sharing) |

## Publications

| | Paper | Links |
|---|---|---|
| 🎤 **ICDE 2023 (demo)** | P. Martins, A. Afonso, A. da Silva. *PyLatheDB - A Library for Relational Keyword Search with Support to Schema References.* IEEE 39th Int. Conf. on Data Engineering, pp. 3627-3630 | [DOI](https://doi.org/10.1109/ICDE55515.2023.00284) · [IEEE Xplore](https://ieeexplore.ieee.org/document/10184855) · [demo notebook](demo/PyLatheDB_DEMO.ipynb) |
| 📄 **IEEE Access 2023** | P. Martins, A. S. da Silva, A. Afonso, J. Cavalcanti, E. de Moura. *Supporting Schema References in Keyword Queries Over Relational Databases.* vol. 11, pp. 92365-92390 | [DOI](https://doi.org/10.1109/ACCESS.2023.3308908) · [IEEE Xplore](https://ieeexplore.ieee.org/document/10230214) · [arXiv](https://arxiv.org/abs/2203.05921) |
| 🧪 **arXiv 2025** | P. Martins, A. da Silva, J. Moreira, E. de Moura. *Transformer-based Ranking Approaches for Keyword Queries over Relational Databases.* | [arXiv](https://arxiv.org/abs/2503.18768) |
| 🎓 **PhD thesis 2024** | P. R. O. Martins. *Bayesian and neural ranking approaches for supporting schema references in keyword queries over relational databases.* UFAM | [PDF](https://tede.ufam.edu.br/bitstream/tede/10468/9/Tese_PauloMartins_PPGI.pdf) |

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{martins2023pylathedb,
  title     = {PyLatheDB - A Library for Relational Keyword Search with Support to Schema References},
  author    = {Martins, Paulo and Afonso, Ariel and da Silva, Altigran},
  booktitle = {2023 IEEE 39th International Conference on Data Engineering (ICDE)},
  pages     = {3627--3630},
  year      = {2023},
  doi       = {10.1109/ICDE55515.2023.00284}
}

@article{martins2023lathe,
  title   = {Supporting Schema References in Keyword Queries Over Relational Databases},
  author  = {Martins, Paulo and da Silva, Altigran Soares and Afonso, Ariel and Cavalcanti, Jo{\~a}o and de Moura, Edleno},
  journal = {IEEE Access},
  volume  = {11},
  pages   = {92365--92390},
  year    = {2023},
  doi     = {10.1109/ACCESS.2023.3308908}
}
```

</details>

## Documentation

| Document | What's in it |
|---|---|
| [Usage guide](docs/usage.md) | Installation, configuration, every parameter, reading results, batch runs and evaluation |
| [Architecture](docs/architecture.md) | The pipeline step by step, with the example output from the demo notebook, and a map of the source tree |
| [Changelog](CHANGELOG.md) | What changed in each release |

## Installation

```bash
pip install pylathedb
```

Requirements:

- Python 3.8 or later
- a running **PostgreSQL** server with your data
- the [Graphviz](https://graphviz.org/download/) system binary (`dot`) if you want to draw schema graphs and CJNs
- NLTK data, downloaded once:

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Quick start

```python
from pylathedb.lathe import Lathe

lathe = Lathe(config_directory='./config/')  # see docs/usage.md#configuration
lathe.load_indexes()                         # or lathe.create_indexes() the first time

result = lathe.keyword_search('julia roberts films')

result.kms()    # keyword matches
result.qms()    # query matches
result.cjns(top_k=1, text=True, sql=True)   # candidate joining networks + SQL + rows
```

`keyword_search` returns a `LatheResult`. Its methods print and draw the results in a Jupyter notebook.

### What you get back

For `julia roberts films` on the IMDb dataset, PyLatheDB finds that `films` is a *schema* keyword for the `MOVIE` table, and that `julia roberts` is a *value* keyword for `PERSON.name`:

```text
SKMs:  MOVIE.s(*{films})
VKMs:  PERSON.v(name{roberts,julia})   MOVIEINFO.v(info{roberts,julia})   MOVIE.v(title{roberts,julia})  ...

1st QM: {MOVIE.s(*{films}), PERSON.v(name{roberts,julia})}
```

It then joins those matches through the schema graph, and the best CJN is:

<p align="center">
  <img src="docs/images/cjn-julia-roberts-films-1.svg" alt="CJN: PERSON.v(name{roberts,julia}) joined with MOVIE.s(*{films}) through CASTING" />
</p>

The CJN translates to this SQL, which PyLatheDB runs for you:

```sql
SELECT t3.*, t1.name
FROM "person" t1
  JOIN "casting" t2 ON t2.person_id = t1.id
  JOIN "movie"   t3 ON t2.movie_id  = t3.id
WHERE t1.name_tsvector @@ to_tsquery('roberts & julia')
LIMIT 1000;
```

The first rows returned are `20 Something`, `Firehouse`, `Grand Champion`, `Runaway Bride` and so on, all with `name = Roberts, Julia`.

## Key concepts

| Term | Meaning | Notation in output |
|---|---|---|
| **SKM** – Schema Keyword Match | A keyword that names a table or attribute | `MOVIE.s(*{films})` |
| **VKM** – Value Keyword Match | Keywords found in the values of an attribute | `PERSON.v(name{roberts,julia})` |
| **QM** – Query Match | A set of KMs that together cover the whole query | `{MOVIE.s(*{films}), PERSON.v(name{roberts,julia})}` |
| **CJN** – Candidate Joining Network | A join tree over the schema graph that connects the QM's tables | see the figure above |
| **JNT** – Joining Network of Tuples | The actual rows returned by running a CJN | the `df` output |

## Parameters at a glance

| Parameter | Default | Meaning |
|---|---|---|
| `max_qm_size` | 3 | Maximum number of KMs in a QM |
| `max_cjn_size` | 5 | Maximum number of tables in a CJN |
| `topk_cns` | 5 | Number of CJNs returned |
| `configuration` | `(5, 1, 9)` | `(num_qms, num_cjns_per_qm, num_probed_cjns)`. The last value is the budget for *eager evaluation* and `0` turns it off |

### Why eager evaluation matters

With `configuration=(5, 5, 0)`, the keyword query `saint kitts cambodia organization` on the Mondial dataset gives ten CJNs and **every one of them returns no tuples**. The top-ranked one, for example, joins the two countries through `CITY`:

<p align="center"><img src="docs/images/cjn-mondial-no-eager-1.svg" alt="CJN without eager evaluation (returns no tuples)" /></p>

With eager evaluation, `configuration=(5, 1, 9)`, PyLatheDB probes the database while generating CJNs and keeps the ones that have results. It returns the two countries joined through `IS_MEMBER` to an organization, and it lists organizations both countries belong to (FAO, Interpol, UNESCO, WHO and others):

<p align="center"><img src="docs/images/cjn-mondial-eager-1.svg" alt="CJN with eager evaluation (returns tuples)" /></p>

## Schema graphs

PyLatheDB builds a schema graph from the foreign keys of your database. `lathe.index_handler.schema_graph.show()` draws it.

<p align="center">
  <img src="docs/images/imdb-schema-graph.svg" alt="IMDb schema graph" /><br/>
  <em>IMDb</em>
</p>

The Mondial schema graph is larger. See [`docs/images/mondial-schema-graph.svg`](docs/images/mondial-schema-graph.svg).

## Citing

If you use PyLatheDB, please cite the demo paper (GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff)):

> P. Martins, A. Afonso and A. da Silva, "PyLatheDB - A Library for Relational Keyword Search with Support to Schema References," *2023 IEEE 39th International Conference on Data Engineering (ICDE)*, 2023, pp. 3627-3630, doi: [10.1109/ICDE55515.2023.00284](https://doi.org/10.1109/ICDE55515.2023.00284).

For the Lathe framework itself, cite:

> P. Martins, A. S. da Silva, A. Afonso, J. Cavalcanti and E. de Moura, "Supporting Schema References in Keyword Queries Over Relational Databases," *IEEE Access*, vol. 11, pp. 92365-92390, 2023, doi: [10.1109/ACCESS.2023.3308908](https://doi.org/10.1109/ACCESS.2023.3308908). Preprint: [arXiv:2203.05921](https://arxiv.org/abs/2203.05921).

## Contact

- GitHub: <https://github.com/pr3martins/PyLatheDB>
- E-mail: paulo.martins@icomp.ufam.edu.br

## License

Copyright (C) 2020-2023 Paulo Martins.

PyLatheDB is free software, released under the [GNU General Public License v3.0 or later](LICENSE) (`GPL-3.0-or-later`).
