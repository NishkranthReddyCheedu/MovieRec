# 🎬 MovieRec: Multi-Stage Two-Tower Recommender

> A multi-stage movie recommendation system using YouTube's Two-Tower architecture: fast candidate **retrieval** followed by a learned **ranking** stage, served over a FastAPI REST API.

[![CI](https://github.com/NishkranthReddyCheedu/MovieRec/actions/workflows/ci.yml/badge.svg)](https://github.com/NishkranthReddyCheedu/MovieRec/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## 📖 Overview

MovieRec recommends movies to a user from their profile features (id, gender, age bucket, occupation, zip code) using TensorFlow Recommenders (TFRS) models trained on the [MovieLens](https://grouplens.org/datasets/movielens/) dataset:

1. **Retrieval (candidate generation):** a *query tower* embeds the user and a *candidate tower* embeds each movie (its id, title words, genres and release year). The movies closest to the user are found with **ScaNN** (approximate nearest neighbours, fast) or **brute force** (exact).
2. **Ranking (scoring):** a ranking model concatenates the user and movie embeddings and predicts a rating for each candidate, so the shortlist can be re-ordered.

Both towers use per-feature embeddings, a **Deep & Cross Network (DCN)** layer and a dense layer. Retrieval and ranking are trained jointly, exported as TensorFlow `SavedModel`s, and served by a FastAPI app.

## 🎥 Demo

- **Live API:** [PLACEHOLDER: not hosted yet, see [Deployment](#️-deployment)]
- **Screenshot / GIF:** [PLACEHOLDER: e.g. the `/docs` page with a sample request]

## ✨ Features

- Two-tower retrieval model jointly trained with a pointwise ranking loss (`python -m movierec.train`)
- Approximate (ScaNN) **and** exact (brute-force) top-k retrieval, selectable per request
- Movies the user has already rated are filtered out (on by default, switchable per request)
- Batched ranking: one model call per request, not one per movie
- `POST /api/v1/recommendations`: retrieval + ranking in one call, with movie titles
- Strict input validation, an optional API key, Prometheus metrics at `/metrics`
- Listwise ranking experiment notebook with RMSE and NDCG
- Pre-processed, de-duplicated MovieLens **100k** and **1m** datasets in compact Parquet files
- Tests, linting (ruff + pre-commit), CI, a Dockerfile and a Codespaces dev container

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Modelling | TensorFlow 2.20 with Keras 2 (`tf-keras`), TensorFlow Recommenders 0.7.7 |
| Nearest-neighbour search | ScaNN 1.4.2 (Linux x86-64), TFRS BruteForce |
| Data | pandas, PyArrow / Parquet |
| API | FastAPI, Pydantic v2, Uvicorn |
| Monitoring | Prometheus (`prometheus-fastapi-instrumentator`) |
| Quality | pytest, ruff, pre-commit, GitHub Actions |
| Packaging | Docker, Dev Containers |

## ⚙️ How It Works

```mermaid
flowchart LR
    subgraph Offline["Offline: python -m movierec.train"]
        D[(MovieLens Parquet<br/>data/)] --> P[data.py<br/>clean + split]
        P --> T[Embedding → Tower → DCN<br/>Retrieval + Ranking]
        T --> E[[export.py<br/>models/: scann · brute · ranking<br/>+ metadata.json]]
    end
    subgraph Online["Online: python -m movierec.api"]
        C[Client] -- user features --> A[FastAPI<br/>validation · API key]
        A --> R[inference.py<br/>retrieve → filter seen → rank]
        R -- ranked movies --> C
    end
    E --> R
    D --> R
```

## 🗂 Project Structure

```text
.
├── .devcontainer/devcontainer.json  # Codespaces / VS Code: Python 3.12 + `make install`
├── .github/workflows/ci.yml         # lint, tests, Docker build + smoke test
├── deploy/huggingface-space/        # README header for a Hugging Face Space
├── docs/TESTING_GUIDE.md            # Step-by-step testing guide for beginners (our data or yours)
├── data/                            # MovieLens 100k & 1m (movies / users / ratings .parquet)
├── models/                          # Exported SavedModels + metadata.json (100k, served by the API)
├── notebooks/
│   ├── train_retrieval.ipynb        # Step-by-step version of the training pipeline
│   └── train_ranking.ipynb          # Listwise ranking experiment (RMSE, NDCG)
├── scripts/
│   ├── dataset.py                   # Rebuild data/*.parquet from TensorFlow Datasets
│   ├── prepare_data.py              # Turn your own CSV files into training data
│   ├── evaluate.py                  # Train on the past, score on the future, vs a popularity baseline
│   └── demo_client.py               # Example client for a running API
├── src/movierec/
│   ├── config.py                    # Settings from environment variables (all optional)
│   ├── features.py                  # Feature names and dtypes shared by training and serving
│   ├── data.py                      # Load / clean / split the Parquet files
│   ├── model/                       # Embedding, Tower, Retrieval, ranking models, RecommenderModel
│   ├── train.py                     # Training CLI
│   ├── export.py · artifacts.py     # SavedModel export and model-directory layout
│   ├── inference.py                 # Recommender used by the API
│   ├── utils.py                     # Notebook helpers (listwise sampling, plots)
│   └── api/                         # FastAPI app, request/response schemas, `python -m movierec.api`
├── tests/                           # pytest: config, data, API, end-to-end train → serve
├── Dockerfile · .dockerignore
├── pyproject.toml                   # Package metadata, ruff and pytest config
├── requirements.txt                 # Pinned runtime dependencies (API / Docker)
├── requirements-dev.txt             # Pinned runtime + training + dev dependencies
├── Makefile · .env.example · .pre-commit-config.yaml · LICENSE
```

## 🚀 Getting Started

> **New here?** [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md) walks you through installing, testing and evaluating the recommender, with our data or with your own CSV files, one command at a time.

### Prerequisites

- **Python 3.12** on **Linux x86-64** (ScaNN has no macOS/Windows wheels; use Docker or a Codespace there)
- About 3 GB of free disk space for TensorFlow

### Option A: GitHub Codespaces / Dev Container (recommended)

Open the repository in a Codespace (or *Reopen in Container* in VS Code). The dev container uses Python 3.12 and runs `make install` for you. Then skip to [Run the API](#run-the-api).

> Codespace created before the dev container existed? Run **Codespaces: Rebuild Container** from the command palette. The default Codespaces image uses Python 3.14, which TensorFlow 2.20 and ScaNN do not support.

### Option B: Local

```bash
make install          # creates .venv with Python 3.12, installs everything, sets up pre-commit
source .venv/bin/activate
```

`make install` needs a `python3.12` that includes the `venv` module (on Debian/Ubuntu: `apt install python3.12-venv`); use another interpreter with `make install PYTHON=/path/to/python3.12`. Only need the API? Run `make install-runtime` instead.

### Configuration (optional)

Everything has a default, so this step is optional. To change a setting, copy the template:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `PORT` / `API_PORT` | `8000` | Listening port; `PORT` (set by hosting platforms) wins |
| `API_HOST` | `0.0.0.0` | Bind address |
| `API_WORKERS` | `1` | Uvicorn workers (each loads its own copy of the models) |
| `API_RELOAD` | `false` | Auto-reload on code changes (development only) |
| `API_LOG_LEVEL` | `info` | `critical` … `trace` |
| `MODEL_DIR` | `models` | Exported models (output of `make train`) |
| `DATA_DIR` | `data` | Parquet files |
| `API_KEY` | *(empty)* | If set, `/api/v1/*` requires the header `X-API-Key: <value>` |
| `CANDIDATE_POOL` | `100` | Movies `/api/v1/recommendations` retrieves and ranks before returning `top_k` |

Invalid values stop the server at start-up with a message naming the variable.

### Train the models

Trained models for MovieLens 100k are already committed in `models/`, so this step is optional. To retrain:

```bash
make train                                   # = python -m movierec.train
python -m movierec.train --help              # options: --dataset 100k|1m, --epochs, --output, ...
```

Training validates on the **newest** 20% of the ratings (a past-vs-future check, like live use), stops early at the best epoch, then trains again on **all** ratings for that many epochs, so the newest movies are in the served model. On a 2-core Codespace this takes about 3–4 minutes. Validation metrics, the same top-k accuracy for a "most popular movies" baseline (`popularity_baseline/...`) and the training configuration are saved in `models/metadata.json`. To measure quality on held-out future ratings, see [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md). The export is written to a temporary folder and swapped in only when complete, so a failed run never breaks the served models.

### Run the API

```bash
make serve                                   # = python -m movierec.api
```

Open `http://localhost:8000/docs` for interactive documentation, or try:

```bash
curl -X POST http://localhost:8000/api/v1/recommendations \
  -H "Content-Type: application/json" \
  -d '{"user": {"user_id": "138", "user_gender": 1, "user_zip_code": "53211",
                "user_bucketized_age": 45.0, "user_occupation_label": 4},
       "top_k": 5}'
```

Or run the example client against the running API: `make demo`.

### API reference

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/api/v1/recommendations` | `user`, `top_k` (1–100, default 10), `approximate` (default `true`), `exclude_seen` (default `true`), `exclude_movie_ids` (optional list) | The `top_k` best of `CANDIDATE_POOL` retrieved movies, with title, year and predicted rating |
| `POST` | `/api/v1/retrieval` | same as above | `movie_ids`, best first |
| `POST` | `/api/v1/ranking` | `user`, `movies` (1–100 of `movie_id`, `movie_title`, `movie_release_year` or `null`, optional `movie_genres` list) | `scores` in request order |
| `GET` | `/api/healthcheck` | – | Status, dataset, number of movies |
| `GET` | `/metrics` | – | Prometheus metrics |

`user` fields: `user_id` (string), `user_gender` (0/1), `user_zip_code` (string), `user_bucketized_age` (number), `user_occupation_label` (0–21 in MovieLens). Unknown users still get recommendations based on their other features.

The movies a user has rated are read from `DATA_DIR` when the server starts and are skipped by default (`exclude_seen`). To also skip movies rated since then, send their ids in `exclude_movie_ids`. New users, movies and ratings are learned only when you retrain and restart the server.

### Development

```bash
make test        # pytest, about 30 s (includes an end-to-end train → export → serve test)
make lint        # ruff check + format check
make format      # auto-fix
```

pre-commit runs ruff on every commit. CI runs lint, the tests, and builds and smoke-tests the Docker image.

## 📊 Dataset

Different versions of the [MovieLens](https://grouplens.org/datasets/movielens/) dataset are used for both training and evaluation. Because the original datasets are highly redundant, the script [dataset.py](scripts/dataset.py) generates separate files for movies, users and ratings. This removes duplication, reduces the size of each dataset, and handles feature engineering and feature selection for the task. This layout is closest to the data available in a production environment.

| Version | Users | Movies | Ratings |
|---|---|---|---|
| `100k` | 943 | 1,682 | 100,000 |
| `1m` | 6,040 | 3,706 | 1,000,209 |

### Feature Selection
- Retained all features from the original dataset, except for `raw_user_age`, which is only available in the `100k` version of the dataset.
- Removed `user_occupation_text` since `user_occupation_label` was derived from it, making it redundant.

### Feature Engineering
- Most `movie_title` values include the release year in parentheses. The year is extracted into its own feature. Movies without a listed year are stored as `NaN` and mapped to the placeholder `"-1"` during both training and serving (the API returns `null`).
- Converted the `user_gender` feature from boolean values to integer representations.
- `movie_genres` (a list of genre ids, or `"Comedy|Drama"` text in custom CSV files) becomes space-separated tokens embedded like a short text; movies without genres get the token `nogenre`.

To rebuild the files: `pip install tensorflow-datasets && python scripts/dataset.py --size 100k`.

**Credit:** MovieLens data is provided by [GroupLens Research](https://grouplens.org/datasets/movielens/), University of Minnesota. F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4. Its [usage terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) require attribution, forbid commercial use without permission and restrict redistribution. [PLACEHOLDER: confirm that committing the derived Parquet files is acceptable, or switch to downloading them with `scripts/dataset.py`.]

## ☁️ Deployment

The repository ships a production `Dockerfile` (non-root user, healthcheck, runtime dependencies only, models baked in):

```bash
docker build -t movierec .
docker run -p 8000:8000 movierec               # add -e API_KEY=... to protect the API
```

### Hugging Face Spaces (free, recommended)

Spaces' free CPU tier (2 vCPU, 16 GB RAM) runs this image as-is.

1. Create a Space at <https://huggingface.co/new-space> → SDK **Docker** → *Blank*.
2. Install the Hugging Face CLI and log in with an access token (write scope):
   ```bash
   pip install -U huggingface_hub
   hf auth login
   ```
3. Upload the project, then the Space's own README (its header sets `sdk: docker` and `app_port: 8000`):
   ```bash
   hf upload <your-user>/movierec . --repo-type=space \
     --exclude ".git/*" ".venv/*" "notebooks/*" "tests/*" "README.md"
   hf upload <your-user>/movierec deploy/huggingface-space/README.md README.md --repo-type=space
   ```
   `hf upload` stores the binary files (models, Parquet) the way the Hub requires; a plain `git push` of them is rejected.
4. Optional: set `API_KEY` under *Settings → Variables and secrets* (as a **secret**).
5. Wait for the build, then open `https://<your-user>-movierec.hf.space/docs`.

*(These steps need a Hugging Face account and have not been run as part of this repository's checks; the Docker image itself is built and smoke-tested in CI.)*

Other hosts that run the same image: Google Cloud Run (`--memory 2Gi`, free tier, cold starts of ~15 s) and Render / Railway (paid plans; the 512 MB tiers are too small for TensorFlow).

Live URL: [PLACEHOLDER]

## 🛣 Roadmap

- [ ] Host a public demo and add a screenshot
- [ ] Small web UI on top of `/api/v1/recommendations`
- [ ] Rate limiting at the hosting layer (or `slowapi`) for a public deployment
- [x] Use movie genres and a per-movie embedding
- [ ] Time-based train/validation split to better match production
- [PLACEHOLDER: add your own goals]

## 📚 References

**Videos**
- [Building recommendation systems with TensorFlow](https://www.youtube.com/playlist?list=PLQY2H8rRoyvy2MiyUBz5RWZr5MPFkV3qz)

**Papers**
- [Deep Neural Networks for YouTube Recommendations](https://research.google.com/pubs/archive/45530.pdf)

**Libraries**
- [TensorFlow Ranking (TFR)](https://github.com/tensorflow/ranking)
- [TensorFlow Recommenders (TFRS)](https://github.com/tensorflow/recommenders)

## 🤝 Contributing

Contributions are welcome and greatly appreciated! If you have an idea for improvement, or find a bug, please open an [issue](https://github.com/NishkranthReddyCheedu/MovieRec/issues) or a [pull request](https://github.com/NishkranthReddyCheedu/MovieRec/pulls). Run `make lint test` before submitting.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 👤 Author

- Original author: **Keivan Ipchi Hagh** (copyright holder per [LICENSE](LICENSE)): [multi-stage-two-tower-recommender](https://github.com/keivanipchihagh/multi-stage-two-tower-recommender)
- Maintainer of this fork: [@NishkranthReddyCheedu](https://github.com/NishkranthReddyCheedu)
