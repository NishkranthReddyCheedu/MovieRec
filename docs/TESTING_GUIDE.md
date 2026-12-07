# Testing MovieRec yourself: a beginner's guide

This guide walks you through testing the recommender step by step, either with
the MovieLens data that ships with the project or with **your own data**. You do
not need to write any code: every step is one command, and each section shows
the output you should expect, so you can tell whether things are working.

| Part | What you do | Time |
|---|---|---|
| [0. Set up](#0-set-up-once) | Install the project | 5–10 min (once) |
| [1. Check the installation](#1-check-the-installation) | Run the automated tests | 1 min |
| [2. Try the API with our data](#2-try-the-api-with-our-data) | Start the server and ask for recommendations | 5 min |
| [3. Measure quality with our data](#3-measure-quality-with-our-data) | Check if the model predicts what users did next | 2 min |
| [4. Use your own data](#4-use-your-own-data) | Prepare, evaluate, train and serve your data | 10 min |
| [5. Read the results](#5-how-to-read-the-results) | Understand what the numbers mean | – |
| [6. Troubleshooting](#6-troubleshooting) | Fix common problems | – |

> **Words used in this guide**
> - **Terminal**: the window where you type commands. Type a command, press *Enter*, wait for it to finish.
> - **Rating**: one row saying "user X gave movie Y a score of Z".
> - **Model**: the trained recommender (files in a folder such as `models/`).
> - **API / server**: a program that keeps the model loaded and answers requests over HTTP.

---

## 0. Set up (once)

You need **Linux on an x86-64 machine with Python 3.12**. On a Mac or on
Windows, the easiest route is a **GitHub Codespace**, which is a Linux machine in your
browser:

1. On the repository page on GitHub, click **Code → Codespaces → Create codespace on main**.
2. Wait until the terminal at the bottom says the setup is done. The codespace
   runs `make install` for you, so skip to step 4.

On your own Linux machine:

```bash
git clone https://github.com/NishkranthReddyCheedu/MovieRec.git
cd MovieRec
make install                # takes a few minutes; downloads TensorFlow (about 3 GB)
```

Then, in **every new terminal**, step 4:

```bash
source .venv/bin/activate   # your prompt now starts with (.venv)
```

> Every command below assumes you are in the `MovieRec` folder and the `.venv` is active.

---

## 1. Check the installation

```bash
make test
```

**Expected:** after about 30 seconds the last line looks like

```text
86 passed, 1 warning in 35s
```

Any `failed` means the installation is broken; see [Troubleshooting](#6-troubleshooting).

---

## 2. Try the API with our data

The project already contains real MovieLens 100k data (`data/`) and a model
trained on it (`models/`).

**Step 2.1: start the server.**

```bash
make serve
```

Wait for `Uvicorn running on http://0.0.0.0:8000`. Leave this terminal open: the
server runs until you press **Ctrl+C**. Lines mentioning `CUDA` or `cuInit` are
harmless; they only mean there is no graphics card, so the CPU is used.

**Step 2.2: open a second terminal** (in VS Code / Codespaces: the **+** icon in the
terminal panel), then run `source .venv/bin/activate` again.

**Step 2.3: ask for recommendations.**

```bash
make demo
```

**Expected:** something like

```text
Top 10 for user 138:
  1. Vertigo (1958)  predicted rating 4.47
  2. Citizen Kane (1941)  predicted rating 4.37
  3. North by Northwest (1959)  predicted rating 4.39
  ...
```

User 138 is a real MovieLens user who gave 5 stars to *Casablanca* and *Bringing
Up Baby*, so old classics are a sensible answer. The list is ordered mainly by how
likely the user is to watch each movie, nudged by the predicted rating, so the
ratings are not strictly descending (see [section 5](#5-how-to-read-the-results)).

**Step 2.4: try any user yourself.** Open <http://localhost:8000/docs> in a browser
(in a Codespace, open the **Ports** tab and click the globe next to port 8000,
then add `/docs` to the address). Click **POST /api/v1/recommendations → Try it out**,
edit the request and click **Execute**. Or from the terminal:

```bash
curl -X POST http://localhost:8000/api/v1/recommendations \
  -H "Content-Type: application/json" \
  -d '{"user": {"user_id": "1", "user_gender": 1, "user_zip_code": "85711",
                "user_bucketized_age": 18.0, "user_occupation_label": 18},
       "top_k": 5}'
```

To look up the real profile of any user (to copy into the request):

```bash
python -c "import pandas as pd; u = pd.read_parquet('data/100k-users.parquet'); print(u[u.user_id == '1'].to_string())"
```

**Step 2.5: stop the server** with **Ctrl+C** in the first terminal.

---

## 3. Measure quality with our data

Seeing a list of movies doesn't tell you whether they are *good* recommendations.
This command tests the model the way it would be used in real life: it trains
only on older ratings and checks whether it predicts what users actually watched
*afterwards*. It also compares the model with a very simple baseline: the most
popular movies the user has not rated yet.

```bash
python scripts/evaluate.py
```

It trains a fresh model in `runs/evaluation/` (the served model in `models/` is
not touched), which takes 3–5 minutes. **Expected output (from our run):**

```text
Step 1: split 100000 ratings by time (cutoff 1998-03-07 02:21): 79999 past / 20001 future
Step 2: training on the past (10 epochs, this takes a few minutes)...
Step 3: comparing recommendations with what users really did next

All future users (301)
                                hit rate  precision  liked hit
  model, retrieval only            79.1%      0.317      72.4%
  model (as served)                75.4%      0.309      68.8%
  most popular baseline            81.1%      0.328      76.1%

Users with past ratings (109)
                                hit rate  precision  liked hit
  model, retrieval only            50.5%      0.154      46.8%
  model (as served)                47.7%      0.152      45.0%
  most popular baseline            50.5%      0.130      46.8%
...
Predicted ratings vs the real future ratings (lower RMSE is better)
  model RMSE                    1.047
  always predict the average    1.119
  correlation with real ratings 0.353  (1 = perfect, 0 = none)

Example: user 1 (265 past ratings, 7 future)
  Rated highest in the past:
    5  Godfather, The
    ...
  Recommended (* = the user really rated it later):
     4.03  One Flew Over the Cuckoo's Nest (1975)
     3.83  E.T. the Extra-Terrestrial (1982)
    ...
  What they actually rated in the future (first 5):
    5  Delicatessen
    ...
```

Your numbers may differ by a few percent because training is random. See
[How to read the results](#5-how-to-read-the-results) for what they mean.

Useful options:

```bash
python scripts/evaluate.py --user 138          # show a different user in the example
python scripts/evaluate.py --dataset 1m        # the bigger MovieLens 1M (about 10x slower)
python scripts/evaluate.py --help              # every option
```

---

## 4. Use your own data

### 4.1 Put your data in CSV files

You need **two** files and can add an optional third one. Excel and Google Sheets can save
any table as CSV (*File → Save as / Download → CSV*). Commas, semicolons and tabs
all work as separators.

**`ratings.csv`** (required): one row per rating.

| Column | Required? | Example | Notes |
|---|---|---|---|
| `user_id` | yes | `42` | letters, digits, `_` `.` `-`, at most 32 characters |
| `movie_id` | yes | `tt0114709` | same rules |
| `rating` | yes | `4.5` | any number scale (1–5, 0.5–5, 1–10, …) |
| `timestamp` | recommended | `964982703` or `2024-05-01` | Unix seconds or a date. Without it, the evaluation can't split by time |

**`movies.csv`** (required): one row per movie.

| Column | Required? | Example | Notes |
|---|---|---|---|
| `movie_id` | yes | `tt0114709` | must match the ids in `ratings.csv` |
| `title` | yes | `Toy Story (1995)` | a year in brackets at the end is moved to `release_year` |
| `release_year` | no | `1995` | |
| `genres` | recommended | `Comedy\|Drama` | separated by `\|` or `,`; helps the model a lot |

**`users.csv`** (optional): one row per user.

| Column | Example | Default if missing |
|---|---|---|
| `user_id` | `42` | – |
| `gender` | `F` / `M` / `0` / `1` | `0` |
| `age` | `25` | `0` |
| `occupation` | `4` (a number 0–100) | `0` |
| `zip_code` | `53211` | `unknown` |

The column names `userId`, `movieId` (MovieLens style) and `user_rating` also
work. Other columns are ignored.

A minimal example you can copy into files to try the process:

```text
ratings.csv                              movies.csv
user_id,movie_id,rating,timestamp        movie_id,title
u1,m1,5,2024-01-03                       m1,The Matrix (1999)
u1,m2,3,2024-01-09                       m2,Titanic (1997)
u2,m1,4,2024-02-11                       m3,Up (2009)
u2,m3,5,2024-02-15
```

> A model needs a lot of data to learn anything: aim for **at least 10,000 ratings
> and 20+ ratings per user**. The tiny example above only proves that the files are read
> correctly; the results from it are meaningless.

**No data of your own yet?** Practise with a different real dataset: download
[MovieLens latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip)
(100,836 ratings from 2018), unzip it, and use its `ratings.csv` and `movies.csv`
as they are.

### 4.2 Convert and check the files

```bash
python scripts/prepare_data.py --ratings path/to/ratings.csv --movies path/to/movies.csv
#   add  --users path/to/users.csv  if you have it
```

**Expected** (here with MovieLens latest-small):

```text
Wrote 100836 ratings, 9742 movies, 610 users to data-custom/
Ratings per user: min 20, median 70; rating values: [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

Next: python scripts/evaluate.py --dataset custom --data-dir data-custom
```

If something is wrong with the files, the script stops with a message that says what
to fix, for example:

```text
error: rating must be a number; cannot read ['abc']
```

Check the numbers it prints: do the counts match what you expect? Are the rating
values on your scale?

### 4.3 Measure quality on your data

```bash
python scripts/evaluate.py --dataset custom --data-dir data-custom
```

This is the same test as [section 3](#3-measure-quality-with-our-data), on your data. With
MovieLens latest-small we got:

```text
Step 1: split 100836 ratings by time (cutoff 2016-03-22 08:26): 80668 past / 20168 future
...
All future users (116)
                                hit rate  precision  liked hit
  model, retrieval only            80.2%      0.259      73.3%
  model (as served)                81.9%      0.290      75.9%
  most popular baseline            81.0%      0.366      74.1%

Users with past ratings (28)
                                hit rate  precision  liked hit
  model, retrieval only            50.0%      0.114      42.9%
  model (as served)                50.0%      0.118      42.9%
  most popular baseline            35.7%      0.096      21.4%
...
  model RMSE                    1.064
  always predict the average    1.079
```

### 4.4 Train the final model on all your data

The evaluation model only saw the older 80% of the ratings. For real use, train on everything:

```bash
python -m movierec.train --dataset custom --data-dir data-custom --output models-custom
```

**Expected:** epoch lines, `Retraining on all ... ratings for N epoch(s)`, then
`Exported models to .../models-custom` (about 2–4 minutes for 100,000 ratings).
Training first holds out the newest 20% of ratings to choose the number of epochs,
then trains again on everything. `models-custom/metadata.json` records how the model
did on those newest ratings next to the popularity baseline
(`popularity_baseline/...` vs `factorized_top_k/...`, higher is better).

### 4.5 Serve and query your model

```bash
MODEL_DIR=models-custom DATA_DIR=data-custom python -m movierec.api
```

In a second terminal (with `.venv` active), check it loaded your data:

```bash
curl http://localhost:8000/api/healthcheck
# {"status":"ok","dataset":"custom","num_movies":9742}
```

Then ask for recommendations for one of your users. **Send the same user values
that were used in training.** If you had no `users.csv`, those are the defaults:

```bash
curl -X POST http://localhost:8000/api/v1/recommendations \
  -H "Content-Type: application/json" \
  -d '{"user": {"user_id": "1", "user_gender": 0, "user_zip_code": "unknown",
                "user_bucketized_age": 0, "user_occupation_label": 0},
       "top_k": 5}'
```

**Expected:** a list of 5 movies from *your* `movies.csv`, none of which user 1 has
already rated, each with a predicted `score` on your rating scale.

**Using it on live data.** The server learns which movies each user has rated from
`DATA_DIR` when it starts. If a user has watched something since, send it so it is
not recommended again:

```bash
curl -X POST http://localhost:8000/api/v1/recommendations \
  -H "Content-Type: application/json" \
  -d '{"user": {"user_id": "1", "user_gender": 0, "user_zip_code": "unknown",
                "user_bucketized_age": 0, "user_occupation_label": 0},
       "top_k": 5, "exclude_movie_ids": ["356", "318"]}'
```

New users, new movies and new ratings only influence the model after you add them
to your CSV files and repeat steps 4.2 and 4.4, then restart the server.

Stop the server with **Ctrl+C**.

---

## 5. How to read the results

**`hit rate`**: for what share of users did at least one of the 10 recommended
movies turn out to be a movie they really rated later? Higher is better.

**`precision`**: what share of the 10 recommended movies did users really
rate later? `0.10` = 1 in 10. Higher is better.

**`liked hit`**: like hit rate, but counting only movies the user rated at or above
their own median, which means movies they actually liked.

**The three rows:**

- `model, retrieval only`: the first stage alone, the 10 movies the model thinks
  the user is most likely to watch.
- `model (as served)`: what the API returns. It retrieves 100 candidates and orders
  them by retrieval position plus `RATING_WEIGHT` (default 0.5) x the predicted rating.
  Try `--rating-weight 0` (retrieval order) or `--rating-weight 100` (highest predicted
  rating first) to see the trade-off; set the same value for the server with the
  `RATING_WEIGHT` environment variable.
- `most popular baseline`: no machine learning at all, just the most-rated movies the user
  hasn't rated. **A useful model must beat this row.**

**Users with past ratings vs new users:** new users had no ratings before the
cutoff, so the model only knows their profile (age, gender, …). It is normal
for popularity to win for them; what matters most is the
*users with past ratings* group.

**`model RMSE` vs `always predict the average`:** the average error of the
predicted rating, in rating points (stars). If the model isn't clearly below
"always predict the average", its predicted scores carry little information.

**The example user:** read it like a person would. Do the recommendations fit the
movies they rated highest? Did any of them (`*`) turn out to be right?

### What we found with this guide (December 2026)

Hit rate and precision of what the API serves, on held-out future ratings:

| Data | All users: model / popular | Users with past ratings: model / popular | Model RMSE / average |
|---|---|---|---|
| MovieLens 100k (shipped) | 75% / 81% hit, 0.309 / 0.328 precision | 48% / 51% hit, **0.152 / 0.130** precision | **1.05** / 1.12 |
| MovieLens latest-small | **82%** / 81% hit, 0.290 / 0.366 precision | **50% / 36%** hit, **0.118 / 0.096** precision | **1.06** / 1.08 |

(Before the December 2026 fixes, the served hit rate was 38% and 50%.)

- For **users with a rating history**, the model is now as good as or better than the
  popularity baseline. These are the users personalization is for.
- For **brand-new users**, popularity is still a little better. The model only knows
  their profile, and new users tend to start with the current popular movies.
- The **predicted ratings** are better than always guessing the average, but only
  modestly (correlation 0.2–0.35). Treat the `score` as a rough guide.

If your own data shows the model clearly below the baseline for users with past
ratings, check that you have enough ratings per user and include `genres`.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: python` or `No module named movierec` | Run `source .venv/bin/activate` in this terminal |
| `make install` fails on a Mac or Windows | Use a Codespace (section 0); ScaNN only runs on Linux x86-64 |
| `No SavedModel at ...` / `metadata.json not found` | The `MODEL_DIR` folder has no trained model: run step 4.4 (or `make train`) |
| `Missing data file: data-custom/custom-ratings.parquet` | Run step 4.2 first, or pass the right `--data-dir` |
| `address already in use` | A server is still running: press Ctrl+C in its terminal, or add `API_PORT=8001` before the command and use port 8001 |
| API answers `422 Unprocessable Entity` | The request is invalid; the response says which field. `user_gender` must be 0 or 1, `top_k` 1–100 |
| `prepare_data.py` reports `missing column(s)` | Rename your column headers to the names in section 4.1 |
| `dropped N ratings of movies missing from the movies file` | Some `movie_id`s in `ratings.csv` are not in `movies.csv`; add them if they matter |
| A new user or a new movie isn't recommended | The model only knows what it was trained on: retrain (step 4.4) after adding data, then restart the server |
| A movie the user just watched is recommended again | Send its id in `exclude_movie_ids` (step 4.5) |
| Lots of `WARNING` / `I0000` / `CUDA` lines | Harmless TensorFlow messages; look for the lines described in each step |
