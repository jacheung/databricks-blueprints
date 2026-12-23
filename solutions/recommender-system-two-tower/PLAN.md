# Plan: recommender-system-two-tower

Step 2 on the recommender maturity curve, after [recommender-system-starter](../recommender-system-starter/).

## The message: what data unlocks a two-tower model

The starter needs only **transactions per user and cart contents**: ALS learns from who bought what, MBA from what
is bought together. Neither can say anything about an item nobody has bought yet, or a user with one order.

A two-tower model learns from **user features and item features**, not just IDs. A DNN maps those features to
vectors, so the patterns it learns (this kind of user likes this kind of item) carry over to new items, sparse users
and guests. That only works if you have the data, so the README leads with it:

| Dataset | Grain | Columns that matter | Starter needs it? | What it unlocks |
|---|---|---|---|---|
| Interactions | one row per event | `user_id`, `product_id`, `event_type`, `event_time` | yes (orders, carts) | the labels, for both |
| Item attributes | one row per product | `category`, `brand`, `price`, `title`, `launch_date` | no | the item tower generalizes: new items get good vectors on day one |
| User attributes | one row per user | `region`, `age_band`, `tenure`, `loyalty_tier` | no | the user tower generalizes: sparse and new users |
| Timestamps on all of it | | `event_time`, features as of each event | no (random split) | point-in-time training, so training matches serving |
| Clickstream (stage 3) | one row per event | `session_id`, `event_type`, `product_id`, `event_time` | no | what the user wants right now; guests without history |

**Prove it with an ablation, not a claim.** `06_evaluate` reports the same metric for each step on the same test
set, overall and on the slices where features should matter:

| Model | Hit@10 all | Cold-start items | Sparse users (≤ 2 orders) | Guests |
|---|---|---|---|---|
| Popularity | | | | |
| ALS (starter) | | n/a | | n/a |
| Two-tower, IDs only | | | | |
| + item features | | | | |
| + user features | | | | |
| + session features (stage 3) | | | | |

**The simulator has to plant the signal each dataset is supposed to unlock.** If preferences are drawn independently
of the user profile, user features add nothing and the table shows it. So: user attributes shift category, brand and
price preferences; items launch partway through the history (cold start); sessions carry an intent (stage 3).

## Data: ESCI, what real-time search builds from it, and what this adds

Self-contained: the generator is ported from
[databricks-real-time-search](https://github.com/jacheung/databricks-real-time-search)'s `data/` track into this
blueprint's `lib/` and extended here, with no dependency on that repo. Keep the same table names and event schema
(`rts_shared.events.EVENT_FIELDS`) so the two can share one UC schema, or merge, later.

![ESCI products and judgements become the Products, Queries and Judgements tables; with a new Users table they feed
the session simulator, which writes Session events, from which Orders are derived; Products, Session events, Orders
and Users then join into item features, training labels, session features (stage 3, through Kafka) and user
features](docs/data_flow.svg)

| Table | Source | What it holds | Status here |
|---|---|---|---|
| `products.parquet` | ESCI | `product_id`, title, description, bullet points, brand, color, locale | as is (pinned commit + sha256) |
| `examples.parquet` | ESCI | `query_id`, query, `product_id`, E/S/C/I label, split | as is |
| `products` | RTS `catalog_prep` | ESCI products judged for the query subset (~170K for 10K queries) + `category` (query vote, `ai_classify` snapshot) + synthetic `price` | port, **add `launch_date`** |
| `queries` | RTS `catalog_prep` | `query_id`, query, `category` | port as is |
| `esci_labels` | RTS `catalog_prep` | one row per (query, product) judgement, label, NDCG gain | port as is |
| `users` | **new** | `user_id`, region, age band, tenure, loyalty tier | **new**: the attributes decide each user's home intent |
| `session_events` | RTS `clickstream_sim` | search, click, add_to_cart; 45 days; 20K users, 40% guest sessions | port, **add browse sessions, `purchase` events, ~180 days** |
| `orders` | **new** | `order_id`, `user_id`, basket, `order_time` | **new**: grouped from `purchase` events |
| `sim_sessions` | RTS `clickstream_sim` | the planted intent per session | port as is; evaluation only, never a feature |

What ESCI and the RTS simulator don't give us, and why each matters:

- **User attributes.** RTS users already have a long-term "home intent" (category, brand, price tier), but nothing
  observable that predicts it. Here the `users` attributes decide the intent, so the user tower has signal to learn
  and the "+ user features" row of the ablation can move.
- **Purchases and orders.** RTS events stop at `add_to_cart`. Purchases give the strongest label, purchase-history
  features and baskets for cart recommendations.
- **`launch_date`.** Items that enter partway through the history give the test set cold-start items.
- **Browse sessions.** RTS sessions are all search-driven, and only products judged for a query are ever clicked
  (which inflates popularity). Cart and home-page recommendations need sessions that browse by category too.
- **~180 days** for 90-day purchase windows, and **a temporal split** from the start.
- **Catalog scale** stays as in RTS (the 10K-query subset) until the tracer bullet works.

**Goal beyond this blueprint:** one app on the same data that does **search and cart recommendations**.

## Layout

`.py` notebooks, `lib/` with unit tests, `databricks.yml` + `resources/` jobs, `docs/make_*.py` diagrams (the
`scaling-forecasting` convention). Static SVGs in the README, led by `docs/architecture.svg` (the Databricks
components, in the style of the real-time search architecture diagram). `docs/explainer.html` is a click-through deck that
explains how two-tower works in theory (time scales; the architecture, built up one part per click; features;
training vs serving; one training row; one request),
built from the same scripts by `docs/make_explainer.py`: it inlines every frame into `docs/explainer.template.html`
and writes `docs/explainer.html` as one self-contained file you can share on its own.

```
00_generate_data        catalog, users, orders, sessions/events, temporal split
01_feature_views        online store; item + user features (DeltaTableSource + SlidingWindow); materialize
02_training_set         fe.create_training_set + point-in-time check
03_train_towers         train both towers on AI Runtime (GPU) from the training-set Delta table
04_log_and_index        fe.log_model ×2; fe.score_batch item tower → vector table → AI Search index
05_serve                user-tower endpoint: lookup → tower → AI Search top 10; latency
06_evaluate             baselines + the ablation above
── stage 3 ──
07_kafka_stream         MSK topic, fe.create_stream, replay history with original event_time
08_session_features     StreamSource + RollingWindow features; reruns 02–06 with stage=3
09_live_demo            freshness probes; recommendations shift after a few clicks
```

`02`–`06` take a `stage` parameter that picks the feature list, so stage 3 retrains through the same code and the
stage 2 → 3 lift is a like-for-like comparison.

Starting code: the old `03_two_tower.ipynb` (towers, in-batch softmax loss, MLflow, Vector Search pyfunc) at
`main:solutions/recommender-system-end-to-end/03_two_tower.ipynb`. Port the model and loss; its Ray Train / Tune
harness is replaced by AI Runtime.

## Decisions so far

- Retrieval: **AI Search** for now (see the benchmark milestone).
- Training: **AI Runtime** (serverless GPU).
- **The cart is part of the request.** The caller sends `user_id`, `session_id` and the items in the cart (a
  `RequestSource` feature). The user tower reads the cart, so recommendations follow what's in it; training rows
  rebuild the cart from the `add_to_cart` events before each label event (point in time); AI Search excludes items
  already in the cart.
- Requests always carry a `user_id`; anonymous users get a reserved guest id. Lookup keys are stripped before the
  model, so the id is also sent as a `RequestSource` field for the ID embedding. The guest embedding is **trained**
  on anonymous sessions, not left at its random init.
- Kafka on Amazon MSK (the workspace infra deletes it every 14 days, so cost is bounded).
- Ranker over the top 200: not in scope (parking lot).

## Milestones

1. **Docs.** Diagrams migrated from the sandbox into `docs/`, plus `data_flow` (done). README skeleton that leads with the data table.
2. **Data.** Port and extend the RTS generator into `lib/`, with tests for the planted signals (profile → preference,
   launch dates, temporal split).
3. **Tracer bullet.** Tiny data, one feature per tower, every step end to end: features → training set → towers →
   `log_model` → `score_batch` → index → endpoint returns a top 10 (logged-in and guest).
4. **Stage 2.** Full batch features, scale the data, baselines and the ablation.
5. **Stage 3.** Kafka stream, session features, retrain with `stage=3`, freshness numbers and the live demo.
6. **Retrieval benchmark.** AI Search vs pgvector on Lakebase vs item vectors bundled in the pyfunc (in-memory
   matmul), timed from inside the same user-tower endpoint on the same item vectors. Then publish it under
   `databricks-blueprints/benchmarks/`.
7. **Later:** the shared app (search + cart recommendations).

## Verify early (from the feature-engineering field notes)

- **List features** ("last 20 viewed"): Feature Views give aggregates and last values. If an ordered last-N list
  isn't possible on a stream, fall back to per-category session counts keyed by `(session_id, category)`, and update
  the diagrams. Check this before building the user tower's inputs around it.
- `fe.score_batch` on the item tower: does the model receive `product_id` when it's both a lookup key and an input?
- AI Search from inside the endpoint: declare the index as a model resource so the endpoint gets credentials.
- Known skew traps: counts are 0 (not null) without history; last-value features include the labelled event in
  training; batch `SlidingWindow`s slide with the calendar, so a fixed history needs a time shift before demos.

## Diagram updates (once the build is real)

- A `--stage 2|3` flag (stage 2 drops the session column), next to the existing `--with-ranker`.
- AI Runtime in the training box of `train_vs_serve`, the cart in `request_anatomy` and the user tower; "AI Search"
  for the similarity search.
- Drop or change any feature we can't build (e.g. "last 20 viewed", image embeddings).
- Rebuild `docs/explainer.html` (`make_explainer.py`) after any change to the standalone diagrams, and consider a
  data-flow slide.
