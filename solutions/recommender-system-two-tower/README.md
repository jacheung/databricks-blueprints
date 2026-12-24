# Recommender system: two-tower personalization

> **Status** — [Data generation](#generate-the-dataset) is implemented. Training, serving and live session
> features are planned. See [PLAN.md](PLAN.md) for the build sequence.

The second step after [recommender-system-starter](../recommender-system-starter/). The starter recommends from
transactions alone: ALS learns who bought what, market basket analysis learns what's bought together. Neither can say
anything about an item nobody has bought yet, a user with one order, or what a shopper wants right now. This
blueprint adds what unlocks that: **user and item features**, on every time scale they live on, learned by a
two-tower model.

## Great personalization needs features on three time scales

A shopper is three things at once, and each changes at a different speed:

- **Who they are** (long-term): purchase history, profile, and the attributes of everything in the catalog. Changes
  slowly, so a daily batch refresh is enough.
- **What they want now** (this session): what they've viewed and carted in the last few minutes. Changes with every
  click, so it has to be fresh in seconds.
- **Where they are** (this moment): the page, the device, the time of day and the items in their cart. Only the
  caller knows it, so it arrives with the request.

![Three feature time scales on one axis from 90 days ago to now: long-term user history and item attributes,
refreshed daily; this session's activity, from the last hour to seconds ago; and this moment, sent with the
request](docs/time_scales.svg)

A system that uses only the first is stale within a session; one that uses only the last two forgets everything it
knew about the shopper.

## A two-tower model puts all three to work

A two-tower model learns two functions, trained together:

- The **item tower** turns item features into a vector. Item features change daily at most, so it runs in batch and
  its vectors go into a similarity index.
- The **user tower** turns user features into a vector in the same space. It runs per request, so it can mix all
  three time scales: long-term history and profile, this session's intent, and the cart and page from the request.

Retrieval is then a nearest-neighbor search: the item vectors closest to the user vector. Because both towers learn
from **features, not just IDs**, what they learn (this kind of shopper buys this kind of item) carries over to new
items, sparse users and guests, where the starter has nothing to go on.

![Two-tower retrieval: item tower feature groups (item ID, catalog attributes, content) feed an item embedding, run
in batch into an index; user tower feature groups (session intent, request context including cart items, purchase
history, profile) feed a user embedding, run per request; a similarity search returns the top 10. Each group is
colored by its time scale](docs/starter_two_tower.svg)

### What you need to bring

| Data | The starter needs it | What it unlocks here |
|---|---|---|
| Transactions per user, with timestamps | yes | the labels |
| Item attributes (category, brand, price, title, launch date) | no | good vectors for items with no interactions yet |
| User attributes (region, age band, tenure, tier) | no | good vectors for users with little history |
| Clickstream (views, carts, per session) | no | what the shopper wants right now, guests included |

## How it runs on Databricks

![Databricks architecture. Offline training: Delta tables with the historical catalog, users and event history feed
Feature Store, which builds point-in-time training sets for AI Runtime, which trains both towers on GPU and registers
them in Unity Catalog; batch scoring turns the item tower into item vectors for AI Search. Recommendation serving: a
Model Serving endpoint takes the caller's keys and cart, an automatic feature lookup fetches user and session features
from Lakebase, the user tower turns them into a query vector, and AI Search returns the top 10, skipping items already
in the cart. Real-time features: Kafka takes the caller's clicks and carts, Spark Real-Time Mode writes session
features to Lakebase in under a second, and Kafka also feeds Delta in micro-batches. Batch features are materialized
from Feature Store into Lakebase](docs/architecture.svg)

1. **Recommendation caller.** Sends `user_id` (or a guest id), `session_id` and the items in the cart; gets the top
   10 back.
2. **Offline training starts from history.** The catalog, users and past events are already in Delta. Feature Store
   joins every feature as of each training event (point in time), and AI Runtime trains both towers on GPU. Both are
   registered in Unity Catalog.
3. **The user tower** is served on a Model Serving endpoint.
4. **The item tower** runs as a batch job: one vector per item, indexed in AI Search.
5. **Batch features** (user and item) are materialized from Feature Store into Lakebase, the online store.
6. **Real-time features.** Clicks and carts go to Kafka. Spark Real-Time Mode turns them into session features in
   Lakebase in under a second, and the same events land in Delta in micro-batches, so training and serving read one
   source.
7. **Automatic feature lookup.** The caller sends only keys and the cart; the endpoint fetches the rest from Lakebase,
   runs the user tower and queries AI Search.

The flow colors match the time scales above: request-time in slate, real-time session in blue, daily batch in amber;
models and item vectors are red.

## Demo: personalized recommendations on Amazon ESCI

### Generate the dataset

Run the bundle from this directory with a Databricks CLI profile, an existing catalog and a **dedicated schema**.
The job needs serverless compute, permission to create the schema, volume and tables, and access to
`media.githubusercontent.com` for the first download (~1.16 GB).

```bash
export BUNDLE_VAR_catalog='<catalog>'
export BUNDLE_VAR_schema='<dedicated_schema>'
export PROFILE='<profile>'
databricks bundle validate --profile "$PROFILE" -t dev
databricks bundle deploy --profile "$PROFILE" -t dev
databricks bundle run --profile "$PROFILE" -t dev generate_data
```

[00_generate_data.py](00_generate_data.py) caches ESCI in the `two_tower_inputs` volume and **replaces**
`queries`, `esci_labels`, `products`, `users`, `session_events`, `orders` and `sim_sessions` on each run.
Keep this schema separate from real-time search, which uses some of the same names.

The generator verifies cached files, uses [frozen category labels](snapshots/) from
[real-time search](https://github.com/jacheung/databricks-real-time-search/tree/main/data), and makes no LLM
calls. Compare the `tables` section of the notebook output with the [reference build](snapshots/reference_build.json).
The SHA-256 values cover sorted rows before publication. The notebook also checks the Delta row counts.

The 180-day history starts on January 1, 2025 UTC. Use `sim_sessions.split` to hold out sessions starting
June 16 or later. The split in `queries` and `esci_labels` belongs to ESCI. Keep the simulated intent fields
out of model inputs. Guest events have a null `user_id` and can be grouped by `session_id`.
For cart recommendations, reconstruct the cart before the target item was added. By checkout, every purchased
item is already in the cart and would be excluded from retrieval.

Run the offline tests on small fixtures with `uv run --no-project --python 3.12 --with pytest --with pyarrow==18.1.0 python -m pytest -q`.

### The data

![ESCI products and judgements become the Products, Queries and Judgements tables; with a new Users table they feed
the session simulator, which writes Session events, from which Orders are derived; Products, Session events, Orders
and Users then join into item features, training labels, session features and user features](docs/data_flow.svg)

- The [Amazon ESCI](https://github.com/amazon-science/esci-data) catalog: real product titles and brands, with
  categories and synthetic prices added.
- 20,000 simulated users and 200,000 sessions with carts and purchases, with known signal planted so we can measure what each
  dataset adds: user attributes shift preferences (history still pins them down), activity is long-tailed, some users
  sign up and some items launch partway through the history, and sessions carry an intent.
- A temporal train/test split, and an ablation that adds one data source at a time.

### One SDK for training and serving

- Every model input is declared once with the Feature Engineering SDK; training and serving read the same
  definitions.
- `fe.log_model` stores each tower's feature spec, so the serving endpoint looks features up by key on its own.
- `fe.score_batch` runs the item tower over the catalog for the AI Search index.

### Point-in-time feature lookups

- `fe.create_training_set` joins every feature as of each labeled event, so the model trains on what serving would
  have seen at that moment.
- Checked in the build, not assumed: sampled rows compared against a direct as-of query.

### Feature definitions for all three time scales

- **Long-term:** `DeltaTableSource` + `SlidingWindow`, refreshed daily (purchase history, item popularity, profile).
- **This session:** Kafka `StreamSource` + `RollingWindow`, fresh in under a second (views, carts, category intent).
- **This moment:** `RequestSource` (items in the cart, page, device, time of day).

## Files

| Path | What it is |
|---|---|
| [PLAN.md](PLAN.md), [PARKING_LOT.md](PARKING_LOT.md) | The build plan and deferred work |
| `docs/explainer.html` | A click-through deck on how two-tower works (time scales, the architecture built up step by step, features, training vs serving). One self-contained file: download it and open it in a browser |
| `docs/*.svg` | The diagrams on this page and in the deck; each is rebuilt by its `docs/make_*.py` |
