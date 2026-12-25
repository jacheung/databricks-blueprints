"""Session simulator adapted from databricks-real-time-search. All clocks are UTC."""

import math
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
from datetime import UTC, datetime, timedelta

from .catalog import CUTOFF, DAYS, MEDIANS, SEED, START, _rng

REGIONS = ("West", "South", "Midwest", "Northeast", "Pacific")
AGES = ("18-29", "30-44", "45-59", "60+")
TIERS = ("basic", "silver", "gold")
RELEVANCE = {"E": 1, "S": 0.45, "C": 0.12, "I": 0.025}
AFFINITY = 1.0  # how strongly region and age shift the category prior; 0 makes attributes useless
ACTIVITY_SIGMA = 1.2  # lognormal spread of sessions per user: a few heavy users, many sparse ones
POPULARITY_SIGMA = 1.0  # lognormal spread of item popularity in browse sessions
COMPLEMENT_RATE = 0.6  # chance that a carted item with complements leads to a click on one


def _weighted_sample(rng, items, weights, k):
    """k distinct items, without replacement, in proportion to weight."""
    return [x for _, x in sorted((rng.expovariate(w), x) for x, w in zip(items, weights))[:k]]


def complements(labels, category):
    """Exact match -> sorted complements, from ESCI queries that judged both. ESCI's C label means "goes with what
    the query wants". Same-category pairs are mostly substitutes, so only cross-category pairs count."""
    by_query = defaultdict(lambda: ([], []))
    for row in labels.select(["query_id", "product_id", "esci_label"]).to_pylist():
        if row["esci_label"] in ("E", "C") and category.get(row["product_id"]):
            by_query[row["query_id"]][row["esci_label"] == "C"].append(row["product_id"])
    pairs = defaultdict(set)
    for exact, complement in by_query.values():
        for e in exact:
            pairs[e].update(c for c in complement if category[c] != category[e])
    return {e: sorted(c) for e, c in pairs.items() if c}


def _affinity(dimension, value, category):
    """A fixed N(0, 1) affinity, keyed by names, so it does not depend on category order."""
    return _rng(SEED, "affinity", dimension, value, category).gauss(0, 1)


def simulate(tables, n_users, n_sessions):
    """Generate sessions by ID, so draws never depend on physical table order."""
    products = {}
    pools = defaultdict(list)
    brands = defaultdict(Counter)
    fields = ["product_id", "category", "brand", "price", "launch_date"]
    for p in tables["products"].select(fields).sort_by("product_id").to_pylist():
        pid, cat = p["product_id"], p["category"]
        if cat:
            products[pid] = p
            pools[cat].append(pid)
            if p["brand"]:
                brands[cat][p["brand"]] += 1
    categories = sorted(pools)
    top = {c: [b for b, _ in brands[c].most_common(10)] for c in categories}
    # Browse draws from items launched by the session day, so sort each pool by launch and use prefix sums.
    for c in categories:
        pools[c].sort(key=lambda pid: (products[pid]["launch_date"], pid))
    launched = {c: [products[pid]["launch_date"] for pid in pools[c]] for c in categories}
    popularity = {
        c: list(accumulate(_rng(SEED, "popularity", pid).lognormvariate(0, POPULARITY_SIGMA) for pid in pools[c]))
        for c in categories
    }
    judged = defaultdict(list)
    for row in tables["esci_labels"].sort_by([("query_id", "ascending"), ("product_id", "ascending")]).to_pylist():
        if row["product_id"] in products:
            judged[row["query_id"]].append((row["product_id"], RELEVANCE[row["esci_label"]]))
    pairs = complements(tables["esci_labels"], {pid: p["category"] for pid, p in products.items()})
    searches = defaultdict(list)
    for q in tables["queries"].sort_by("query_id").to_pylist():
        if q["query_id"] in judged:
            searches[q["category"]].append((q["query_id"], q["query"]))

    users, preferences = [], []
    for i in range(n_users):
        rng = _rng(SEED, "user", i)
        region, age, tier = rng.choice(REGIONS), rng.choice(AGES), rng.randrange(len(TIERS))
        if rng.random() < 0.7:
            signup = START - timedelta(days=rng.randrange(1, 5 * 365))
        else:
            signup = START + timedelta(days=rng.randrange(DAYS))  # joins during the history: a cold-start user
        users.append(
            {
                "user_id": f"u{i:06d}",
                "region": region,
                "age_band": age,
                "loyalty_tier": TIERS[tier],
                "signup_date": signup,
            }
        )
        # Attributes set a prior over categories. Each user draws a few home categories from it, with a weight,
        # a favourite brand each and a price level, so only their own history pins their tastes down.
        prior = [
            math.exp(AFFINITY * (_affinity("region", region, c) + _affinity("age", age, c))) for c in categories
        ]
        home = _weighted_sample(rng, categories, prior, rng.randint(1, 3))
        weights = [rng.uniform(0.5, 1.5) for _ in home]
        brand = {c: rng.choice(top[c]) if top[c] else None for c in home}
        level = (0.5, 1, 2)[tier] * rng.lognormvariate(0, 0.25)
        preferences.append((home, weights, brand, level, rng.lognormvariate(0, ACTIVITY_SIGMA)))

    # Logged-in sessions pick a user in proportion to activity, among users who have signed up by that day.
    order = sorted(range(n_users), key=lambda u: (users[u]["signup_date"], u))
    signed_up = [users[u]["signup_date"] for u in order]
    activity = list(accumulate(preferences[u][4] for u in order))

    sessions, events, orders = [], [], []

    def simulate_session(i):
        rng = _rng(SEED, "session", i)
        sid = f"s{i:07d}"
        day = START + timedelta(days=rng.randrange(DAYS))
        eligible = bisect_right(signed_up, day)
        user = None
        if eligible and rng.random() < 0.6:
            user = order[bisect_right(activity, rng.random() * activity[eligible - 1], hi=eligible - 1)]
        uid = users[user]["user_id"] if user is not None else None
        if user is not None and rng.random() < 0.75:
            home, weights, favourite, level, _ = preferences[user]
            cat = rng.choices(home, weights)[0]
            brand, target = favourite[cat], MEDIANS[cat] * level
        else:
            cat = rng.choice(categories)
            brand = rng.choice(top[cat]) if top[cat] else None
            target = MEDIANS[cat] * rng.choice((0.5, 1, 2))
        device = "mobile" if rng.random() < 0.6 else "desktop"
        # Reserve the last 30 minutes (at most 25 events, 45 s apart) so a session cannot cross a day or split boundary.
        t = datetime.combine(day, datetime.min.time(), UTC) + timedelta(seconds=rng.randrange(84600))
        sessions.append(
            {
                "session_id": sid,
                "user_id": uid,
                "device": device,
                "started_at": t,
                "intent_category": cat,
                "intent_brand": brand,
                "intent_price_target": round(target, 2),
                "split": "train" if day < CUTOFF else "test",
            }
        )
        qid = query = search_id = None
        if searches[cat] and rng.random() < 0.55:
            qid, query = rng.choice(searches[cat])
            search_id = f"{sid}-01"
            candidates = judged[qid]
        else:
            # Popular items come up more often. Repeats collapse, so a browse page can show fewer than 24.
            n, cum = bisect_right(launched[cat], day), popularity[cat]
            picks = {bisect_right(cum, rng.random() * cum[n - 1], hi=n - 1) for _ in range(24)} if n else ()
            candidates = [(pools[cat][j], 1) for j in sorted(picks)]

        first = len(events)

        def emit(kind, pid=None):
            nonlocal t
            if len(events) > first:
                t += timedelta(milliseconds=rng.randint(2000, 45000))
            p = products[pid] if pid else {}
            events.append(
                {
                    "session_id": sid,
                    "user_id": uid,
                    "search_id": search_id,
                    "event_id": f"{sid}-{len(events) - first + 1:03d}",
                    "event_time": t,
                    "event_type": kind,
                    "query_id": qid,
                    "query": query,
                    "product_id": pid,
                    "category": p.get("category", cat),
                    "brand": p.get("brand"),
                    "price": p.get("price"),
                    "device": device,
                }
            )

        emit("search" if search_id else "browse")
        # Weighted sampling without replacement. Relevance, brand and price all affect clicks.
        scored = []
        for pid, weight in candidates:
            p = products[pid]
            if p["launch_date"] > day:
                continue
            weight *= 1 if p["category"] == cat else 0.2
            weight *= 2.5 if brand and p["brand"] == brand else 1
            weight *= math.exp(-abs(math.log(p["price"] / target)) / 0.7)
            scored.append((rng.expovariate(weight), pid))
        cart = []
        for _, pid in sorted(scored)[: rng.randrange(5)]:
            emit("click", pid)
            if rng.random() < 0.55:
                emit("add_to_cart", pid)
                cart.append(pid)
                # A carted item, never one that was only viewed, pulls in a complement.
                options = [c for c in pairs.get(pid, ()) if products[c]["launch_date"] <= day and c not in cart]
                if options and rng.random() < COMPLEMENT_RATE:
                    extra = rng.choice(options)
                    emit("click", extra)
                    if rng.random() < 0.55:
                        emit("add_to_cart", extra)
                        cart.append(extra)
        if cart and rng.random() < 0.65:
            for pid in cart:
                emit("purchase", pid)
            orders.append({"order_id": f"o{i:07d}", "session_id": sid, "user_id": uid, "basket": cart, "order_time": t})

    for i in range(n_sessions):
        simulate_session(i)
    return {"users": users, "sim_sessions": sessions, "session_events": events, "orders": orders}
