from collections import Counter, defaultdict
from datetime import timedelta

import pyarrow as pa
import pytest

from lib.data.catalog import CUTOFF, DAYS, START, launch_date
from lib.data.simulator import simulate


def fixture(reverse=False):
    queries, labels, products = [], [], []
    cats = ["Baby", "Electronics", "Books & Media", "Automotive", "Toys & Games", "Pet Supplies", "Office Products"]
    for q, cat in enumerate(cats + ["Video Games"]):
        queries.append({"query_id": q, "query": cat, "category": cat})
        for i in range(50):
            pid = f"{q}-{i}"
            products.append(
                {
                    "product_id": pid,
                    "category": cat,
                    "brand": str(i % 3),
                    "price": float(10 + i * 2),
                    "launch_date": launch_date(pid),
                }
            )
            labels.append({"product_id": pid, "query_id": q, "esci_label": "E" if i < 20 else "I"})
        # A few products of the next category complement this query's exact matches.
        for i in range(40, 45):
            labels.append({"product_id": f"{(q + 1) % 8}-{i}", "query_id": q, "esci_label": "C"})
    return {
        k: pa.Table.from_pylist(v[::-1] if reverse else v)
        for k, v in zip(["queries", "esci_labels", "products"], [queries, labels, products])
    }


@pytest.fixture(scope="module")
def data():
    return simulate(fixture(), 200, 5000)


def test_rebuild_and_session_contract(data):
    assert data == simulate(fixture(True), 200, 5000)
    sessions = {s["session_id"]: s for s in data["sim_sessions"]}
    assert len(sessions) == 5000
    # Stored floats are rounded, so last-digit libm differences between macOS and Linux cannot change the checksums.
    assert all(s["intent_price_target"] == round(s["intent_price_target"], 2) for s in sessions.values())
    assert 1800 < sum(s["user_id"] is None for s in sessions.values()) < 2200
    dates = {p["product_id"]: p["launch_date"] for p in fixture()["products"].to_pylist()}
    events = data["session_events"]
    assert len({e["event_id"] for e in events}) == len(events)
    assert {e["event_type"] for e in events} == {"browse", "search", "click", "add_to_cart", "purchase"}
    last = {}
    for e in events:
        t, sid = e["event_time"], e["session_id"]
        assert t.microsecond % 1000 == 0 and t.tzinfo
        assert START <= t.date() < START + timedelta(days=DAYS)
        assert sid not in last or t > last[sid]
        last[sid] = t
        assert sessions[sid]["split"] == ("train" if t.date() < CUTOFF else "test")
        if e["product_id"]:
            assert t.date() >= dates[e["product_id"]]
    assert any(dates[e["product_id"]] >= CUTOFF for e in events if e["event_type"] == "purchase")


def test_orders_are_purchased_carts(data):
    carts, purchased = {}, {}
    for e in data["session_events"]:
        sid, pid = e["session_id"], e["product_id"]
        if e["event_type"] == "add_to_cart":
            carts.setdefault(sid, []).append(pid)
        if e["event_type"] == "purchase":
            assert pid in carts[sid]
            purchased.setdefault(sid, []).append(pid)
    assert len(purchased) == len(data["orders"]) > 100
    assert all(o["basket"] == purchased[o["session_id"]] for o in data["orders"])
    assert any(len(o["basket"]) > 1 for o in data["orders"])


def order_categories(data):
    """(user_id, category of the first purchased item) per logged-in order, in time order."""
    first = {}
    for e in data["session_events"]:
        if e["event_type"] == "purchase" and e["user_id"]:
            first.setdefault(e["session_id"], (e["event_time"], e["user_id"], e["category"]))
    return [(u, c) for _, u, c in sorted(first.values())]


def test_profiles_predict_but_history_predicts_better():
    """Attributes narrow a user's tastes down; only their own history pins them down."""
    data = simulate(fixture(), 1000, 40000)
    users = {u["user_id"]: (u["region"], u["age_band"]) for u in data["users"]}
    orders = order_categories(data)
    by_group = defaultdict(Counter)
    for u, c in orders:
        by_group[users[u]][c] += 1
    mode_share = sum(max(c.values()) for c in by_group.values()) / len(orders)
    assert mode_share > 2 / 8  # well above uniform over 8 categories
    # Leave-last-out for users with history: own mode vs group mode.
    history = defaultdict(list)
    for u, c in orders:
        history[u].append(c)
    own = group = n = 0
    for u, cats in history.items():
        if len(cats) >= 5:
            *past, last = cats
            own += Counter(past).most_common(1)[0][0] == last
            group += by_group[users[u]].most_common(1)[0][0] == last
            n += 1
    assert n > 300
    assert own / n > group / n + 0.1
    # Users with the same attributes differ.
    top = {u: Counter(cats).most_common(1)[0][0] for u, cats in history.items() if len(cats) >= 5}
    assert sum(top[u] != by_group[users[u]].most_common(1)[0][0] for u in top) > 0.25 * len(top)


def test_users_sign_up_and_never_act_before(data):
    users = {u["user_id"]: u for u in data["users"]}
    assert list(data["users"][0]) == ["user_id", "region", "age_band", "loyalty_tier", "signup_date"]
    joined = [u for u in users.values() if u["signup_date"] >= START]
    assert 0.2 * len(users) < len(joined) < 0.4 * len(users)
    for e in data["session_events"]:
        if e["user_id"]:
            assert e["event_time"].date() >= users[e["user_id"]]["signup_date"]
    for s in data["sim_sessions"]:
        if s["user_id"]:
            assert s["started_at"].date() >= users[s["user_id"]]["signup_date"]


def test_activity_is_long_tailed():
    sessions = simulate(fixture(), 2000, 5000)["sim_sessions"]
    counts = Counter(s["user_id"] for s in sessions if s["user_id"])
    per_user = sorted(counts.values(), reverse=True)
    assert sum(per_user[: len(per_user) // 10]) > 0.35 * sum(per_user)
    assert sum(c <= 2 for c in per_user) > 0.4 * len(per_user)


def test_browse_favours_popular_items(data):
    browsed = Counter()
    browse = {e["session_id"] for e in data["session_events"] if e["event_type"] == "browse"}
    for e in data["session_events"]:
        if e["event_type"] == "click" and e["session_id"] in browse:
            browsed[e["product_id"]] += 1
    clicks = sorted(browsed.values(), reverse=True)
    assert sum(clicks[: len(clicks) // 10]) > 0.25 * sum(clicks)


def test_complements_pair_exact_with_cross_category_complements():
    from lib.data.simulator import complements

    tables = fixture()
    pairs = complements(tables["esci_labels"], {p["product_id"]: p["category"] for p in tables["products"].to_pylist()})
    assert pairs["0-3"] == ["1-40", "1-41", "1-42", "1-43", "1-44"]
    assert "0-25" not in pairs  # irrelevant products have none
    same = pa.Table.from_pylist([{"query_id": 0, "product_id": "0-1", "esci_label": "E"},
                                 {"query_id": 0, "product_id": "0-2", "esci_label": "C"}])
    assert complements(same, {"0-1": "Baby", "0-2": "Baby"}) == {}  # same category: a substitute, not a complement


def test_carts_pull_in_complements_but_clicks_do_not(data):
    """Only a carted item raises the odds of its complements, so "in cart" means more than "viewed"."""
    from lib.data.simulator import complements

    tables = fixture()
    pairs = complements(tables["esci_labels"], {p["product_id"]: p["category"] for p in tables["products"].to_pylist()})
    after_cart, after_click = Counter(), Counter()
    sessions = defaultdict(list)
    for e in data["session_events"]:
        sessions[e["session_id"]].append(e)
    for events in sessions.values():
        carted, clicked = set(), set()
        for e in events:
            if e["event_type"] == "click":
                hit = lambda seen: any(e["product_id"] in pairs.get(p, ()) for p in seen)
                if carted and any(pairs.get(p) for p in carted):
                    after_cart[hit(carted)] += 1
                elif not carted and any(pairs.get(p) for p in clicked):
                    after_click[hit(clicked)] += 1
                clicked.add(e["product_id"])
            if e["event_type"] == "add_to_cart":
                carted.add(e["product_id"])
    assert after_cart[True] / sum(after_cart.values()) > 0.3
    assert after_click[True] / sum(after_click.values()) < 0.05
    baskets = [{e["category"] for e in evs if e["event_type"] == "purchase"} for evs in sessions.values()]
    assert sum(len(b) > 1 for b in baskets) > 50


def test_parquet_round_trip_and_checksums(tmp_path, data):
    import pyarrow.parquet as pq

    from lib.data.build import stage_tables

    first = stage_tables(tmp_path, fixture(), data)
    rebuilt = stage_tables(tmp_path, fixture(True), simulate(fixture(True), 200, 5000))
    assert first == rebuilt
    assert set(first) == set(fixture()) | set(data)
    for name, rows in data.items():
        table = pq.read_table(tmp_path / f"{name}.parquet")
        assert table.to_pylist() == rows
        assert first[name]["rows"] == len(rows)
    events = pq.read_schema(tmp_path / "session_events.parquet")
    assert events.names == [
        "session_id",
        "user_id",
        "search_id",
        "event_id",
        "event_time",
        "event_type",
        "query_id",
        "query",
        "product_id",
        "category",
        "brand",
        "price",
        "device",
    ]
    assert events.field("query_id").type == pa.int64()
    assert events.field("event_time").type == pa.timestamp("us", tz="UTC")


def test_intent_affects_brand_and_price(data):
    from statistics import mean

    sessions = {s["session_id"]: s for s in data["sim_sessions"]}
    clicks = [e for e in data["session_events"] if e["event_type"] == "click"]
    assert mean(e["brand"] == sessions[e["session_id"]]["intent_brand"] for e in clicks) > 0.4
    budget = [e["price"] for e in clicks if sessions[e["session_id"]]["intent_price_target"] <= 15]
    premium = [e["price"] for e in clicks if sessions[e["session_id"]]["intent_price_target"] >= 60]
    assert mean(premium) > mean(budget) * 1.25
