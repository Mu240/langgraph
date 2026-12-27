"""The shop's own data and rules. Nothing in this file uses AI."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

ORDERS_FILE = Path(__file__).with_name("orders.json")
DB_PATH = "shop.sqlite"

DAMAGED_DAYS = 30
CHANGED_MIND_DAYS = 14


def find_order(order_id: str) -> dict | None:
    orders = json.loads(ORDERS_FILE.read_text(encoding="utf-8"))
    return next((order for order in orders if order["id"] == order_id), None)


def check_policy(order: dict, reason: str, already_refunded: bool) -> dict:
    days = order["delivered_days_ago"]
    delivered = days is not None

    if already_refunded:
        return _decision(False, "This order was already refunded.")
    if reason == "not_received":
        if delivered:
            return _decision(False, f"Our records show delivery {days} days ago.")
        return _decision(True, "The order was never delivered.")
    if not delivered:
        return _decision(False, "The order has not been delivered yet.")
    if reason == "damaged":
        return _decision(
            days <= DAMAGED_DAYS,
            f"Damaged items can be refunded within {DAMAGED_DAYS} days. "
            f"This one arrived {days} days ago.",
        )
    if order["final_sale"]:
        return _decision(False, "Final sale items are refunded only if damaged.")
    if reason == "changed_mind":
        return _decision(
            days <= CHANGED_MIND_DAYS,
            f"Unwanted items can be refunded within {CHANGED_MIND_DAYS} days. "
            f"This one arrived {days} days ago.",
        )
    return _decision(False, "The reason given is not covered by the refund policy.")


def _decision(allowed: bool, explanation: str) -> dict:
    return {"allowed": allowed, "explanation": explanation}


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH)
    # The primary key is what makes a second refund for one order impossible.
    db.execute(
        "CREATE TABLE IF NOT EXISTS refunds "
        "(order_id TEXT PRIMARY KEY, amount REAL, refund_id TEXT)"
    )
    return db


def refund_exists(order_id: str) -> bool:
    with closing(connect()) as db:
        row = db.execute("SELECT 1 FROM refunds WHERE order_id = ?", (order_id,)).fetchone()
    return row is not None
