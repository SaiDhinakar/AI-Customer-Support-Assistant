from __future__ import annotations

import json
from pathlib import Path

from utils.logger import logger


BASE_DIR = Path(__file__).resolve().parents[1]
ORDERS_PATH = BASE_DIR / "data" / "orders.json"
TICKETS_PATH = BASE_DIR / "data" / "tickets.json"


def _read_orders() -> dict[str, dict[str, str]]:
    if not ORDERS_PATH.exists():
        return {}
    with ORDERS_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _write_orders(data: dict[str, dict[str, str]]) -> None:
    ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ORDERS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def _read_tickets() -> list[dict[str, str]]:
    if not TICKETS_PATH.exists() or TICKETS_PATH.stat().st_size == 0:
        return []
    with TICKETS_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, list) else []


def _write_tickets(data: list[dict[str, str]]) -> None:
    TICKETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TICKETS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def check_order_status(order_id: str):
    """Return customer details for a given order ID."""
    logger.info("Tool call: check_order_status for order_id=%s", order_id)
    normalized = (order_id or "").strip().upper()
    if not normalized:
        logger.error("check_order_status called without an order ID")
        raise ValueError("Order ID is required.")

    orders = _read_orders()
    order = orders.get(normalized)
    if order is None and normalized.startswith("ORD"):
        alias = "RD" + normalized[3:]
        order = orders.get(alias)
    if order is None:
        logger.error("Order lookup failed for %s", normalized)
        raise ValueError(f"Order ID {normalized} was not found.")

    customer_name = order.get("customer_name", "Unknown")
    status = order.get("status", "unknown").capitalize()
    expected_delivery = order.get("expected_delivery", "N/A")
    result = {
        "order_id": normalized,
        "customer_name": customer_name,
        "status": status,
        "expected_delivery": expected_delivery,
    }
    logger.info("check_order_status result for %s: %s", normalized, result)
    return result


def create_ticket(issue: str):
    """Create a support ticket entry with a brief issue description."""
    logger.info("Tool call: create_ticket issue=%s", issue)
    cleaned = (issue or "").strip()
    if not cleaned:
        logger.error("create_ticket called without an issue description")
        raise ValueError("Issue description is required.")

    tickets = _read_tickets()
    ticket = {
        "issue": cleaned,
        "status": "open",
    }
    tickets.append(ticket)
    _write_tickets(tickets)

    result = {"status": "success", "message": "Support ticket created successfully."}
    logger.info("create_ticket result: %s", result)
    return result
