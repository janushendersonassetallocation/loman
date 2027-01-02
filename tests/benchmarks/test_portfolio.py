"""Measure the path from a market data update to a fresh portfolio value."""

import logging
from itertools import count

import pytest

from loman import Computation

# Prices in local cents and USD rates in ten-thousandths give exact microdollars.
RATES = {"USD": 10_000, "EUR": 10_850, "GBP": 12_700, "CAD": 7_300}
HOLDINGS = tuple(
    (i, currency, (i + 1) * (-1 if i % 5 == 0 else 1), 2_000 + 13 * i) for i, currency in enumerate(list(RATES) * 32)
)


def portfolio() -> Computation:
    """Warm a graph of long and short positions, currency subtotals and a total."""
    comp = Computation()
    books = {currency: [] for currency in RATES}
    for currency, rate in RATES.items():
        comp.add_node(currency, value=rate)
    for i, currency, quantity, price in HOLDINGS:
        comp.add_node(f"price{i}", value=price)
        comp.add_node(f"qty{i}", value=quantity)
        comp.add_node(f"local{i}", lambda p, q: p * q, args=[f"price{i}", f"qty{i}"])
        comp.add_node(f"usd{i}", lambda v, fx: v * fx, args=[f"local{i}", currency])
        books[currency].append(f"usd{i}")
    for currency, positions in books.items():
        comp.add_node(f"book{currency}", lambda *values: sum(values), args=positions)
    comp.add_node("total", lambda *values: sum(values), args=[f"book{currency}" for currency in books])
    comp.compute("total", raise_exceptions=True)
    return comp


def revalue(comp: Computation, tick: int, *, full: bool) -> int:
    """Update all prices or just the first quote, then request the new total."""
    if full:
        comp.insert_many((f"price{i}", price + tick) for i, _, _, price in HOLDINGS)
    else:
        comp.insert("price0", HOLDINGS[0][3] + tick)
    comp.compute("total", raise_exceptions=True)
    return comp.value("total")


def expected_value(tick: int, *, full: bool) -> int:
    """Value raw holdings directly, independent of the graph and its cached state."""
    return sum(
        quantity * (price + (tick if full or i == 0 else 0)) * RATES[currency]
        for i, currency, quantity, price in HOLDINGS
    )


@pytest.mark.parametrize("full", [True, False], ids=["all-prices", "single-price"])
def test_portfolio(benchmark, caplog, full):
    """Include invalidation, planning and execution, excluding construction and validation."""
    caplog.set_level(logging.INFO, logger="loman.computeengine")
    comp = portfolio()
    assert comp.value("total") == expected_value(0, full=full)
    ticks = count(1)
    results = []

    def update():
        """Use a new quote even on extra calls made by the profiler."""
        results.append(revalue(comp, next(ticks), full=full))

    benchmark.pedantic(update, rounds=20)
    assert results == [expected_value(tick, full=full) for tick in range(1, len(results) + 1)]
