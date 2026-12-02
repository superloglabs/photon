"""Generate examples/sample.log: a synthetic checkout service log with one injected database outage.

The log is fully synthetic (no real system data). Normal traffic for ~30k lines, then a 2-minute outage
where the payment service loses its database connection, then recovery.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

NORMAL = [
    "INFO  http request completed method=GET path=/api/products/{pid} status=200 duration_ms={ms}",
    "INFO  http request completed method=POST path=/api/cart/{uid}/items status=201 duration_ms={ms}",
    "INFO  http request completed method=GET path=/api/cart/{uid} status=200 duration_ms={ms}",
    "INFO  cache hit key=product:{pid} ttl_s={ttl}",
    "INFO  cache miss key=product:{pid}, loading from catalog",
    "INFO  payment authorized order_id={oid} amount_cents={amt} provider=stripe",
    "INFO  order created order_id={oid} items={n} user_id={uid}",
    "INFO  email queued template=order_confirmation order_id={oid}",
    "DEBUG db pool stats active={a} idle={i} waiting=0",
    "INFO  health check ok component=db latency_ms={ms}",
    "WARN  slow query took {ms2} ms table=orders rows={n}",
    "INFO  session refreshed user_id={uid} expires_in_s=3600",
    "INFO  inventory reserved sku={pid} qty={n} order_id={oid}",
    "INFO  retrying request to recommendations attempt=1 of 3",
]
OUTAGE = [
    "ERROR payment authorization failed order_id={oid}: could not connect to db-primary:5432 (connection refused)",
    "ERROR db pool exhausted active={a} idle=0 waiting={w}",
    "ERROR http request completed method=POST path=/api/checkout status=503 duration_ms={ms2}",
    "WARN  circuit breaker opened for dependency=payments-db after {n} consecutive failures",
    "ERROR order creation aborted order_id={oid}: transaction rolled back",
]


def fill(t: str, rng: random.Random) -> str:
    return t.format(
        pid=rng.randint(1000, 9999), uid=rng.randint(1, 50000), oid=rng.randint(10**7, 10**8),
        ms=rng.randint(2, 180), ms2=rng.randint(900, 30000), ttl=rng.randint(10, 600),
        amt=rng.randint(500, 40000), n=rng.randint(1, 12), a=rng.randint(1, 20), i=rng.randint(0, 20),
        w=rng.randint(5, 80),
    )


def main() -> None:
    rng = random.Random(7)
    t = datetime(2026, 1, 15, 9, 0, 0)
    lines = []
    outage_start, outage_end = 30_000, 33_000
    for k in range(40_000):
        t += timedelta(milliseconds=rng.randint(5, 60))
        in_outage = outage_start <= k < outage_end
        pool = OUTAGE if in_outage and rng.random() < 0.6 else NORMAL
        lines.append(f"{t.isoformat(timespec='milliseconds')}Z checkout-7f9c {fill(rng.choice(pool), rng)}")
    out = Path(__file__).with_name("sample.log")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} lines; outage at lines {outage_start}-{outage_end})")


if __name__ == "__main__":
    main()
