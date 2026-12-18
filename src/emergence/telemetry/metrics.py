"""Prometheus text exposition over durable state and bounded process timing."""

from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import func, select

from emergence.config import SafeModel
from emergence.inference.gateway import Gateway
from emergence.resources.quota_polling import QuotaMonitor
from emergence.resources.usage_totals import observed_tokens
from emergence.storage.capacity import live_claims
from emergence.storage.counters import request_counts
from emergence.storage.models import archive_outbox


class StorageStatus(SafeModel):
    used_bytes: int
    limit_bytes: int
    free_bytes: int
    headroom_bytes: int
    reserved_bytes: int
    pending_records: int
    archived_records: int


async def storage_status(gateway: Gateway) -> StorageStatus:
    stats = await gateway.spool.stats()
    async with gateway.database.session() as session:
        claims = await live_claims(session)
        pending = await session.scalar(
            select(func.count())
            .select_from(archive_outbox)
            .where(archive_outbox.c.state == "pending")
        )
        archived = await session.scalar(
            select(func.count())
            .select_from(archive_outbox)
            .where(archive_outbox.c.state == "archived")
        )
    return StorageStatus(
        used_bytes=stats.used_bytes,
        limit_bytes=gateway.settings.spool_limit_bytes,
        free_bytes=stats.free_bytes,
        headroom_bytes=gateway.settings.disk_headroom_bytes,
        reserved_bytes=sum(claim.remaining_bytes for claim in claims),
        pending_records=pending if pending is not None else 0,
        archived_records=archived if archived is not None else 0,
    )


@dataclass(frozen=True, slots=True)
class Timing:
    count: int
    seconds: float


class InferenceMetrics:
    """Accumulate process durations only for configured provider/model labels."""

    def __init__(self) -> None:
        self.timings: dict[tuple[str, str], Timing] = {}

    def observe(self, provider: str, model: str, seconds: float) -> None:
        previous = self.timings.get((provider, model), Timing(0, 0.0))
        self.timings[provider, model] = Timing(previous.count + 1, previous.seconds + seconds)


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _sample(name: str, value: int | float | Decimal, **labels: str) -> str:
    dimensions = ",".join(f'{key}="{_label(value)}"' for key, value in labels.items())
    return f"{name}{{{dimensions}}} {value}"


async def render_metrics(gateway: Gateway, monitor: QuotaMonitor, timing: InferenceMetrics) -> str:
    storage = await storage_status(gateway)
    lines = [
        "# TYPE emergence_requests_total counter",
        "# TYPE emergence_observed_tokens_total counter",
        "# TYPE emergence_inference_duration_seconds summary",
        "# TYPE emergence_budget_available_usd gauge",
        "# TYPE emergence_reserved_usd gauge",
        "# TYPE emergence_safety_exposure_usd gauge",
        "# TYPE emergence_reporting_stale gauge",
        "# TYPE emergence_reporting_unavailable gauge",
        "# TYPE emergence_spool_used_bytes gauge",
        "# TYPE emergence_spool_reserved_bytes gauge",
        "# TYPE emergence_spool_limit_bytes gauge",
        "# TYPE emergence_spool_free_bytes gauge",
        "# TYPE emergence_archive_pending_records gauge",
        "# TYPE emergence_archive_delivered_records gauge",
        _sample("emergence_spool_used_bytes", storage.used_bytes),
        _sample("emergence_spool_reserved_bytes", storage.reserved_bytes),
        _sample("emergence_spool_limit_bytes", storage.limit_bytes),
        _sample("emergence_spool_free_bytes", storage.free_bytes),
        _sample("emergence_archive_pending_records", storage.pending_records),
        _sample("emergence_archive_delivered_records", storage.archived_records),
    ]
    async with gateway.database.session() as session:
        # Both totals are kept current with the ledger, so a scrape reads one row per
        # model and group instead of grouping every request and streaming every charge.
        counts = await session.execute(
            select(request_counts.c.provider_id, request_counts.c.model_id, request_counts.c.total)
        )
        for row in counts:
            lines.append(
                _sample(
                    "emergence_requests_total",
                    row.total,
                    provider=row.provider_id,
                    model=row.model_id,
                )
            )
        tokens = await observed_tokens(session)
        for (provider, model, request_usage, dimension), count in sorted(
            tokens.items(), key=lambda item: (item[0][0], item[0][1] or "", *item[0][2:])
        ):
            lines.append(
                _sample(
                    "emergence_observed_tokens_total",
                    count,
                    provider=provider,
                    model=model or "unattributed",
                    source="request" if request_usage else "provider_report",
                    dimension=dimension,
                )
            )
    for (provider, model), observation in timing.timings.items():
        lines.extend(
            (
                _sample(
                    "emergence_inference_duration_seconds_count",
                    observation.count,
                    provider=provider,
                    model=model,
                ),
                _sample(
                    "emergence_inference_duration_seconds_sum",
                    observation.seconds,
                    provider=provider,
                    model=model,
                ),
            )
        )
    for name, config in gateway.settings.providers.items():
        if not config.enabled:
            continue
        balance = await gateway.ledger.balance(name)
        for metric, amount in (
            ("emergence_budget_available_usd", balance.available),
            ("emergence_reserved_usd", balance.reserved),
            ("emergence_safety_exposure_usd", balance.safety_exposure),
        ):
            if amount is not None:
                lines.append(_sample(metric, amount, provider=name))
    observations = await monitor.latest()
    for provider in gateway.settings.providers:
        relevant = tuple(item for item in observations if item.provider == provider)
        if relevant:
            lines.append(
                _sample(
                    "emergence_reporting_stale",
                    int(any(item.is_stale for item in relevant)),
                    provider=provider,
                )
            )
            lines.append(
                _sample(
                    "emergence_reporting_unavailable",
                    int(any(item.status == "unavailable" for item in relevant)),
                    provider=provider,
                )
            )
    return "\n".join(lines) + "\n"
