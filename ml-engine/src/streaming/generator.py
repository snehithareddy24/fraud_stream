"""The pseudo-streaming transaction generator.

This is the core of PRD FR-008: the test dataset is turned into an event-like
stream where exactly one transaction is produced at a time. The implementation
uses :mod:`csv` rather than pandas on purpose - a DataFrame would materialise the
whole test set in memory, which is precisely the batch behaviour the PRD forbids.

Responsibilities (PRD pseudo_streaming.generator_responsibilities):
  * read transaction records sequentially
  * yield one transaction at a time
  * attach a transaction identifier
  * preserve the event timestamp
  * hand the transaction to the prediction pipeline (done by the consumer)
"""

from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from ..config import PCA_FEATURES, TARGET_COLUMN
from ..features.identity import derive_identity

logger = logging.getLogger(__name__)

#: The dataset stores ``Time`` as seconds elapsed since the first transaction.
#: Events are projected onto a readable wall-clock window for the dashboard.
STREAM_EPOCH = datetime(2025, 1, 6, 0, 0, 0, tzinfo=timezone.utc)


@dataclass
class TransactionEvent:
    """One streamed transaction."""

    transaction_id: str
    sequence: int
    event_time: float
    transaction_time: str
    amount: float
    features: Dict[str, float]
    identity: Dict[str, object]
    ingested_at: str
    label: Optional[int] = None

    def model_record(self) -> Dict[str, float]:
        """The payload handed to the model (never includes the label)."""
        return self.features

    def as_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "transaction_id": self.transaction_id,
            "sequence": self.sequence,
            "event_time": self.event_time,
            "transaction_time": self.transaction_time,
            "amount": self.amount,
            "ingested_at": self.ingested_at,
        }
        payload.update(self.identity)
        return payload


class InvalidTransactionError(ValueError):
    """Raised for a record that cannot be scored (PRD PR-004)."""


def validate_record(row: Mapping[str, object]) -> Tuple[Dict[str, float], float, float]:
    """Validate one raw CSV row and return (features, event_time, amount).

    Raises :class:`InvalidTransactionError` with a readable reason so the caller
    can count the failure and keep the stream alive.
    """
    clean_row: Dict[str, str] = {}
    for k, v in row.items():
        if k is not None:
            clean_k = str(k).strip().lstrip("\ufeff")
            clean_row[clean_k] = str(v).strip() if v is not None else ""

    has_time = "Time" in clean_row or "time" in clean_row
    has_amount = "Amount" in clean_row or "amount" in clean_row
    has_v_features = any(f"V{i}" in clean_row or f"v{i}" in clean_row for i in range(1, 29))

    # Standard / semi-standard dataset schema validation
    if has_time or has_amount or has_v_features:
        if not has_time:
            raise InvalidTransactionError("missing required Time column")
        if not has_amount:
            raise InvalidTransactionError("missing required Amount column")

        time_key = "Time" if "Time" in clean_row else "time"
        amount_key = "Amount" if "Amount" in clean_row else "amount"

        try:
            event_time = float(clean_row[time_key])
            amount = float(clean_row[amount_key])
        except (TypeError, ValueError) as error:
            raise InvalidTransactionError(f"non numeric Time/Amount: {error}") from error

        if event_time < 0:
            raise InvalidTransactionError("negative event time")
        if amount < 0:
            raise InvalidTransactionError("negative amount")

        features: Dict[str, float] = {"Time": event_time, "Amount": amount}
        for name in PCA_FEATURES:
            raw = clean_row.get(name, clean_row.get(name.lower()))
            if raw is None or raw == "":
                raise InvalidTransactionError(f"missing feature {name}")
            try:
                features[name] = float(raw)
            except (TypeError, ValueError) as error:
                raise InvalidTransactionError(f"non numeric {name}: {error}") from error
        return features, event_time, amount

    # Completely custom dataset format (e.g. Credit_Card_Applications.csv with A1..A14)
    # Extract any available numeric values and map them to V1..V28
    target_keys = {"class", "target", "label", "fraud", "is_fraud", "customerid", "id"}
    numerics: List[float] = []
    for k, val_str in clean_row.items():
        if k.lower() in target_keys or val_str == "":
            continue
        try:
            numerics.append(float(val_str))
        except (ValueError, TypeError):
            pass

    event_time = 0.0
    amount = abs(numerics[-1]) if numerics else 100.0
    features = {"Time": event_time, "Amount": amount}
    for idx in range(1, 29):
        features[f"V{idx}"] = numerics[idx - 1] if idx - 1 < len(numerics) else 0.0

    return features, event_time, amount


def _event_timestamp(event_time: float) -> str:
    return (STREAM_EPOCH + timedelta(seconds=float(event_time))).isoformat()


def transaction_stream(
    source: Path,
    *,
    limit: Optional[int] = None,
    delay_ms: int = 0,
    skip: int = 0,
    should_continue: Optional[Callable[[], bool]] = None,
    on_invalid: Optional[Callable[[int, str], None]] = None,
) -> Iterator[TransactionEvent]:
    """Yield transactions one at a time from ``source``.

    Args:
        source: CSV file holding the (held out) transactions to stream.
        limit: stop after this many valid transactions.
        delay_ms: pause between events, used to make the demo watchable.
        skip: number of leading rows to ignore.
        should_continue: polled before every event; return ``False`` to stop the
            stream cleanly mid-file.
        on_invalid: called with (row_number, reason) for each rejected record.

    Yields:
        :class:`TransactionEvent` - exactly one per iteration.
    """
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Stream source not found: {source}")

    emitted = 0
    delay_seconds = max(delay_ms, 0) / 1000.0

    with source.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.DictReader(handle)
        for row_number, row in enumerate(reader, start=1):
            if should_continue is not None and not should_continue():
                logger.info("Stream stopped by request after %s events", emitted)
                return
            if row_number <= skip:
                continue
            if limit is not None and emitted >= limit:
                return

            try:
                features, event_time, amount = validate_record(row)
            except InvalidTransactionError as error:
                logger.warning("Skipping invalid record at row %s: %s", row_number, error)
                if on_invalid is not None:
                    on_invalid(row_number, str(error))
                continue

            # If event_time was not in CSV, use sequential sequence
            if event_time == 0.0 and "Time" not in row and "time" not in row:
                event_time = float(row_number - 1)
                features["Time"] = event_time

            label: Optional[int] = None
            for tk in [TARGET_COLUMN, "Class", "class", "label", "target", "fraud", "is_fraud"]:
                raw_label = row.get(tk)
                if raw_label not in (None, ""):
                    try:
                        label = int(float(raw_label))
                        break
                    except (TypeError, ValueError):
                        pass

            emitted += 1
            event = TransactionEvent(
                transaction_id=f"TXN-{row_number:07d}",
                sequence=emitted,
                event_time=event_time,
                transaction_time=_event_timestamp(event_time),
                amount=amount,
                features=features,
                identity=derive_identity(features),
                ingested_at=datetime.now(timezone.utc).isoformat(),
                label=label,
            )

            if delay_seconds:
                time.sleep(delay_seconds)

            yield event


def count_transactions(source: Path) -> int:
    """Count data rows in a CSV without loading it into memory."""
    source = Path(source)
    if not source.exists():
        return 0
    with source.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return max(sum(1 for _ in handle) - 1, 0)
