"""Immutable zero-rate market curves with deterministic content hashing."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Literal

from bondengine.domain.errors import BondEngineError, ErrorCode

CurveTimeBasis = Literal["period_count", "act365f"]


def validate_curve_time_basis(value: str) -> CurveTimeBasis:
    """Validate curve time basis without silent fallback."""
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.INVALID_CURVE,
            f"time_basis must be a string, got {type(value).__name__}.",
            fix_hint="Use 'period_count' or 'act365f'.",
        )
    norm = value.strip().lower()
    if norm == "period_count":
        return "period_count"
    if norm == "act365f":
        return "act365f"
    raise BondEngineError(
        ErrorCode.INVALID_CURVE,
        f"Unsupported curve time_basis: {value!r}.",
        fix_hint="Use 'period_count' or 'act365f'.",
    )


def validate_curve_settlement(
    curve: ZeroCurve,
    settlement_date: date,
    allow_mismatch: bool = False,
) -> None:
    """Reject settlement_date != curve.as_of_date unless allow_mismatch=True."""
    if not allow_mismatch and settlement_date != curve.as_of_date:
        raise BondEngineError(
            ErrorCode.INVALID_CURVE,
            (
                f"settlement_date ({settlement_date.isoformat()}) does not match "
                f"curve.as_of_date ({curve.as_of_date.isoformat()})."
            ),
            fix_hint="Align settlement_date with curve.as_of_date or pass allow_curve_date_mismatch=True.",
            details={
                "settlement_date": settlement_date.isoformat(),
                "curve_as_of_date": curve.as_of_date.isoformat(),
            },
        )


class CurveInterpolation(str, Enum):
    """Supported zero-curve interpolation methods."""

    LINEAR_ZERO = "linear_zero"
    LOG_LINEAR_DF = "log_linear_df"


def parse_interpolation(value: str | CurveInterpolation) -> CurveInterpolation:
    """Parse interpolation mode without silent fallback."""
    if isinstance(value, CurveInterpolation):
        return value
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.INVALID_CURVE,
            f"Interpolation must be a string, got {type(value).__name__}.",
        )
    norm = value.strip().lower()
    if norm in ("linear_zero", "linear", "linear-zero"):
        return CurveInterpolation.LINEAR_ZERO
    if norm in ("log_linear_df", "log-linear", "log_linear", "log-linear-df"):
        return CurveInterpolation.LOG_LINEAR_DF
    raise BondEngineError(
        ErrorCode.INVALID_CURVE,
        f"Unsupported curve interpolation mode: {value!r}.",
        fix_hint="Use 'linear_zero' or 'log_linear_df'.",
    )


def _compute_curve_hash(
    name: str,
    as_of_date: date,
    tenors: tuple[float, ...],
    zero_rates: tuple[float, ...],
    interpolation: CurveInterpolation,
) -> str:
    """Compute a deterministic SHA-256 content hash over canonical IEEE-754 curve data."""
    hasher = hashlib.sha256()
    hasher.update(name.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(as_of_date.isoformat().encode("ascii"))
    hasher.update(b"\x00")
    hasher.update(interpolation.value.encode("ascii"))
    hasher.update(b"\x00")
    hasher.update(struct.pack("<I", len(tenors)))
    for t, r in zip(tenors, zero_rates):
        hasher.update(struct.pack("<dd", float(t), float(r)))
    return hasher.hexdigest()


@dataclass(frozen=True)
class ZeroCurve:
    """Immutable zero-coupon yield curve snapshot.

    Conventions:
    - ``tenors`` are strictly increasing year fractions >= 0.0.
    - ``zero_rates`` are continuously compounded annualized rates in decimal form
      (so ``DF(t) = exp(-r(t) * t)`` at knot points).
    - Extrapolation beyond ``tenors[0]`` or ``tenors[-1]`` is flat on the zero rate.
    """

    name: str
    as_of_date: date
    tenors: tuple[float, ...]
    zero_rates: tuple[float, ...]
    interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                "Curve name must be a non-empty string.",
            )
        if isinstance(self.as_of_date, datetime) or not isinstance(self.as_of_date, date):
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                "as_of_date must be a datetime.date.",
            )
        if len(self.tenors) == 0 or len(self.tenors) != len(self.zero_rates):
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                "tenors and zero_rates must be non-empty and equal length.",
            )
        prev_t = -1.0
        clean_t: list[float] = []
        clean_r: list[float] = []
        for idx, (t_raw, r_raw) in enumerate(zip(self.tenors, self.zero_rates)):
            if isinstance(t_raw, bool) or isinstance(r_raw, bool):
                raise BondEngineError(ErrorCode.INVALID_CURVE, "Boolean values are not allowed in curve points.")
            t = float(t_raw)
            r = float(r_raw)
            if not (math.isfinite(t) and math.isfinite(r)):
                raise BondEngineError(
                    ErrorCode.INVALID_CURVE,
                    f"Non-finite curve value at index {idx}: tenor={t_raw!r}, rate={r_raw!r}.",
                )
            if t < 0.0:
                raise BondEngineError(
                    ErrorCode.INVALID_CURVE,
                    f"Curve tenor must be >= 0, got {t} at index {idx}.",
                )
            if idx > 0 and t <= prev_t:
                raise BondEngineError(
                    ErrorCode.INVALID_CURVE,
                    f"Curve tenors must be strictly increasing: {t} <= {prev_t} at index {idx}.",
                )
            prev_t = t
            clean_t.append(t)
            clean_r.append(r)

        interp = parse_interpolation(self.interpolation)
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "tenors", tuple(clean_t))
        object.__setattr__(self, "zero_rates", tuple(clean_r))
        object.__setattr__(self, "interpolation", interp)
        computed_hash = _compute_curve_hash(
            self.name, self.as_of_date, self.tenors, self.zero_rates, interp
        )
        object.__setattr__(self, "content_hash", computed_hash)

    @property
    def short_hash(self) -> str:
        """Short 8-character hash prefix for compact display."""
        return self.content_hash[:8]

    def with_interpolation(self, interpolation: CurveInterpolation | str) -> ZeroCurve:
        """Return a new ZeroCurve snapshot with a different interpolation mode and updated hash."""
        return ZeroCurve(
            name=self.name,
            as_of_date=self.as_of_date,
            tenors=self.tenors,
            zero_rates=self.zero_rates,
            interpolation=parse_interpolation(interpolation),
        )

    def zero_rate(self, t: float) -> float:
        """Evaluate interpolated continuously compounded zero rate at tenor ``t`` (years)."""
        if isinstance(t, bool) or not math.isfinite(t) or t < 0.0:
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                f"Evaluation tenor t must be finite and >= 0, got {t!r}.",
            )
        if t == 0.0:
            return self.zero_rates[0]
        if t <= self.tenors[0]:
            return self.zero_rates[0]
        if t >= self.tenors[-1]:
            return self.zero_rates[-1]

        # Binary search / linear scan over sorted tenors.
        lo = 0
        hi = len(self.tenors) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.tenors[mid] <= t:
                lo = mid
            else:
                hi = mid

        t0, t1 = self.tenors[lo], self.tenors[hi]
        r0, r1 = self.zero_rates[lo], self.zero_rates[hi]
        w = (t - t0) / (t1 - t0)

        if self.interpolation == CurveInterpolation.LINEAR_ZERO:
            return r0 + w * (r1 - r0)

        # LOG_LINEAR_DF: interpolate ln(DF(t)) = -r(t)*t linearly in t.
        log_df0 = -r0 * t0
        log_df1 = -r1 * t1
        log_df = log_df0 + w * (log_df1 - log_df0)
        return -log_df / t

    def discount_factor(self, t: float) -> float:
        """Evaluate discount factor ``exp(-r(t) * t)`` at tenor ``t`` (years)."""
        if isinstance(t, bool) or not math.isfinite(t) or t < 0.0:
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                f"Evaluation tenor t must be finite and >= 0, got {t!r}.",
            )
        if t == 0.0:
            return 1.0
        r = self.zero_rate(t)
        return math.exp(-r * t)

    @classmethod
    def from_points(
        cls,
        points: Iterable[tuple[float, float]],
        as_of_date: date | str,
        name: str = "CURVE",
        interpolation: CurveInterpolation | str = CurveInterpolation.LINEAR_ZERO,
    ) -> ZeroCurve:
        """Construct a ZeroCurve from (tenor, rate) pairs."""
        if isinstance(as_of_date, str):
            as_of_dt = date.fromisoformat(as_of_date.strip())
        elif isinstance(as_of_date, datetime) or not isinstance(as_of_date, date):
            raise BondEngineError(ErrorCode.INVALID_CURVE, "as_of_date must be date or YYYY-MM-DD.")
        else:
            as_of_dt = as_of_date
        pts = list(points)
        if not pts:
            raise BondEngineError(ErrorCode.INVALID_CURVE, "Curve points cannot be empty.")
        tenors = tuple(float(p[0]) for p in pts)
        rates = tuple(float(p[1]) for p in pts)
        return cls(
            name=name,
            as_of_date=as_of_dt,
            tenors=tenors,
            zero_rates=rates,
            interpolation=parse_interpolation(interpolation),
        )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        as_of_date: date | str | None = None,
        name: str | None = None,
        interpolation: CurveInterpolation | str = CurveInterpolation.LINEAR_ZERO,
    ) -> ZeroCurve:
        """Load a zero curve from a CSV file with columns ``tenor`` and ``rate`` (plus optional ``as_of_date``)."""
        file_path = Path(path)
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise BondEngineError(ErrorCode.INVALID_CURVE, f"Empty curve CSV: {file_path}")
            fields = {f.strip().lower(): f for f in reader.fieldnames}
            tenor_col = fields.get("tenor") or fields.get("tenor_years")
            rate_col = fields.get("rate") or fields.get("zero_rate")
            asof_col = fields.get("as_of_date")
            if tenor_col is None or rate_col is None:
                raise BondEngineError(
                    ErrorCode.INVALID_CURVE,
                    "Curve CSV must contain 'tenor' (or 'tenor_years') and 'rate' (or 'zero_rate') columns.",
                )
            points: list[tuple[float, float]] = []
            inferred_as_of: str | None = None
            for row in reader:
                try:
                    t = float(row[tenor_col])
                    r = float(row[rate_col])
                except (TypeError, ValueError) as exc:
                    raise BondEngineError(ErrorCode.INVALID_CURVE, f"Invalid numeric curve row: {row}") from exc
                points.append((t, r))
                if inferred_as_of is None and asof_col is not None and row.get(asof_col):
                    inferred_as_of = row[asof_col].strip()

        resolved_as_of = as_of_date if as_of_date is not None else inferred_as_of
        if resolved_as_of is None:
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                "Explicit as_of_date is required when not present in CSV.",
            )
        return cls.from_points(
            points=points,
            as_of_date=resolved_as_of,
            name=name or file_path.stem,
            interpolation=interpolation,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> ZeroCurve:
        """Load a zero curve from a local JSON file path (trusted CLI/local usage only)."""
        file_path = Path(path)
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                f"Failed to read zero-curve JSON file {file_path}: {exc}",
                fix_hint="Provide a readable UTF-8 JSON file containing curve points.",
            ) from exc
        return cls.from_json(text)

    @classmethod
    def from_json(cls, payload: str | dict[str, Any]) -> ZeroCurve:
        """Load a zero curve from a JSON string or dictionary (no filesystem path reading)."""
        if isinstance(payload, str):
            try:
                data = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise BondEngineError(
                    ErrorCode.INVALID_CURVE,
                    f"Malformed zero-curve JSON string: {exc.msg}",
                    fix_hint="Supply a valid JSON object containing 'as_of_date' and 'points'.",
                ) from exc
        elif isinstance(payload, dict):
            data = payload
        else:
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                f"Unsupported curve JSON input: {type(payload).__name__}",
                fix_hint="Supply a JSON object string or dictionary.",
            )

        if not isinstance(data, dict):
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                "Curve JSON payload must be a JSON object.",
                fix_hint="Supply a JSON object with 'as_of_date' and 'points'.",
            )

        try:
            if "points" in data:
                pts = [(float(p["tenor"]), float(p["rate"])) for p in data["points"]]
            elif "tenors" in data and "zero_rates" in data:
                pts = [(float(t), float(r)) for t, r in zip(data["tenors"], data["zero_rates"])]
            else:
                raise BondEngineError(
                    ErrorCode.INVALID_CURVE,
                    "Curve JSON must contain 'points' or ('tenors' and 'zero_rates').",
                )
            as_of_raw = data["as_of_date"]
        except BondEngineError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise BondEngineError(
                ErrorCode.INVALID_CURVE,
                f"Invalid zero-curve JSON structure: {exc}",
                fix_hint="Provide 'as_of_date' (YYYY-MM-DD) and numeric 'points' [{tenor, rate}].",
            ) from exc

        return cls.from_points(
            points=pts,
            as_of_date=as_of_raw,
            name=str(data.get("name", "CURVE")),
            interpolation=data.get("interpolation", CurveInterpolation.LINEAR_ZERO),
        )
