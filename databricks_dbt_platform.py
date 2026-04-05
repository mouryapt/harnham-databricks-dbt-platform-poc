"""
Databricks dbt Data Platform POC
Demonstrates production-grade patterns for Databricks lakehouse architecture,
dbt model registry, data quality monitoring, governance, and medallion pipeline orchestration.
"""

from __future__ import annotations

import datetime
import hashlib
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ClusterState(Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    TERMINATED = "TERMINATED"
    ERROR = "ERROR"


class DeltaTableState(Enum):
    CREATED = "CREATED"
    ACTIVE = "ACTIVE"
    COMPACTING = "COMPACTING"


class MedallionLayer(Enum):
    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"


class IncrementalStrategy(Enum):
    FULL_REFRESH = "full_refresh"
    INCREMENTAL = "incremental"
    SNAPSHOT = "snapshot"


class QualityRuleType(Enum):
    NULL_CHECK = "null_check"
    RANGE_CHECK = "range_check"
    UNIQUENESS = "uniqueness"
    REFERENTIAL_INTEGRITY = "referential_integrity"


class PIICategory(Enum):
    EMAIL = "email"
    PHONE = "phone"
    NAME = "name"
    ADDRESS = "address"
    NIN = "national_insurance_number"
    FINANCIAL = "financial"


# ---------------------------------------------------------------------------
# 1. DatabricksCluster
# ---------------------------------------------------------------------------

@dataclass
class AutoScalingPolicy:
    min_workers: int
    max_workers: int
    scale_up_threshold: float = 0.8   # CPU utilisation
    scale_down_threshold: float = 0.2

    def validate(self) -> bool:
        if self.min_workers < 1:
            raise ValueError("min_workers must be >= 1")
        if self.max_workers < self.min_workers:
            raise ValueError("max_workers must be >= min_workers")
        return True


class DatabricksCluster:
    """Manages a simulated Databricks cluster lifecycle."""

    def __init__(
        self,
        name: str,
        spark_version: str = "13.3.x-scala2.12",
        node_type: str = "Standard_DS3_v2",
        autoscaling: Optional[AutoScalingPolicy] = None,
    ) -> None:
        if not name:
            raise ValueError("Cluster name cannot be empty")
        self.cluster_id: str = f"cluster-{uuid.uuid4().hex[:8]}"
        self.name = name
        self.spark_version = spark_version
        self.node_type = node_type
        self.autoscaling = autoscaling
        self.state = ClusterState.STOPPED
        self._health_checks: List[Dict[str, Any]] = []
        self._events: List[str] = []

    # -- lifecycle ----------------------------------------------------------

    def create(self) -> str:
        self.state = ClusterState.PENDING
        self._events.append(f"CREATED at {datetime.datetime.utcnow().isoformat()}")
        return self.cluster_id

    def start(self) -> ClusterState:
        if self.state not in (ClusterState.STOPPED, ClusterState.PENDING):
            raise RuntimeError(f"Cannot start cluster in state {self.state}")
        self.state = ClusterState.RUNNING
        self._events.append("STARTED")
        return self.state

    def stop(self) -> ClusterState:
        if self.state != ClusterState.RUNNING:
            raise RuntimeError(f"Cannot stop cluster in state {self.state}")
        self.state = ClusterState.STOPPED
        self._events.append("STOPPED")
        return self.state

    # -- autoscaling --------------------------------------------------------

    def apply_autoscaling_policy(self, policy: AutoScalingPolicy) -> bool:
        policy.validate()
        self.autoscaling = policy
        self._events.append(
            f"AUTOSCALING applied: min={policy.min_workers} max={policy.max_workers}"
        )
        return True

    def get_recommended_workers(self, current_utilisation: float) -> int:
        if self.autoscaling is None:
            raise RuntimeError("No autoscaling policy configured")
        p = self.autoscaling
        if current_utilisation >= p.scale_up_threshold:
            return p.max_workers
        if current_utilisation <= p.scale_down_threshold:
            return p.min_workers
        mid = (p.min_workers + p.max_workers) // 2
        return max(p.min_workers, mid)

    # -- health -------------------------------------------------------------

    def health_check(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "cluster_id": self.cluster_id,
            "name": self.name,
            "state": self.state.value,
            "healthy": self.state == ClusterState.RUNNING,
            "spark_version": self.spark_version,
            "timestamp": datetime.datetime.utcnow().isoformat(),
        }
        self._health_checks.append(result)
        return result

    @property
    def event_log(self) -> List[str]:
        return list(self._events)


# ---------------------------------------------------------------------------
# 2. DeltaTable
# ---------------------------------------------------------------------------

@dataclass
class DeltaSchema:
    columns: Dict[str, str]  # name -> type
    partition_by: Optional[List[str]] = None

    def evolve(self, new_columns: Dict[str, str]) -> "DeltaSchema":
        merged = {**self.columns, **new_columns}
        return DeltaSchema(columns=merged, partition_by=self.partition_by)


class DeltaTable:
    """Simulates Delta table operations including schema evolution and compaction."""

    def __init__(self, name: str, schema: DeltaSchema, location: str = "/delta/") -> None:
        if not name:
            raise ValueError("Table name cannot be empty")
        self.table_id: str = f"delta-{uuid.uuid4().hex[:8]}"
        self.name = name
        self.schema = schema
        self.location = f"{location}{name}"
        self.state = DeltaTableState.CREATED
        self._rows: List[Dict[str, Any]] = []
        self._version: int = 0
        self._history: List[Dict[str, Any]] = []

    def _log(self, operation: str, detail: str = "") -> None:
        self._history.append({
            "version": self._version,
            "operation": operation,
            "detail": detail,
            "timestamp": datetime.datetime.utcnow().isoformat(),
        })

    # -- operations ---------------------------------------------------------

    def create(self) -> bool:
        self.state = DeltaTableState.ACTIVE
        self._log("CREATE", f"schema={list(self.schema.columns.keys())}")
        return True

    def append(self, rows: List[Dict[str, Any]]) -> int:
        if self.state != DeltaTableState.ACTIVE:
            raise RuntimeError("Table is not active")
        self._rows.extend(rows)
        self._version += 1
        self._log("APPEND", f"rows_added={len(rows)}")
        return len(rows)

    def merge(self, incoming: List[Dict[str, Any]], key_column: str) -> Dict[str, int]:
        """Upsert: update existing rows by key, insert new ones."""
        if self.state != DeltaTableState.ACTIVE:
            raise RuntimeError("Table is not active")
        index = {row[key_column]: i for i, row in enumerate(self._rows) if key_column in row}
        inserted = updated = 0
        for row in incoming:
            k = row.get(key_column)
            if k in index:
                self._rows[index[k]] = row
                updated += 1
            else:
                self._rows.append(row)
                inserted += 1
        self._version += 1
        self._log("MERGE", f"inserted={inserted} updated={updated}")
        return {"inserted": inserted, "updated": updated}

    def evolve_schema(self, new_columns: Dict[str, str]) -> DeltaSchema:
        self.schema = self.schema.evolve(new_columns)
        self._version += 1
        self._log("SCHEMA_EVOLUTION", f"added={list(new_columns.keys())}")
        return self.schema

    def compact(self, target_file_size_mb: int = 128) -> Dict[str, Any]:
        self.state = DeltaTableState.COMPACTING
        result = {
            "table": self.name,
            "version_before": self._version,
            "target_file_size_mb": target_file_size_mb,
            "rows_compacted": len(self._rows),
        }
        self._version += 1
        self.state = DeltaTableState.ACTIVE
        self._log("COMPACT", f"target_size={target_file_size_mb}MB")
        result["version_after"] = self._version
        return result

    # -- introspection ------------------------------------------------------

    @property
    def row_count(self) -> int:
        return len(self._rows)

    @property
    def version(self) -> int:
        return self._version

    def get_partition_values(self, partition_col: str) -> List[Any]:
        return list({r[partition_col] for r in self._rows if partition_col in r})

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)


# ---------------------------------------------------------------------------
# 3. DbtModelRegistry
# ---------------------------------------------------------------------------

@dataclass
class DbtModel:
    name: str
    layer: MedallionLayer
    sql_definition: str
    incremental_strategy: IncrementalStrategy = IncrementalStrategy.FULL_REFRESH
    depends_on: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    test_results: Dict[str, bool] = field(default_factory=dict)
    last_run: Optional[str] = None


class DbtModelRegistry:
    """Registry for dbt models with lineage tracking and test results."""

    def __init__(self) -> None:
        self._models: Dict[str, DbtModel] = {}

    def register(self, model: DbtModel) -> str:
        self._models[model.name] = model
        return model.name

    def get(self, name: str) -> DbtModel:
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found in registry")
        return self._models[name]

    def get_by_layer(self, layer: MedallionLayer) -> List[DbtModel]:
        return [m for m in self._models.values() if m.layer == layer]

    def get_lineage(self, model_name: str) -> List[str]:
        """Return ordered list of upstream dependencies (BFS)."""
        visited: List[str] = []
        queue = [model_name]
        seen = set()
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            if current != model_name:
                visited.append(current)
            model = self._models.get(current)
            if model:
                queue.extend(model.depends_on)
        return visited

    def record_test_result(self, model_name: str, test_name: str, passed: bool) -> None:
        model = self.get(model_name)
        model.test_results[test_name] = passed
        model.last_run = datetime.datetime.utcnow().isoformat()

    def get_test_summary(self, model_name: str) -> Dict[str, Any]:
        model = self.get(model_name)
        total = len(model.test_results)
        passed = sum(1 for v in model.test_results.values() if v)
        return {
            "model": model_name,
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total > 0 else 0.0,
        }

    def set_incremental_strategy(
        self, model_name: str, strategy: IncrementalStrategy
    ) -> IncrementalStrategy:
        model = self.get(model_name)
        model.incremental_strategy = strategy
        return strategy

    @property
    def all_models(self) -> List[str]:
        return list(self._models.keys())

    @property
    def model_count(self) -> int:
        return len(self._models)


# ---------------------------------------------------------------------------
# 4. DataQualityMonitor
# ---------------------------------------------------------------------------

@dataclass
class QualityRule:
    rule_id: str
    rule_type: QualityRuleType
    column: str
    params: Dict[str, Any] = field(default_factory=dict)
    threshold: float = 1.0  # fraction of rows that must pass (1.0 = 100%)


@dataclass
class QualityCheckResult:
    rule_id: str
    column: str
    rule_type: str
    rows_checked: int
    rows_passed: int
    pass_rate: float
    passed: bool
    timestamp: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat())


class DataQualityMonitor:
    """Registers data quality rules and runs checks against tabular data."""

    def __init__(self, dataset_name: str) -> None:
        self.dataset_name = dataset_name
        self._rules: Dict[str, QualityRule] = {}
        self._results: List[QualityCheckResult] = []

    def register_rule(self, rule: QualityRule) -> str:
        self._rules[rule.rule_id] = rule
        return rule.rule_id

    def _check_null(self, rows: List[Dict], rule: QualityRule) -> Tuple[int, int]:
        passed = sum(1 for r in rows if r.get(rule.column) is not None)
        return len(rows), passed

    def _check_range(self, rows: List[Dict], rule: QualityRule) -> Tuple[int, int]:
        lo = rule.params.get("min")
        hi = rule.params.get("max")
        count = 0
        for r in rows:
            val = r.get(rule.column)
            if val is None:
                continue
            ok = True
            if lo is not None and val < lo:
                ok = False
            if hi is not None and val > hi:
                ok = False
            if ok:
                count += 1
        return len(rows), count

    def _check_uniqueness(self, rows: List[Dict], rule: QualityRule) -> Tuple[int, int]:
        values = [r.get(rule.column) for r in rows if r.get(rule.column) is not None]
        unique_count = len(set(values))
        return len(rows), unique_count

    def _check_referential_integrity(
        self, rows: List[Dict], rule: QualityRule
    ) -> Tuple[int, int]:
        valid_set: set = set(rule.params.get("valid_values", []))
        passed = sum(1 for r in rows if r.get(rule.column) in valid_set)
        return len(rows), passed

    def run_checks(self, data: List[Dict[str, Any]]) -> List[QualityCheckResult]:
        batch_results: List[QualityCheckResult] = []
        for rule in self._rules.values():
            if rule.rule_type == QualityRuleType.NULL_CHECK:
                total, passed = self._check_null(data, rule)
            elif rule.rule_type == QualityRuleType.RANGE_CHECK:
                total, passed = self._check_range(data, rule)
            elif rule.rule_type == QualityRuleType.UNIQUENESS:
                total, passed = self._check_uniqueness(data, rule)
            elif rule.rule_type == QualityRuleType.REFERENTIAL_INTEGRITY:
                total, passed = self._check_referential_integrity(data, rule)
            else:
                continue
            pass_rate = passed / total if total > 0 else 0.0
            result = QualityCheckResult(
                rule_id=rule.rule_id,
                column=rule.column,
                rule_type=rule.rule_type.value,
                rows_checked=total,
                rows_passed=passed,
                pass_rate=pass_rate,
                passed=pass_rate >= rule.threshold,
            )
            batch_results.append(result)
        self._results.extend(batch_results)
        return batch_results

    def quality_report(self) -> Dict[str, Any]:
        if not self._results:
            return {"dataset": self.dataset_name, "checks_run": 0, "overall_score": 0.0}
        total = len(self._results)
        passed = sum(1 for r in self._results if r.passed)
        score = passed / total
        return {
            "dataset": self.dataset_name,
            "checks_run": total,
            "checks_passed": passed,
            "checks_failed": total - passed,
            "overall_score": round(score, 4),
            "results": [
                {
                    "rule_id": r.rule_id,
                    "column": r.column,
                    "type": r.rule_type,
                    "pass_rate": round(r.pass_rate, 4),
                    "passed": r.passed,
                }
                for r in self._results
            ],
        }

    @property
    def rule_count(self) -> int:
        return len(self._rules)


# ---------------------------------------------------------------------------
# 5. DataGovernanceEngine
# ---------------------------------------------------------------------------

def _mask_value(value: Any, category: PIICategory) -> str:
    if value is None:
        return "NULL"
    raw = str(value)
    if category in (PIICategory.EMAIL,):
        parts = raw.split("@")
        return f"{parts[0][:2]}***@{parts[1]}" if len(parts) == 2 else "***@***"
    if category in (PIICategory.PHONE,):
        return raw[:3] + "****" + raw[-2:] if len(raw) > 5 else "****"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass
class DataLineageEntry:
    source: str
    target: str
    transformation: str
    timestamp: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat())


class DataGovernanceEngine:
    """Manages PII classification, column masking, lineage, and GDPR compliance."""

    def __init__(self) -> None:
        self._pii_registry: Dict[str, PIICategory] = {}  # column -> category
        self._lineage: List[DataLineageEntry] = []
        self._access_policies: Dict[str, List[str]] = {}  # column -> allowed_roles

    def register_pii_column(self, column: str, category: PIICategory) -> None:
        self._pii_registry[column] = category

    def apply_column_masking(
        self, rows: List[Dict[str, Any]], requesting_role: str = "analyst"
    ) -> List[Dict[str, Any]]:
        masked_rows = []
        for row in rows:
            masked_row = {}
            for col, val in row.items():
                if col in self._pii_registry:
                    allowed = self._access_policies.get(col, [])
                    if requesting_role not in allowed:
                        masked_row[col] = _mask_value(val, self._pii_registry[col])
                    else:
                        masked_row[col] = val
                else:
                    masked_row[col] = val
            masked_rows.append(masked_row)
        return masked_rows

    def record_lineage(
        self, source: str, target: str, transformation: str
    ) -> DataLineageEntry:
        entry = DataLineageEntry(source=source, target=target, transformation=transformation)
        self._lineage.append(entry)
        return entry

    def get_lineage_for(self, target: str) -> List[DataLineageEntry]:
        return [e for e in self._lineage if e.target == target]

    def set_access_policy(self, column: str, allowed_roles: List[str]) -> None:
        self._access_policies[column] = allowed_roles

    def gdpr_compliance_check(self) -> Dict[str, Any]:
        """Returns compliance status: checks all PII columns have access policies."""
        unprotected = [
            col for col in self._pii_registry if col not in self._access_policies
        ]
        compliant = len(unprotected) == 0
        return {
            "compliant": compliant,
            "pii_columns_registered": len(self._pii_registry),
            "pii_columns_protected": len(self._pii_registry) - len(unprotected),
            "unprotected_columns": unprotected,
            "lineage_entries": len(self._lineage),
        }

    @property
    def pii_columns(self) -> List[str]:
        return list(self._pii_registry.keys())


# ---------------------------------------------------------------------------
# 6. MedallionPipeline
# ---------------------------------------------------------------------------

@dataclass
class PipelineRun:
    run_id: str
    started_at: str
    layers_completed: List[str] = field(default_factory=list)
    row_counts: Dict[str, int] = field(default_factory=dict)
    sla_met: bool = True
    finished_at: Optional[str] = None
    status: str = "RUNNING"
    errors: List[str] = field(default_factory=list)


class MedallionPipeline:
    """Orchestrates raw -> Bronze -> Silver -> Gold medallion data flow."""

    def __init__(
        self,
        name: str,
        cluster: Optional[DatabricksCluster] = None,
        sla_seconds: int = 3600,
    ) -> None:
        self.name = name
        self.cluster = cluster
        self.sla_seconds = sla_seconds
        self._runs: List[PipelineRun] = []

    # -- internal layer processors -----------------------------------------

    def _process_bronze(self, raw_data: List[Dict]) -> List[Dict]:
        """Raw ingestion: add metadata columns, no transformation."""
        return [
            {**row, "_ingested_at": datetime.datetime.utcnow().isoformat(), "_layer": "bronze"}
            for row in raw_data
        ]

    def _process_silver(self, bronze_data: List[Dict]) -> List[Dict]:
        """Cleanse and conform: remove nulls, add _layer tag."""
        return [
            {**{k: v for k, v in row.items() if v is not None}, "_layer": "silver"}
            for row in bronze_data
        ]

    def _process_gold(self, silver_data: List[Dict]) -> List[Dict]:
        """Aggregate / enrich: add business metrics."""
        return [
            {**row, "_layer": "gold", "_processed": True}
            for row in silver_data
        ]

    # -- public run interface -----------------------------------------------

    def run(self, raw_data: List[Dict[str, Any]]) -> PipelineRun:
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        start_dt = datetime.datetime.utcnow()
        pr = PipelineRun(run_id=run_id, started_at=start_dt.isoformat())

        try:
            bronze = self._process_bronze(raw_data)
            pr.layers_completed.append(MedallionLayer.BRONZE.value)
            pr.row_counts[MedallionLayer.BRONZE.value] = len(bronze)

            silver = self._process_silver(bronze)
            pr.layers_completed.append(MedallionLayer.SILVER.value)
            pr.row_counts[MedallionLayer.SILVER.value] = len(silver)

            gold = self._process_gold(silver)
            pr.layers_completed.append(MedallionLayer.GOLD.value)
            pr.row_counts[MedallionLayer.GOLD.value] = len(gold)

            end_dt = datetime.datetime.utcnow()
            elapsed = (end_dt - start_dt).total_seconds()
            pr.sla_met = elapsed <= self.sla_seconds
            pr.finished_at = end_dt.isoformat()
            pr.status = "COMPLETED"

        except Exception as exc:  # noqa: BLE001
            pr.errors.append(str(exc))
            pr.status = "FAILED"
            pr.sla_met = False

        self._runs.append(pr)
        return pr

    def get_last_run(self) -> Optional[PipelineRun]:
        return self._runs[-1] if self._runs else None

    def get_run_history(self) -> List[PipelineRun]:
        return list(self._runs)

    def check_sla(self) -> Dict[str, Any]:
        if not self._runs:
            return {"pipeline": self.name, "runs": 0, "sla_compliance_rate": 0.0}
        total = len(self._runs)
        met = sum(1 for r in self._runs if r.sla_met)
        return {
            "pipeline": self.name,
            "runs": total,
            "sla_met": met,
            "sla_compliance_rate": round(met / total, 4),
        }
