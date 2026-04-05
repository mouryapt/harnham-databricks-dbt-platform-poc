"""
Comprehensive tests for the Harnham Databricks dbt Data Platform POC.
Covers all six major classes with TDD principles.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from databricks_dbt_platform import (
    AutoScalingPolicy,
    ClusterState,
    DataGovernanceEngine,
    DataQualityMonitor,
    DatabricksCluster,
    DbtModel,
    DbtModelRegistry,
    DeltaSchema,
    DeltaTable,
    DeltaTableState,
    IncrementalStrategy,
    MedallionLayer,
    MedallionPipeline,
    PIICategory,
    QualityRule,
    QualityRuleType,
)


# ===========================================================================
# TestDatabricksCluster
# ===========================================================================

class TestDatabricksCluster:

    def test_create_cluster_returns_id(self):
        cluster = DatabricksCluster("test-cluster")
        cluster_id = cluster.create()
        assert cluster_id.startswith("cluster-")
        assert cluster.state == ClusterState.PENDING

    def test_start_cluster_changes_state_to_running(self):
        cluster = DatabricksCluster("my-cluster")
        cluster.create()
        state = cluster.start()
        assert state == ClusterState.RUNNING

    def test_stop_cluster_changes_state_to_stopped(self):
        cluster = DatabricksCluster("my-cluster")
        cluster.create()
        cluster.start()
        state = cluster.stop()
        assert state == ClusterState.STOPPED

    def test_apply_autoscaling_policy(self):
        cluster = DatabricksCluster("auto-cluster")
        policy = AutoScalingPolicy(min_workers=2, max_workers=10)
        result = cluster.apply_autoscaling_policy(policy)
        assert result is True
        assert cluster.autoscaling.max_workers == 10

    def test_health_check_running_cluster(self):
        cluster = DatabricksCluster("healthy-cluster")
        cluster.create()
        cluster.start()
        hc = cluster.health_check()
        assert hc["healthy"] is True
        assert hc["state"] == "RUNNING"

    def test_health_check_stopped_cluster(self):
        cluster = DatabricksCluster("idle-cluster")
        cluster.create()
        hc = cluster.health_check()
        assert hc["healthy"] is False

    def test_cluster_states_sequence(self):
        cluster = DatabricksCluster("state-cluster")
        assert cluster.state == ClusterState.STOPPED
        cluster.create()
        assert cluster.state == ClusterState.PENDING
        cluster.start()
        assert cluster.state == ClusterState.RUNNING
        cluster.stop()
        assert cluster.state == ClusterState.STOPPED

    def test_invalid_config_empty_name_raises(self):
        with pytest.raises(ValueError, match="Cluster name cannot be empty"):
            DatabricksCluster("")

    def test_autoscaling_scale_up_recommendation(self):
        cluster = DatabricksCluster("scale-cluster")
        policy = AutoScalingPolicy(min_workers=2, max_workers=10)
        cluster.apply_autoscaling_policy(policy)
        workers = cluster.get_recommended_workers(0.9)
        assert workers == 10

    def test_autoscaling_scale_down_recommendation(self):
        cluster = DatabricksCluster("scale-cluster")
        policy = AutoScalingPolicy(min_workers=2, max_workers=10)
        cluster.apply_autoscaling_policy(policy)
        workers = cluster.get_recommended_workers(0.1)
        assert workers == 2


# ===========================================================================
# TestDeltaTable
# ===========================================================================

class TestDeltaTable:

    def _make_table(self, name="orders") -> DeltaTable:
        schema = DeltaSchema(columns={"id": "int", "amount": "float", "status": "string"})
        table = DeltaTable(name, schema)
        table.create()
        return table

    def test_create_table_sets_active_state(self):
        table = self._make_table()
        assert table.state == DeltaTableState.ACTIVE

    def test_append_rows_increases_row_count(self):
        table = self._make_table()
        rows = [{"id": 1, "amount": 99.9, "status": "NEW"}]
        added = table.append(rows)
        assert added == 1
        assert table.row_count == 1

    def test_merge_upsert_inserts_and_updates(self):
        table = self._make_table()
        table.append([{"id": 1, "amount": 10.0, "status": "NEW"}])
        result = table.merge(
            [{"id": 1, "amount": 20.0, "status": "UPDATED"}, {"id": 2, "amount": 5.0, "status": "NEW"}],
            key_column="id",
        )
        assert result["inserted"] == 1
        assert result["updated"] == 1
        assert table.row_count == 2

    def test_schema_evolution_adds_columns(self):
        table = self._make_table()
        new_schema = table.evolve_schema({"created_at": "timestamp"})
        assert "created_at" in new_schema.columns
        assert "id" in new_schema.columns

    def test_compaction_returns_version_info(self):
        table = self._make_table()
        table.append([{"id": i, "amount": float(i), "status": "OK"} for i in range(100)])
        result = table.compact()
        assert result["rows_compacted"] == 100
        assert result["version_after"] > result["version_before"]

    def test_row_count_after_multiple_appends(self):
        table = self._make_table()
        table.append([{"id": 1}])
        table.append([{"id": 2}, {"id": 3}])
        assert table.row_count == 3

    def test_partition_values(self):
        table = self._make_table()
        table.append([
            {"id": 1, "status": "NEW"},
            {"id": 2, "status": "SHIPPED"},
            {"id": 3, "status": "NEW"},
        ])
        partitions = table.get_partition_values("status")
        assert set(partitions) == {"NEW", "SHIPPED"}

    def test_empty_name_raises(self):
        with pytest.raises(ValueError):
            DeltaTable("", DeltaSchema({"id": "int"}))


# ===========================================================================
# TestDbtModelRegistry
# ===========================================================================

class TestDbtModelRegistry:

    def _bronze_model(self, name="raw_orders") -> DbtModel:
        return DbtModel(name=name, layer=MedallionLayer.BRONZE, sql_definition="SELECT * FROM raw.orders")

    def _silver_model(self, name="clean_orders", depends_on=None) -> DbtModel:
        return DbtModel(
            name=name,
            layer=MedallionLayer.SILVER,
            sql_definition="SELECT id, amount FROM bronze.raw_orders",
            depends_on=depends_on or ["raw_orders"],
        )

    def _gold_model(self, name="agg_revenue", depends_on=None) -> DbtModel:
        return DbtModel(
            name=name,
            layer=MedallionLayer.GOLD,
            sql_definition="SELECT SUM(amount) FROM silver.clean_orders",
            depends_on=depends_on or ["clean_orders"],
        )

    def test_register_model_returns_name(self):
        registry = DbtModelRegistry()
        name = registry.register(self._bronze_model())
        assert name == "raw_orders"
        assert registry.model_count == 1

    def test_get_bronze_layer_models(self):
        registry = DbtModelRegistry()
        registry.register(self._bronze_model("b1"))
        registry.register(self._bronze_model("b2"))
        registry.register(self._silver_model())
        bronze_models = registry.get_by_layer(MedallionLayer.BRONZE)
        assert len(bronze_models) == 2

    def test_get_silver_layer_models(self):
        registry = DbtModelRegistry()
        registry.register(self._silver_model())
        silver = registry.get_by_layer(MedallionLayer.SILVER)
        assert len(silver) == 1
        assert silver[0].layer == MedallionLayer.SILVER

    def test_get_gold_layer_models(self):
        registry = DbtModelRegistry()
        registry.register(self._gold_model())
        gold = registry.get_by_layer(MedallionLayer.GOLD)
        assert len(gold) == 1

    def test_lineage_tracking(self):
        registry = DbtModelRegistry()
        registry.register(self._bronze_model("raw_orders"))
        registry.register(self._silver_model("clean_orders", depends_on=["raw_orders"]))
        registry.register(self._gold_model("agg_revenue", depends_on=["clean_orders"]))
        lineage = registry.get_lineage("agg_revenue")
        assert "clean_orders" in lineage
        assert "raw_orders" in lineage

    def test_record_test_results(self):
        registry = DbtModelRegistry()
        registry.register(self._bronze_model())
        registry.record_test_result("raw_orders", "not_null_id", True)
        registry.record_test_result("raw_orders", "unique_id", True)
        registry.record_test_result("raw_orders", "accepted_values_status", False)
        summary = registry.get_test_summary("raw_orders")
        assert summary["total_tests"] == 3
        assert summary["passed"] == 2
        assert summary["failed"] == 1

    def test_set_incremental_strategy(self):
        registry = DbtModelRegistry()
        registry.register(self._silver_model())
        strategy = registry.set_incremental_strategy("clean_orders", IncrementalStrategy.INCREMENTAL)
        assert strategy == IncrementalStrategy.INCREMENTAL
        model = registry.get("clean_orders")
        assert model.incremental_strategy == IncrementalStrategy.INCREMENTAL

    def test_get_unknown_model_raises(self):
        registry = DbtModelRegistry()
        with pytest.raises(KeyError):
            registry.get("does_not_exist")


# ===========================================================================
# TestDataQualityMonitor
# ===========================================================================

class TestDataQualityMonitor:

    def _sample_data(self):
        return [
            {"id": 1, "email": "a@test.com", "age": 25, "country": "UK"},
            {"id": 2, "email": "b@test.com", "age": 30, "country": "US"},
            {"id": 3, "email": None,          "age": 200, "country": "XX"},
            {"id": 4, "email": "c@test.com", "age": 40, "country": "UK"},
        ]

    def test_null_check_passes_when_no_nulls(self):
        monitor = DataQualityMonitor("users")
        rule = QualityRule("r1", QualityRuleType.NULL_CHECK, "id")
        monitor.register_rule(rule)
        results = monitor.run_checks(self._sample_data())
        r = next(r for r in results if r.rule_id == "r1")
        assert r.pass_rate == 1.0
        assert r.passed is True

    def test_null_check_fails_when_nulls_present(self):
        monitor = DataQualityMonitor("users")
        rule = QualityRule("r_email_null", QualityRuleType.NULL_CHECK, "email")
        monitor.register_rule(rule)
        results = monitor.run_checks(self._sample_data())
        r = results[0]
        assert r.pass_rate < 1.0

    def test_range_check_detects_out_of_range(self):
        monitor = DataQualityMonitor("users")
        rule = QualityRule(
            "r_age", QualityRuleType.RANGE_CHECK, "age",
            params={"min": 0, "max": 120}, threshold=1.0
        )
        monitor.register_rule(rule)
        results = monitor.run_checks(self._sample_data())
        r = results[0]
        assert r.passed is False  # age=200 violates max=120

    def test_uniqueness_check(self):
        monitor = DataQualityMonitor("users")
        rule = QualityRule("r_id_unique", QualityRuleType.UNIQUENESS, "id")
        monitor.register_rule(rule)
        results = monitor.run_checks(self._sample_data())
        r = results[0]
        assert r.rows_passed == r.rows_checked  # all IDs unique

    def test_referential_integrity_check(self):
        monitor = DataQualityMonitor("users")
        rule = QualityRule(
            "r_country", QualityRuleType.REFERENTIAL_INTEGRITY, "country",
            params={"valid_values": ["UK", "US", "DE"]}, threshold=1.0
        )
        monitor.register_rule(rule)
        results = monitor.run_checks(self._sample_data())
        r = results[0]
        assert r.passed is False  # "XX" is not valid

    def test_quality_score_in_report(self):
        monitor = DataQualityMonitor("orders")
        monitor.register_rule(QualityRule("r1", QualityRuleType.NULL_CHECK, "id"))
        monitor.run_checks([{"id": 1}, {"id": 2}])
        report = monitor.quality_report()
        assert report["overall_score"] == 1.0
        assert report["checks_passed"] == 1

    def test_threshold_failure_marks_check_failed(self):
        monitor = DataQualityMonitor("events")
        # threshold=1.0 means 100% must pass; row with None email will fail
        rule = QualityRule("r_email", QualityRuleType.NULL_CHECK, "email", threshold=1.0)
        monitor.register_rule(rule)
        results = monitor.run_checks([{"email": "ok@test.com"}, {"email": None}])
        r = results[0]
        assert r.passed is False

    def test_empty_data_returns_zero_pass_rate(self):
        monitor = DataQualityMonitor("empty")
        rule = QualityRule("r1", QualityRuleType.NULL_CHECK, "id")
        monitor.register_rule(rule)
        results = monitor.run_checks([])
        r = results[0]
        assert r.pass_rate == 0.0


# ===========================================================================
# TestDataGovernanceEngine
# ===========================================================================

class TestDataGovernanceEngine:

    def _sample_users(self):
        return [
            {"id": 1, "email": "alice@example.com", "phone": "07700900000", "salary": 50000},
            {"id": 2, "email": "bob@example.com",   "phone": "07700900001", "salary": 60000},
        ]

    def test_pii_registration(self):
        engine = DataGovernanceEngine()
        engine.register_pii_column("email", PIICategory.EMAIL)
        engine.register_pii_column("phone", PIICategory.PHONE)
        assert "email" in engine.pii_columns
        assert "phone" in engine.pii_columns

    def test_column_masking_obscures_pii(self):
        engine = DataGovernanceEngine()
        engine.register_pii_column("email", PIICategory.EMAIL)
        masked = engine.apply_column_masking(self._sample_users(), requesting_role="analyst")
        for row in masked:
            assert "***" in row["email"]

    def test_column_masking_allows_privileged_role(self):
        engine = DataGovernanceEngine()
        engine.register_pii_column("email", PIICategory.EMAIL)
        engine.set_access_policy("email", allowed_roles=["data_owner"])
        masked = engine.apply_column_masking(self._sample_users(), requesting_role="data_owner")
        assert masked[0]["email"] == "alice@example.com"

    def test_data_lineage_recording(self):
        engine = DataGovernanceEngine()
        entry = engine.record_lineage("raw.users", "bronze.users", "passthrough")
        assert entry.source == "raw.users"
        assert entry.target == "bronze.users"

    def test_get_lineage_for_target(self):
        engine = DataGovernanceEngine()
        engine.record_lineage("raw.users", "silver.users", "cleanse")
        engine.record_lineage("raw.orders", "silver.orders", "cleanse")
        lineage = engine.get_lineage_for("silver.users")
        assert len(lineage) == 1
        assert lineage[0].source == "raw.users"

    def test_gdpr_compliance_fails_without_policies(self):
        engine = DataGovernanceEngine()
        engine.register_pii_column("email", PIICategory.EMAIL)
        result = engine.gdpr_compliance_check()
        assert result["compliant"] is False
        assert "email" in result["unprotected_columns"]

    def test_gdpr_compliance_passes_with_policies(self):
        engine = DataGovernanceEngine()
        engine.register_pii_column("email", PIICategory.EMAIL)
        engine.set_access_policy("email", ["data_owner"])
        result = engine.gdpr_compliance_check()
        assert result["compliant"] is True
        assert result["unprotected_columns"] == []

    def test_access_control_non_pii_column_not_masked(self):
        engine = DataGovernanceEngine()
        engine.register_pii_column("email", PIICategory.EMAIL)
        masked = engine.apply_column_masking([{"id": 1, "email": "x@y.com", "salary": 50000}])
        assert masked[0]["salary"] == 50000
        assert masked[0]["id"] == 1


# ===========================================================================
# TestMedallionPipeline
# ===========================================================================

class TestMedallionPipeline:

    def _raw_data(self, n=5):
        return [{"id": i, "value": i * 10, "label": f"item-{i}"} for i in range(1, n + 1)]

    def test_full_pipeline_run_completes(self):
        pipeline = MedallionPipeline("retail-pipeline")
        run = pipeline.run(self._raw_data())
        assert run.status == "COMPLETED"
        assert len(run.layers_completed) == 3

    def test_bronze_layer_adds_metadata(self):
        pipeline = MedallionPipeline("retail-pipeline")
        run = pipeline.run(self._raw_data(3))
        assert MedallionLayer.BRONZE.value in run.layers_completed
        assert run.row_counts[MedallionLayer.BRONZE.value] == 3

    def test_silver_layer_row_count(self):
        pipeline = MedallionPipeline("retail-pipeline")
        run = pipeline.run(self._raw_data(4))
        assert run.row_counts[MedallionLayer.SILVER.value] == 4

    def test_gold_layer_row_count(self):
        pipeline = MedallionPipeline("retail-pipeline")
        run = pipeline.run(self._raw_data(2))
        assert run.row_counts[MedallionLayer.GOLD.value] == 2

    def test_sla_check_single_run(self):
        pipeline = MedallionPipeline("sla-pipeline", sla_seconds=3600)
        pipeline.run(self._raw_data())
        sla = pipeline.check_sla()
        assert sla["sla_compliance_rate"] == 1.0
        assert sla["runs"] == 1

    def test_pipeline_history_accumulates(self):
        pipeline = MedallionPipeline("history-pipeline")
        pipeline.run(self._raw_data(2))
        pipeline.run(self._raw_data(3))
        history = pipeline.get_run_history()
        assert len(history) == 2

    def test_last_run_returns_most_recent(self):
        pipeline = MedallionPipeline("recent-pipeline")
        pipeline.run(self._raw_data(1))
        r2 = pipeline.run(self._raw_data(2))
        last = pipeline.get_last_run()
        assert last.run_id == r2.run_id
