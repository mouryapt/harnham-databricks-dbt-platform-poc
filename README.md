# harnham-databricks-dbt-platform-poc

A production-patterns POC demonstrating Databricks lakehouse engineering and dbt modelling
practices for the Harnham Databricks Data Engineer contract role.

## What It Demonstrates

- **Medallion Architecture**: Bronze / Silver / Gold pipeline orchestration via `MedallionPipeline`
- **dbt Model Registry**: Register models by layer (Bronze/Silver/Gold), track upstream lineage,
  record test results, and manage incremental strategies via `DbtModelRegistry`
- **Databricks Cluster Management**: Full cluster lifecycle (create, start, stop), autoscaling
  policy application, and health checking via `DatabricksCluster`
- **Delta Table Operations**: Append, merge/upsert, schema evolution, and compaction via `DeltaTable`
- **Data Quality Monitoring**: Null checks, range checks, uniqueness, and referential integrity
  rules with threshold-based pass/fail scoring via `DataQualityMonitor`
- **Data Governance & GDPR**: PII column registration, column-level masking, data lineage
  tracking, and GDPR compliance checks via `DataGovernanceEngine`

## Running Tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

## Tech Stack

Python, pytest, Databricks lakehouse patterns, dbt medallion modelling,
data governance, PII masking, GDPR compliance automation
