# Artefatos de Modelos (`models/`)

Esta pasta armazena os artefatos gerados pelo pipeline de treinamento da **Camada 2** (binários pesados são ignorados pelo `.gitignore`, mantendo apenas manifestos JSON leves de métricas e configuração):

* `lgbm_detector_mvp.joblib` — Classificador supervisionado treinado nas classes ativas de `configs/events_registry.yaml`.
* `feature_pipeline.joblib` — Transformadores causais de pré-processamento e *scaling*.
* `metrics_report.json` — Relatório versionável com `Macro-F1`, matriz de confusão *Sim-to-Real*, `Lead Time` de detecção precoce no transiente (`classe + 100`) e métricas `SoftED`.
