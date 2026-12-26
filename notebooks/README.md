# Notebooks de Pesquisa e Validação (`notebooks/`)

Ordem recomendada de experimentação antes de consolidar código em `src/well_copilot/`:

1. `01_eda_3w_v2.ipynb` — Inspeção das 27 variáveis, proporção de `NaN`, distinção entre sensores contínuos e estados `ESTADO-*`, e visualização do *onset* transiente (`+100`).
2. `02_feature_engineering_and_split.ipynb` — Validação do split *anti-leakage* por poço/instância e extração de features estatísticas + derivadas + wavelets.
3. `03_ml_benchmark_and_shap.ipynb` — Comparativo `Random Forest` vs. `LightGBM` vs. `XGBoost` (F1, tempo de inferência, Lead Time precoce e atribuições `TreeSHAP`).
4. `04_rag_and_agent_eval.ipynb` — Teste dos SOPs (`knowledge_base/sops/`) com Hybrid Retrieval (BM25 + Dense) e avaliação de *groundedness* (zero alucinação).

> Os notebooks oficiais da comunidade 3W também estão disponíveis localmente em `data/raw/3w_v2/demos/` e `external/petrobras-3w/toolkit/demos/`.
