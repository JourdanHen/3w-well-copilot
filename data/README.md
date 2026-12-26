# Dados — Petrobras 3W Dataset v2.0.0

Esta pasta centraliza os dados de telemetria multivariada (`1 Hz`) do **3W Dataset v2.0.0** (licença **CC BY 4.0** — Petrobras).

## Estrutura de Subpastas

* **`raw/3w_v2/`** *(gitignored — 1,85 GB)*: Base completa oficial do 3W v2.0.0 contendo `dataset.ini`, `demos/` e os diretórios `0` a `9` com **2.228 arquivos `.parquet`** (`pyarrow` + compressão `brotli`).
* **`processed/`** *(gitignored)*: Features de janelas deslizantes e splits pré-processados gerados pelos pipelines de treino e avaliação.
* **`samples/`** *(versionado no Git)*: `dataset.ini` + 1 instância leve real (`WELL-*.parquet`) para cada classe do MVP (`0, 1, 2, 3, 8`), permitindo rodar testes automatizados (CI) e *smoke tests* do simulador de telemetria sem exigir o download imediato de 1,85 GB.

> Em uma nova máquina, execute `.\scripts\setup_3w_resources.ps1` na raiz do projeto para baixar e popular `data/raw/3w_v2/` automaticamente.

---

## Distribuição das 10 Classes no 3W v2.0.0

| Classe | Código Transiente | Evento | `WELL-*` (Reais) | `SIMULATED_*` | `DRAWN_*` | Total | Status no Projeto |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`0`** | — | Normal Operation | 594 | 0 | 0 | **594** | **Ativo (MVP)** |
| **`1`** | `101` | Abrupt Increase of BSW | 4 | 114 | 10 | **128** | **Ativo (MVP)** |
| **`2`** | `102` | Spurious Closure of DHSV | 22 | 90 | 16 | **128** | **Ativo (MVP)** |
| **`3`** | — | Severe Slugging | 32 | 74 | 0 | **106** | **Ativo (MVP)** |
| **`4`** | — | Flow Instability | 343 | 0 | 0 | **343** | Fase 2 (`configs/events_registry.yaml`) |
| **`5`** | `105` | Rapid Productivity Loss | 11 | 439 | 0 | **450** | Fase 3 (`configs/events_registry.yaml`) |
| **`6`** | `106` | Quick Restriction in PCK | 6 | 215 | 0 | **221** | Fase 2 (`configs/events_registry.yaml`) |
| **`7`** | `107` | Scaling in PCK | 36 | 0 | 10 | **46** | Fase 2 (`configs/events_registry.yaml`) |
| **`8`** | `108` | Hydrate in Production Line | 14 | 81 | 0 | **95** | **Ativo (MVP)** |
| **`9`** | `109` | Hydrate in Service Line | 57 | 150 | 0 | **207** | Fase 2 (`configs/events_registry.yaml`) |
| **Total** | — | **42 poços offshore reais** | **1.119** | **1.089** | **20** | **2.228** | — |

---

## Regras Obrigatórias de Engenharia de Dados neste Projeto

1. **Zero Data Leakage Intra-Evento/Poço:** Nunca dividir janelas deslizantes de um mesmo arquivo `.parquet` entre treino e validação/teste. O split deve ser agrupado por instância e ID do poço (`WELL-000XX`).
2. **Atenção ao *Sim-to-Real* (especialmente Classe 1 e Classe 8):** Como a Classe 1 possui apenas `4` instâncias reais, o treino deve combinar instâncias `SIMULATED_*` com poços reais de treino, reportando métricas separadamente no conjunto de teste **100% Real (`WELL-*`)** e no conjunto **Misto**.
3. **Limpeza *Valve-Aware*:** As 9 colunas `ESTADO-*` assumem valores discretos `{0, 0.5, 1}` e permanecem constantes em operação normal — nunca aplicar filtro de variância zero (*frozen sensor*) sobre elas.
4. **Tipos Nativos do Parquet:** Todas as 27 variáveis são `Float64`, os rótulos (`class`, `state`) são `Int64` nullable (suportam `<NA>`), e o índice é o `timestamp` a `1 Hz`.
