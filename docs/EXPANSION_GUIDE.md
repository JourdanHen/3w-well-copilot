# Guia Prático de Expansão Plug-and-Play (Classes `4, 5, 6, 7, 9`)

O **3W Well Copilot** foi arquitetado desde o Marco `M0` para evoluir das **5 classes do MVP (`0, 1, 2, 3, 8`)** para **todas as 10 classes (`0..9` + transientes `101..109`)** do **Petrobras 3W Dataset v2.0.0** apenas por configuração declarativa e adição de SOPs — **zero refatoração estrutural em `replay/`, `detection/`, `agent/` ou `api/`**.

---

## 1. Roteiro Recomendado de Expansão em Duas Fases

| Fase | Classes Adicionadas | Eventos Indesejáveis (3W v2.0.0) | Sensores Primários |
| :---: | :---: | :--- | :--- |
| **Fase 2 (*Flow Assurance*)** | `4, 6, 7, 9` | **4:** Instabilidade de Escoamento<br>**6 / 106:** Restrição Rápida no PCK<br>**7 / 107:** Incrustação no PCK<br>**9 / 109:** Hidrato na Linha de Serviço (*Gas Lift*) | `P-TPT`, `P-MON-CKP`, `P-JUS-CKP`, `ABER-CKP`, `P-ANULAR`, `P-MON-CKGL`, `P-JUS-CKGL`, `QGL`, `QBS` |
| **Fase 3 (Cobertura Total 3W)** | `5` | **5 / 105:** Perda Rápida de Produtividade + recalibração final do limiar `open_world_max_entropy` para `10` classes ($\ln(10) \approx 2,3026 \rightarrow H_{\max} \approx 1,85$) | `P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP` |

---

## 2. Passo a Passo Operacional (3 Passos, Zero Código Alterado)

### Passo 1 — Habilitar a(s) Classe(s) em `configs/events_registry.yaml`

Altere apenas `enabled: false` para `enabled: true` no bloco da classe desejada em [`configs/events_registry.yaml`](../configs/events_registry.yaml):

```yaml
  6:
    key: QUICK_RESTRICTION_IN_PCK
    name_en: "Quick Restriction in PCK"
    name_pt: "Restrição Rápida no Choke de Produção (PCK)"
    enabled: true   # <-- antes: false
```

> **Nota sobre a Guarda Open-World:** ao subir de `5` classes ($\ln 5 \approx 1,61$) para `9` ou `10` classes ($\ln 10 \approx 2,30$), ajuste `alarm_gate.open_world_max_entropy` em `configs/events_registry.yaml` proporcionalmente (ex.: de `1.35` para `1.75` na Fase 2 e `1.85` na Fase 3).

### Passo 2 — Adicionar o Procedimento Operacional (`SOP-0X-*.md`) em `knowledge_base/sops/`

Copie o modelo oficial [`knowledge_base/sops/_TEMPLATE-SOP-Nova-Classe.md`](../knowledge_base/sops/_TEMPLATE-SOP-Nova-Classe.md) para o nome listado em `sop_file` (ex.: `SOP-06-Restricao-Rapida-PCK.md`), preenchendo:
- Frontmatter YAML (`doc_id: SOP-06`, `event_class: 6`, `transient_class: 106`, `event_key`, `primary_tags`).
- Seções `## 1. Assinatura Física`, `## 2. Critérios de Severidade` e `## 3. Ações Operacionais Recomendadas` com cláusulas numeradas (`- **3.1 [SOP-06 §3.1]** ...`).

O `HybridSOPIndex` (`BM25 + Dense RRF`) e o `verify_diagnosis_compliance` indexam e auditam automaticamente o novo documento na inicialização.

### Passo 3 — Re-treinar o Detector Multiclasse e Atualizar `models/metrics_report.json`

Com a base completa em `data/raw/3w_v2/`, execute:

```powershell
.\.venv\Scripts\python.exe scripts\train_detector.py --rebuild-cache
.\.venv\Scripts\pytest.exe tests -v
```

- `WellAnomalyClassifier` remapeia dinamicamente qualquer subconjunto de códigos `[0..9]` para índices `0..K-1` internamente e restaura os códigos originais do 3W na saída e no `TreeSHAP`.
- A API `FastAPI` (`/api/health`, `/api/scenarios`, `/api/sops/{doc_id}`, `/api/stream`) expõe automaticamente as novas classes habilitadas.
