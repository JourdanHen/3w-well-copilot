# Painel de Sala de Controle Offshore (`frontend/`)

Espaço reservado para a **Camada 4 (UI)** em **React + TypeScript + Vite + Tailwind CSS** (consumindo o backend `FastAPI` em `src/well_copilot/api/`):

* **Gráficos sincronizados a 1 Hz:** Pressões (`P-PDG`, `P-TPT`, `P-MON-CKP`), Temperaturas (`T-PDG`, `T-TPT`, `T-MON-CKP`) e Estados de Válvula (`ESTADO-DHSV`, `ABER-CKP`), com faixa destacada para fase transiente (`+100`) e falha estacionária.
* **Status de Instrumentação (*Valve-Aware*):** Indicadores claros de canal saudável, canal com `NaN` ou sensor contínuo travado (*frozen*).
* **Explicabilidade Física (`TreeSHAP`):** Barras dos *top-k* sensores que motivaram matematicamente a detecção.
* **Card do Copiloto Operacional (RAG):** Diagnóstico sintetizado, nível de severidade (`ISA-18.2`), alertas críticos de segurança (ex.: risco de projétil em hidrato ou reabertura de DHSV pressurizada) e citações clicáveis para o `SOP-0X`.
