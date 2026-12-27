# Frontend — Sala de Controle Offshore (`3W Well Copilot`)

Interface operacional em **React 19 + TypeScript + Vite + Tailwind CSS v4** (paleta escura marítima pessoal, sem cores corporativas de terceiros).

## Executar em modo desenvolvimento (2 terminais)

1. **API FastAPI (`http://127.0.0.1:8000`):**
   ```powershell
   .\.venv\Scripts\uvicorn.exe well_copilot.api.app:app --reload --port 8000
   ```
2. **Vite Dev Server (`http://127.0.0.1:5173`, com proxy `/api`):**
   ```powershell
   npm --prefix frontend run dev
   ```

## Executar em porta única (produção local — `http://127.0.0.1:8000`)

```powershell
npm --prefix frontend run build
.\.venv\Scripts\uvicorn.exe well_copilot.api.app:app --port 8000
```
