# Copiloto de Diagnóstico de Anomalias em Poços Offshore (3W Dataset)

Proposta de projeto de engenharia ponta a ponta que une **detecção matemática de anomalias em séries temporais** (Machine Learning clássico) com um **Agente de IA + RAG** para apoio à decisão em sala de controle de poços de petróleo offshore.

---

## 1. O Problema que o Sistema Resolve
Na operação de poços de petróleo, sensores de fundo e de superfície (pressão, temperatura, vazão) geram dados ruidosos continuamente a uma taxa de 1 Hz. Quando ocorre um evento indesejável — como **formação de hidrato**, **golfada severa (*severe slugging*)** ou **aumento súbito de BSW (água)** —, um simples alerta vermelho na tela não basta: o operador precisa validar se não é apenas um sensor travado (*frozen sensor*), entender a gravidade da degradação e consultar procedimentos operacionais sob pressão.

Em vez de entregar apenas um modelo de Machine Learning isolado em um notebook, este projeto constrói um **sistema de engenharia completo**: o modelo matemático detecta o desvio nos sensores com rigor estatístico (sem alucinar números), e o Agente de IA traduz o alerta bruto em um diagnóstico operacional estruturado e acionável.

---

## 2. Arquitetura do Projeto (4 Camadas)

| Camada | O que faz | Diferencial de Engenharia |
| :--- | :--- | :--- |
| **1. Simulador de Telemetria (Replay)** | Lê arquivos `.parquet` reais do 3W Dataset e injeta os dados em janelas deslizantes, simulando um poço operando em tempo real. | Transforma um dataset estático em um fluxo realista de engenharia de dados. |
| **2. Motor de Detecção (ML Clássico)** | Extrai *features* estatísticas das janelas (média, inclinação, variância, taxa de variação) e usa um modelo supervisionado (ex.: **LightGBM** ou **XGBoost**) para classificar o estado do poço e calcular o nível de confiança. | Garante rigor matemático e permite comparar métricas (F1-Score, tempo de detecção) com artigos acadêmicos do 3W. |
| **3. Agente de IA + RAG (Triagem e Diagnóstico)** | Acionado apenas quando o motor de ML detecta uma anomalia. O agente analisa o contexto recente dos sensores, consulta uma base técnica de procedimentos operacionais (via **RAG**) e gera um laudo estruturado. | Mostra uso maduro de IA Agêntica: o LLM raciocina sobre o evento detectado e fundamenta a recomendação em normas técnicas. |
| **4. Painel de Sala de Controle (UI)** | Interface web (ex.: **FastAPI + React** ou **Streamlit**) exibindo as curvas dos sensores em tempo real, o marcador exato da anomalia e o card de diagnóstico do copiloto com ações recomendadas. | Torna o projeto imediatamente demonstrável em vídeo/GIF no `README.md` do GitHub. |

---

## 3. Escopo Enxuto para o MVP
O 3W Dataset cataloga diversas classes de eventos indesejáveis. Para entregar um projeto sólido, bem testado e com escopo controlado, o MVP focará na operação normal (Classe 0) mais **4 eventos bem distintos**:

1. **Aumento Súbito de BSW** (*Abrupt Increase of BSW*) — entrada repentina de água no poço.
2. **Fechamento Espúrio de DHSV** (*Spurious Closure of DHSV*) — fechamento indevido da válvula de segurança de subsuperfície.
3. **Golfada Severa** (*Severe Slugging*) — oscilações críticas de pressão e vazão na linha.
4. **Hidrato na Linha de Produção** (*Hydrate in Production Line*) — obstrução progressiva na linha de produção.

---

## 4. O que o Agente de IA Entrega na Prática
Quando o detector dispara um alerta, o Agente executa um fluxo com ferramentas (*tool calling*) e devolve um objeto estruturado contendo:

* **Validação de integridade:** checa se há dados congelados ou ausentes (*frozen sensor* / *missing values*) antes de confirmar o alarme.
* **Diagnóstico resumido:** qual evento está ocorrendo e quais variáveis (`P-PDG`, `P-TPT`, `T-TPT`, etc.) sustentam essa hipótese.
* **Nível de criticidade:** Baixo, Médio ou Crítico, com base na taxa de degradação e na persistência do desvio.
* **Plano de ação fundamentado:** passos imediatos recomendados para o operador, citando o trecho exato do procedimento operacional recuperado via RAG.

---

## 5. Repositório Oficial e Recursos do Projeto 3W

O projeto se apoia diretamente no ecossistema aberto mantido pela **Petrobras** no GitHub:

* **Repositório Principal (Dataset + Toolkit):** [github.com/petrobras/3W](https://github.com/petrobras/3W)
* **Estrutura do 3W Dataset (Parquet / Variáveis):** [3W_DATASET_STRUCTURE.md](https://github.com/petrobras/3W/blob/main/3W_DATASET_STRUCTURE.md)
* **Estrutura do 3W Toolkit (Pacote Python):** [3W_TOOLKIT_STRUCTURE.md](https://github.com/petrobras/3W/blob/main/3W_TOOLKIT_STRUCTURE.md)
* **Catálogo Oficial de Citações (+216 trabalhos acadêmicos):** [LISTS_OF_CITATIONS.md](https://github.com/petrobras/3W/blob/main/LISTS_OF_CITATIONS.md)

---

## 6. Referências Acadêmicas de Maior Relevância

Estes trabalhos fornecem a base teórica, os critérios de avaliação (métricas de detecção precoce) e os benchmarks para validar nossa implementação:

### Base Fundacional do Dataset
1. **Vargas, R. E. V., Munaro, C. J., Ciarelli, P. M., et al. (2019).** *A realistic and public dataset with rare undesirable real events in oil wells.* Journal of Petroleum Science and Engineering, 181, 106223.
   * **Por que ler:** É o artigo fundador do 3W. Explica a física básica dos eventos, a estrutura das séries temporais (real, simulada e desenhada à mão) e os desafios de dados industriais (ruído, valores ausentes e sensores travados).
2. **Vargas, R. E. V., et al. (2025).** *3W Dataset 2.0.0: a realistic and public dataset with rare undesirable real events in oil wells.* arXiv:2507.01048.
   * **Link:** [arxiv.org/abs/2507.01048](https://arxiv.org/abs/2507.01048)
   * **Por que ler:** Documenta a versão moderna (v2.0.0) do dataset, incluindo a expansão para 27 variáveis, novos rótulos de estado (*state labels*) e a organização atual em arquivos Parquet.

### Benchmarks de Detecção e Classificação (Motor de ML)
3. **Marins, M. A., Barros, B. D., Santos, I. H., et al. (2020/2021).** *Fault detection and classification in oil wells and production/service lines using random forest.* Journal of Petroleum Science and Engineering.
   * **DOI:** [10.1016/j.petrol.2020.107879](https://doi.org/10.1016/j.petrol.2020.107879)
   * **Por que ler:** Trabalho de referência (COPPE/UFRJ + Petrobras) que mostra como extrair *features* de janelas deslizantes com Random Forest e avaliar não apenas acurácia/F1, mas o **tempo de detecção** durante o período transitório da falha.
4. **Abrego & Papa, J. (2026).** *Comparative Analysis of Classical Machine Learning and Deep Learning Models for Multi-Class Anomaly Detection in Petroleum Wells Using the 3W Dataset.* SPE Latin American and Caribbean Petroleum Engineering Conference.
   * **DOI:** [10.2118/231671-MS](https://doi.org/10.2118/231671-MS)
   * **Por que ler:** Excelente referência atual para justificar a escolha de modelos clássicos (como LightGBM/XGBoost) frente a redes profundas em termos de custo computacional e desempenho multiclasse.
5. **Vargas, R. E. V., & Lima, C. B. C. (2026).** *The 3W Project and Its Approach to Unlock Data-Driven Solutions for Oil Wells Monitoring.* SPE Latin American and Caribbean Petroleum Engineering Conference.
   * **DOI:** [10.2118/231655-MS](https://doi.org/10.2118/231655-MS)
   * **Por que ler:** Apresenta a visão consolidada do Projeto 3W e as boas práticas recomendadas pela própria Petrobras para desenvolver soluções reprodutíveis com o 3W Toolkit.

### Ponte para IA Agêntica e RAG
6. **Ramasamy & Giri, A. (2025).** *RareDetect: A Deep Federated Learning Framework for Multi-task Learning with RAG-Enhanced Conversational Interface for Low-Frequency Event Detection in Oil Extraction Industry.* IEEE International Conference on Electronics, Computing and Communication Technologies.
   * **Por que ler:** Conecta diretamente a detecção de eventos raros na indústria de petróleo com interfaces conversacionais baseadas em **RAG**, validando a arquitetura híbrida (Detector + Agente de IA) proposta neste projeto.