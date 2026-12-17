# Phase7 — backtest da margem de previsão

Uma pergunta, um resultado, uma figura principal:

> **A margem empírica protege a viabilidade dos planos contra a demanda que realmente ocorreu? E uma margem por estado faz isso movendo menos capacidade do que a margem única?**

Hoje o artigo verifica os planos sem margem contra o próprio limite com margem. Esta fase faz o teste independente: em cada ano passado, o planejador só vê os dados disponíveis até aquele momento, monta os planos e eles são conferidos contra o consumo observado nos 12 meses seguintes.

## Como rodar

Extraia a pasta `phase7/` na raiz do projeto, ao lado de `phase6/` e do `config.yaml`. Use o mesmo ambiente da phase6 (ela reutiliza o `core.py` e o `optimizers.py` da phase6: mesmo solver, tolerâncias e 120 preferências).

```bash
python phase7/test_phase7.py
python phase7/run_phase7.py --config config.yaml --smoke      # teste rápido, opcional
python phase7/run_phase7.py --config config.yaml --workers 4
```

**Ao terminar, devolva o `summary.txt`** (está em `<output_root>/phase7/`; o conteúdo também é impresso no terminal). Se eu precisar de mais detalhes, peço o `phase7_results.zip`, que fica na mesma pasta.

Se for interrompido, rode de novo com `--resume`: cada origem tem checkpoint com SHA-256.

## O que é lido (nada é modificado)

| Entrada | Caminho padrão | Para quê |
|---|---|---|
| Perfil corrigido, configurações | `<output_root>/phase5/processed/profile_used.csv`, `run_manifest.json` | utilidades, β, PUE, utilização, teto estadual, mínimos regionais |
| Margem de referência | `<output_root>/phase5/processed/forecast_selection.json` | conferir que a margem 0,0870 é reproduzida |
| Consumo mensal EPE | `<output_root>/phase3/processed/epe_monthly_consumption.csv` | previsões, erros e consumo realizado |
| Soluções convexas da phase6 | `<output_root>/phase6/tables/convex_solutions.csv` (opcional) | conferir que os planos de hoje são idênticos aos da phase6 |

Caminhos diferentes: `--phase5`, `--monthly`, `--phase6`, `--output`.

## Desenho

- **Origens:** agosto de cada ano, de 2008 até o último ano com 12 meses seguintes observados (agosto de 2025). Agosto é o mês em que termina a série usada no artigo.
- **Em cada origem, usando só os dados até ela:** previsão anual por persistência sazonal (a soma dos últimos 12 meses), erros relativos dos 12 meses anteriores e margem.
- **Regras de margem:** sem margem; margem única (regra do artigo: percentil 90, limitada a 5–30%); margem por estado (mesma regra aplicada aos erros de cada estado). Há também uma varredura do quantil (0,5 a 1,0), sem piso de 5%, para desenhar as curvas.
- **Planos:** as 120 preferências convexas de seis objetivos da phase6, para 250, 500 e 1000 MW.
- **Teste:** um plano é inviável se algum estado recebe mais do que β·E_real/(8760·η·PUE), onde E_real é o consumo dos 12 meses seguintes à origem.
- **Custo da margem:** capacidade movida em relação ao plano sem margem, com a mesma preferência (metade da distância L1, como no artigo), e o aumento no custo ponderado do próprio planejador.
- **Robustez:** janela de erros de 36 meses, só para as regras do artigo.

Só os limites energéticos mudam entre as origens. Utilidades, pesos e demais parâmetros ficam nos valores de referência, de modo que as diferenças isolam a regra da margem. Os intervalos de 95% reamostram origens inteiras (bootstrap por origem), porque os 120 planos de uma mesma origem compartilham os mesmos limites.

## Conferências automáticas

O programa para com erro se:
- a margem única recalculada na última origem diferir de `forecast_selection.json` (deve dar 0,08701475…);
- a previsão recalculada diferir de `forecast_energy_mwh` do perfil.

Se a phase6 estiver disponível, ele também compara os planos de hoje com a margem única aos planos convexos `reference/6_core` da phase6 e registra a diferença máxima em `checks.json`.

Combinações sem solução viável (por exemplo, uma margem alta que deixa menos MW do que a meta) são registradas como `infeasible_bounds`. Nenhum limite é relaxado.

## Saídas

| Arquivo | Conteúdo |
|---|---|
| `summary.txt` | **o que devolver**: conferências, taxas de inviabilidade com IC, capacidade movida, origens, estados e margens de hoje |
| `figures/fig_margin_backtest.pdf/png` | figura principal: (a) proteção × redistribuição a 1000 MW; (b) inviabilidade por origem |
| `figures/fig_margin_backtest_all_scenarios.pdf/png` | as curvas de (a) para os três cenários (material suplementar) |
| `figures.tex` | legendas em inglês, prontas para o LaTeX |
| `tables/backtest_summary.csv` | uma linha por janela × cenário × regra × quantil |
| `tables/backtest_by_origin.csv`, `tables/backtest_state_frequency.csv` | detalhamento por origem e por estado |
| `tables/present_day_margins.csv`, `present_day_state_shift.csv`, `present_day_cross_feasibility.csv` | margens por estado hoje e o que muda nos planos atuais |
| `tables/backtest_plans.csv` | todos os planos, em formato compacto |

## Limites da interpretação

O backtest avalia a regra de margem sob persistência sazonal, o modelo selecionado. Ele não avalia rede elétrica, transmissão nem conexão local. "Inviável" significa exceder o orçamento energético regional definido no artigo com a demanda realizada, não uma falha física de suprimento.
