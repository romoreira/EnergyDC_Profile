# Correção da consistência numérica

Este pacote corrige a origem das divergências. Os resultados antigos permanecem intactos. Os novos resultados são gravados em uma pasta com sufixo `_reconciled`.

## Causas verificadas

1. **0.000 e 0.375 pertencem a comparações distintas.** `original_phase3` é um NSGA-II de OITO objetivos, inicialmente executado com previsão LSTM, sem inicialização pelos baselines e sem a margem inferior adotada posteriormente. Seus candidatos foram reavaliados e filtrados pelas restrições robustas. `4_original` é a ablação de QUATRO objetivos, reexecutada com a previsão selecionada, margem robusta e inicialização pelos baselines. O número de objetivos e o protocolo diferem. A referência de oito objetivos não pode ser denominada “original four-objective”.
2. **O ganho 11.4x não mede seis contra quatro objetivos.** Era a razão de estimativas para duas configurações de oito objetivos. Além disso, seu denominador/numerador foram produzidos por um estimador que podia descartar pontos. Esse ganho deve sair do abstract, introdução e discussão até nova avaliação.
3. **O hypervolume descartava pontos.** A função selecionava no máximo 500 pontos da fronteira. Em 500 MW a fronteira do método melhorado tinha 551 pontos; a redução podia excluir alternativas responsáveis por cobrir baselines. A correção usa toda a fronteira e as mesmas 30.000 amostras para cada conjunto. O erro padrão numérico acompanha as estimativas; diferenças pequenas não autorizam afirmar uma ordenação confiável.
4. **Mapa, heatmap e Pareto plot misturavam experimentos.** O mapa usa `nsga2/state_priority_by_scenario.csv` da formulação antiga de quatro objetivos, com demanda observada. O heatmap e o scatter vieram de `phase3/figures`, da configuração de oito objetivos. Nenhum demonstra a alocação do modelo final de seis objetivos. SC/SC/SP não pode ser atribuído ao modelo final com esses arquivos. O novo gerador usa exclusivamente `6_core`, a mesma seleção de soluções e a mesma tabela para mapa e heatmap.
5. **O melhor índice não é sempre o de quatro objetivos.** No arquivo arquivado, cinco objetivos vencem em 250 MW (0.5539492770802789); quatro vencem em 500 MW (0.5533314565907629) e 1000 MW (0.5548886481939416). A nova tabela é produzida diretamente dos resultados reexecutados.
6. **O carbono exige reprocessamento.** `ingest_seeg` filtrava apenas a presença de “co2e”. O inventário da planilha confirma GWP-AR4, GWP-AR5, GWP-AR6, GTP-AR4 e GTP-AR5. Esses totais foram somados sob o nome `emissions_co2e_ar5_total`. O filtro agora aceita exclusivamente `CO2e (t) GWP-AR5`. A unidade é t CO2e; a razão é t CO2e/MWh. Os valores numéricos antigos de carbono não podem ser corrigidos por uma divisão constante.
7. **Capacidade renovável:** a unidade é MW (o leitor converte kW por 1000). O filtro de situação admitia “outorga”; foi restringido a operação para corresponder à definição do manuscrito. A seleção de fontes renováveis permanece a mesma do código original.
8. **Temporalidade e índice:** o perfil arquivado usa emissões e consumo de 2020 para a razão carbono/consumo. Readiness é a média de sete componentes, não dos cinco exibidos na figura antiga. A média do índice de um conjunto não é a média dos melhores índices por semente.

## Executar a correção

Extraia este ZIP e execute, indicando o config.yaml do seu projeto:

```bash
python numerical_consistency_fix/reconcile.py --config /caminho/do/projeto/config.yaml
```

O programa reutiliza as previsões mensais já validadas, relê SEEG e ANEEL, reconstrói o perfil e reexecuta as cinco formulações, três cenários e 20 sementes. Não retreina a LSTM. Usa as dependências do projeto: numpy, pandas, scipy, scikit-learn, matplotlib, openpyxl, pyyaml e pymoo. Não instala nada automaticamente.

O mapa requer o GeoJSON já armazenado pelo projeto. Também é possível informar `--geojson /caminho/estados.geojson`. Não há download automático. Sem essa geometria, o heatmap e sua tabela são produzidos, e a ausência do mapa fica registrada em `paper_results/provenance.json`.

O resultado para revisão é `SUSTAINABILITY_TRACE_BRAZIL_RESULTS_reconciled/reconciled_paper_results.zip`. Os caminhos internos antigos são mantidos por compatibilidade; a apresentação científica usa uma única ablação com seis objetivos como configuração principal.

## Para executar a correção aqui

Em vez de reexecutar o otimizador localmente, empacote os insumos:

```bash
python numerical_consistency_fix/reconcile.py --config /caminho/do/projeto/config.yaml --collect-only
```

Envie `numeric_repair_inputs.zip`. Ele inclui a planilha SEEG, o registro ANEEL, os dados já processados das outras fontes e a previsão selecionada. Esses insumos completos não estavam nos ZIPs enviados anteriormente.

## Verificação realizada

`python numerical_consistency_fix/test_repairs.py` verifica seleção exclusiva GWP-AR5, soma correta de uma planilha de teste, exclusão de usinas fora de operação, uso de todos os pontos de uma fronteira com mais de 500 soluções e consistência entre cobertura e hypervolume. Os dados sintéticos são somente testes de software, nunca resultados do artigo.

Os CSVs em `audit/` explicam os resultados arquivados; não substituem a reexecução depois da correção do carbono. A comparação de hypervolume recuperada da união com os baselines é uma estimativa histórica reconstruída, não um novo experimento com dados corrigidos.
