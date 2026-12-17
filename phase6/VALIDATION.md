# Validação antes da entrega

## Correção da cota regional — 19 de novembro de 2026

O defeito foi reproduzido em 14 amostras iniciais distribuídas por 12 execuções, todas em 1000 MW e β=2,5%, considerando as duas definições de carbono. O cenário continuava viável; o inicializador não redistribuía integralmente certas cotas após aplicar os limites estaduais.

- Todas as 47.040 amostras iniciais previstas para as 420 novas execuções foram verificadas. As 47.026 amostras que já funcionavam permaneceram exatamente iguais; as 14 restantes passaram a satisfazer as restrições.
- Os 168 baselines das sete condições adicionais permaneceram exatamente iguais.
- As 12 execuções anteriormente bloqueadas foram concluídas com população 120 e 180 gerações. Todas as soluções retornadas passaram na validação de viabilidade.
- Dois casos completos que já funcionavam foram executados antes e depois da correção. As alocações e os vetores de objetivos coincidiram exatamente, incluindo um caso com avisos SBX.
- A atualização de uma saída anterior e sua retomada preservaram conteúdo e timestamps de 204 arquivos de checkpoint. A geração final de gráficos, tabelas e ZIP foi concluída.
- Dez testes numéricos e de regressão passaram, incluindo cota regional com estado saturado, recusa de cota inviável e recusa de migração com parâmetros diferentes.

A investigação do aviso SBX em um caso reproduzido encontrou excessos dos limites da ordem de 10^-14 MW e descendentes finitos. A correção agrega apenas esse aviso específico em um contador; não altera o operador. A validação das soluções permanece obrigatória.

Os testes acima validam a correção e sua compatibilidade. Eles não representam uma nova execução completa das 420 buscas; os checkpoints compatíveis continuam sendo aproveitados na máquina do autor.

## Validação da versão inicial

O pacote foi verificado com os resultados completos recebidos da phase5. Esta validação não substitui as 420 novas execuções de produção que o comando principal fará no seu computador.

| Verificação | Resultado |
|---|---|
| Auditoria das entradas | 27 UFs, 13.812 soluções, 300 grupos formulação/cenário/seed. Objetivos, índice fixo e restrições recalculados e conferidos. |
| Testes numéricos | Sete testes passaram: ótimo quadrático conhecido, índice analítico, ótimo linear, cobertura fraca/estrita, hipervolume contra união booleana independente, pesos reproduzíveis e detecção de checkpoint alterado. |
| Equivalência do NSGA-II | Comparação com a implementação anterior, no mesmo ambiente, para seis objetivos, 500 MW, seed 42, população 40 e oito gerações: as 22 alocações coincidiram dentro de 10^-10 MW e os objetivos dentro de 10^-12. |
| Comparação convexa completa | 4.320 escalarizações e 24 ótimos do índice resolvidos; verificações de status, viabilidade, estacionariedade e diferença primal-dual passaram. |
| Reprodução dos indicadores | Os 15 hipervolumes agrupados anteriores foram reproduzidos com os mesmos 30.000 pontos de integração. Métricas por seed foram calculadas para as 300 execuções arquivadas. |
| Pipeline com orçamento reduzido | Oito condições, três cenários e duas seeds; 42 novas execuções NSGA-II. Geração de CSV, JSON, sete figuras PDF/PNG, tabela LaTeX e ZIP de retorno concluída. |
| Um teste com orçamento de produção | Perfil de 2023, 1000 MW, seed 42, seis objetivos, população 120 e 180 gerações: 56 soluções retornadas, todas aprovadas na verificação de viabilidade. |
| Retomada | Execução reduzida retomada com outro número de processos; conteúdo e timestamps dos checkpoints permaneceram inalterados. |
| Preservação | SHA-256 dos 11 arquivos de entrada da phase5 conferidos antes e depois; nenhum foi modificado. |
| Dados adicionais | Extração da população a partir do XLSX oficial incluído; soma das UFs conferida com o Brasil nos dois anos. |
| Apresentação | Sete gráficos inspecionados; sem heatmaps. Testes reduzidos possuem aviso visível. ZIPs de saída tiveram integridade verificada. |

Ambiente de validação: Python 3.12; NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, pymoo 0.6.1.5, OSQP 1.1.3, Matplotlib 3.10.8, PyYAML 6.0.3 e openpyxl 3.1.5. O programa registra as versões do ambiente local e suas diferenças em relação à execução arquivada.

Os resultados do teste reduzido não estão incluídos como evidência científica no pacote de execução. O modo principal usa as 20 seeds e o orçamento completo do manifesto original.
