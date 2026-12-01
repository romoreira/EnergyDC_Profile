# Phase6 — avaliação complementar do planejamento regional

Este pacote implementa as cinco avaliações combinadas e **preserva a phase5**. Reutiliza os dados processados, a previsão selecionada, os oito baselines por cenário e as 300 execuções anteriores. Acrescenta 420 execuções NSGA-II e comparadores convexos. Não precisa reler o XLSX grande do SEEG, treinar a LSTM ou usar GPU.

## Correção da cota regional e retomada

Esta versão corrige `Archived repair failed a regional quota`. O inicializador anterior limitava uma parcela pelo teto estadual sem garantir a redistribuição completa da cota dentro da região. Em algumas amostras isso deixava a região abaixo do mínimo, embora o cenário fosse viável.

O procedimento original permanece intacto quando funciona. Somente nas amostras que antes abortavam, uma redistribuição com limites satisfaz primeiro as cotas regionais e depois distribui o orçamento restante. Os mesmos pesos aleatórios são usados, sem novos sorteios. Nenhum limite foi relaxado.

Substitua os arquivos da pasta `phase6/` por esta versão e mantenha a pasta de resultados. Na raiz do projeto:

```bash
python phase6/test_phase6.py
python phase6/run_phase6.py --config config.yaml --workers 4 --resume
```

A retomada reconhece exclusivamente a versão anterior distribuída e esta correção, conferindo hashes de código, dados, configurações e bibliotecas. Preserva os checkpoints compatíveis, guarda o manifesto anterior e registra a atualização em `resume_migration.json`. Não é necessário apagar resultados, editar o manifesto ou atualizar dependências. Se o código ou o ambiente tiver sido alterado de outra forma, a retomada continua bloqueada para evitar misturar experimentos.

O aviso específico `divide by zero encountered in power` do SBX é contado por execução, sem alterar a aritmética do crossover ou os sorteios. Os demais avisos continuam com seu tratamento habitual. As soluções retornadas precisam passar pelas verificações de valores finitos e viabilidade.

`tables/run_diagnostics.csv` registra `regional_repair_count` e `sbx_divide_warning_count` nas execuções novas. Os campos ficam ausentes ou vazios nos resultados anteriores, pois esses contadores não eram coletados; não são preenchidos artificialmente com zero.

## Executar

Extraia a pasta `phase6/` na raiz do seu projeto, ao lado do `config.yaml`. Use o ambiente Python da phase5; Python 3.10 ou superior. As versões existentes que satisfazem os requisitos não precisam ser atualizadas.

```bash
python -m pip install -r phase6/requirements.txt
python phase6/test_phase6.py
python phase6/run_phase6.py --config config.yaml --workers 4
```

O programa lê `<output_root>/phase5/` e grava em `<output_root>/phase6/`. O `output_root` vem do `config.yaml`; os parâmetros científicos vêm do manifesto da phase5. Caminhos relativos no YAML são resolvidos a partir da pasta do próprio YAML.

**Ao terminar, devolva `phase6_results.zip`, dentro da pasta de resultados da phase6.** Ele inclui soluções, métricas, tabelas, gráficos PDF/PNG e informações de auditoria. Não precisa escolher imagens manualmente.

Também é possível indicar diretamente a pasta dos resultados anteriores:

```bash
python phase6/run_phase6.py --phase5 /mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS/phase5 --workers 4
```

`--phase5` recebe uma pasta, não um ZIP. Se tiver somente `phase5_results.zip`, extraia-o e indique a pasta que contém `run_manifest.json`, `processed/` e `tables/`. Não é necessário ter os scripts antigos no caminho de importação: o pacote é independente deles.

Depois da instalação das dependências, a execução é offline. Os dados adicionais de população já estão incluídos.

## Interromper e retomar

```bash
python phase6/run_phase6.py --config config.yaml --workers 4 --resume
```

Cada combinação condição/cenário/seed e cada comparação convexa possui checkpoint com SHA-256. Trabalhos concluídos são reutilizados. Dados, código, versões das bibliotecas e parâmetros precisam corresponder ao manifesto. Mudanças exigem outra pasta com `--output`.

É permitido mudar o número de processos ou continuar uma análise parcial usando `--resume`. Um processo é o padrão; quatro reduzem o tempo em máquinas com núcleos disponíveis. O tempo de cada nova execução fica registrado; o programa não inventa tempos para as execuções antigas.

## Modos auxiliares

Teste completo do pipeline com orçamento reduzido:

```bash
python phase6/run_phase6.py --config config.yaml --smoke --workers 2
```

Esse modo usa duas seeds, população 40, oito gerações e 12 pesos convexos. Grava em `phase6_smoke/` e marca as figuras como **teste, não publicação**. Os resultados antigos reutilizados continuam sendo os originais; essa combinação serve somente à validação do pipeline.

Auditar entradas e construir os perfis sem otimizar:

```bash
python phase6/run_phase6.py --config config.yaml --prepare-only
python phase6/run_phase6.py --config config.yaml --workers 4 --resume
```

Analisar as 300 execuções existentes e resolver os comparadores convexos antes de executar os novos NSGA-II:

```bash
python phase6/run_phase6.py --config config.yaml --analysis-only
python phase6/run_phase6.py --config config.yaml --workers 4 --resume
```

O primeiro comando identifica como parciais as avaliações que ainda não possuem novos resultados NSGA-II. Para regenerar apenas as figuras e o ZIP a partir das tabelas existentes:

```bash
python phase6/run_phase6.py --config config.yaml --figures-only
```

## Desenho experimental

A referência recebida usa 250, 500 e 1000 MW, 20 seeds, população 120, 180 gerações, PUE 1,3, utilização 0,7, teto estadual de 30% e mínimo de 5% por macrorregião. Esses valores são herdados do manifesto. A formulação principal de seis objetivos é usada nas novas condições; as cinco formulações anteriores permanecem na comparação de referência.

| Avaliação | Execução |
|---|---|
| Qualidade por seed | Recalcula hipervolume e cobertura para as 300 execuções anteriores e para todas as novas. |
| Comparador convexo | 120 pesos positivos por formulação/cenário: 4.320 escalarizações e 24 ótimos do índice fixo. |
| Margem empírica | Reutiliza a margem 0,08701475035998259; acrescenta 60 execuções com margem zero e a mesma previsão. |
| β × carbono | β de 2,5%, 5% e 10%, cruzado com emissões totais e energéticas. Cinco combinações novas: 300 execuções. |
| Perfil atualizado | 60 execuções com indicadores históricos de 2023, mantendo previsão e snapshots de infraestrutura. |

**Total: 300 execuções reaproveitadas e 420 novas.** O desenho avalia explicitamente a interação β×carbono. Os testes de margem e atualização temporal mantêm β=5% e carbono total; não se trata de um cruzamento completo de todos os fatores.

## O que a comparação convexa estabelece

As sete utilidades são lineares nas participações estaduais, o HHI é quadrático convexo e as restrições são lineares. O pacote usa OSQP quando há peso no HHI e HiGHS, via SciPy, nas escalarizações lineares de quatro objetivos.

São duas avaliações distintas:

1. O máximo do **índice fixo de oito componentes** fornece uma referência para esse índice. A diferença para esse máximo, sozinha, não avalia todos os compromissos de uma formulação com menos objetivos.
2. Cada formulação é comparada a escalarizações **dos próprios objetivos**, usando os mesmos pesos para avaliar as alternativas de cada seed.

Os pesos incluem uma combinação uniforme, extremos aproximados com pesos positivos e amostras Dirichlet com semente fixa. São determinados antes de analisar os resultados e repetidos entre condições. Os ótimos do índice ficam separados do conjunto de preferências.

Status, resíduos e diferença primal-dual são registrados; resultados acima das tolerâncias são rejeitados. A tolerância relativa da soma das capacidades é a mesma da phase5, 10^-5. Os programas convexos e o NSGA-II recebem as mesmas restrições.

Uma coleção finita de pesos não enumera a frente inteira. Os tempos e tamanhos dos conjuntos são registrados quando disponíveis; não há alegação de igualdade de orçamento computacional. Nenhuma regra força o NSGA-II ou a formulação de seis objetivos a vencer.

## Cobertura, hipervolume e estabilidade

- Cobertura fraca aceita igualdade, com tolerância 10^-8.
- Cobertura estrita exige nenhuma piora além da tolerância e melhoria superior a 10^-8 em pelo menos um objetivo. Preservar um baseline não conta como melhoria estrita.
- As duas direções da cobertura são salvas. A direção reversa usa as linhas candidatas, incluindo repetições entre seeds, e deve ser interpretada nesse denominador.
- Hipervolumes usam todas as alternativas não dominadas, referência unitária e os mesmos 30.000 pontos uniformes de integração, semente 12345. Não há truncamento da frente.
- O programa confere a reprodução dos 15 hipervolumes agrupados da phase5 na execução completa com os parâmetros padrão.
- Variação entre seeds e erro numérico Monte Carlo são reportados separadamente. O melhor índice não é usado para inferir estabilidade da frente.

## Comparabilidade entre condições

Cada condição recebe as suas utilidades para otimização. Na comparação entre condições, as soluções são reavaliadas sob dois perfis fixos: o perfil original com carbono total e o mesmo perfil com carbono energético. Assim, a normalização de um novo perfil não é confundida com melhoria da solução.

| Espaço nas tabelas | Interpretação |
|---|---|
| `anchor_total` | Mesmo perfil original e carbono total para todas as condições. |
| `anchor_energy` | Mesmo perfil original e carbono energético para todas as condições. |
| `condition_native_eight` | Comparação de métodos dentro da mesma condição. |
| `condition_native_objectives` | Cobertura direcional entre busca e preferências convexas nos objetivos da formulação. |

Não ordene condições diferentes por hipervolumes `condition_native_eight` como se os perfis fossem iguais. Em `seed_metrics.csv`, o hipervolume usa o perfil fixo original; `best_fixed_index` usa o perfil da própria condição, explicitado em `index_space`.

## Alocações, margem e limites ativos

O pacote salva limite energético, teto estadual, limite efetivo, frequência de atividade e folga em MW. A tolerância para considerar um limite ativo é 10^-6 da capacidade do cenário.

As mudanças de alocação são medidas de duas formas: centroides das alternativas de cada seed, pareando as mesmas seeds; e soluções convexas para o mesmo vetor de pesos. Para resumos de alocação, cada alocação única não dominada no espaço completo da condição participa uma vez. As mudanças por UF são expressas em pontos percentuais; metade da distância L1 resume o deslocamento da distribuição. Amplitudes entre pesos são sensibilidades a preferências, não intervalos de confiança.

Também se verifica quantas alocações sem margem violam os limites com margem e qual é o excesso em MW. Esse teste isola a **margem empírica**, mantendo a previsão constante. A persistência sazonal repete os últimos 12 meses; confrontá-la com esse mesmo ciclo observado não constitui um teste independente do valor de prever.

As saídas são sinais de planejamento regional. Condições locais de rede elétrica, transmissão, água, terra e backbone exigem avaliação de engenharia antes da implantação.

## Perfil de 2023 e população incluída

PIB, conectividade, consumo e emissões de 2023 são lidos dos arquivos processados da phase5. A previsão, a geração renovável e a logística permanecem fixas. O programa exige dados completos das 27 UFs, sem interpolação ou preenchimento por mediana.

O pacote inclui o XLSX público original do IBGE e a extração de população para 2020 e 2023. A extração soma 19 faixas etárias disjuntas para ambos os sexos e verifica a soma das UFs contra o total brasileiro.

- [IBGE — Projeções da População, revisão 2024](https://www.ibge.gov.br/estatisticas/sociais/populacao/9109-projecao-da-populacao.html)
- [XLSX oficial por grupos quinquenais](https://ftp.ibge.gov.br/Projecao_da_Populacao/Projecao_da_Populacao_2024/projecoes_2024_tab2_grupo_quinquenal.xlsx)
- `assets/population_2020_2023.json` contém URL, hashes e totais nacionais.
- `python phase6/extract_population.py` reproduz a extração offline.

A população de 2023 é uma projeção da revisão de 2024; a de 2020 nessa revisão é retrospectiva. A atualização envolve mudança de ano e de versão da fonte populacional. Portanto, não separa perfeitamente defasagem temporal de revisão metodológica. Demografia não é objetivo direto no núcleo de seis objetivos, mas participa dos baselines e do índice de avaliação.

As razões de emissões totais ou do setor energético por consumo são **indicadores regionais**, não fatores de emissão da eletricidade nem emissões atribuídas a data centers.

## Arquivos produzidos

| Arquivo | Conteúdo |
|---|---|
| `phase6_results.zip` | Arquivo completo a devolver. |
| `evaluation_status.json` | Cobertura das avaliações, modo reduzido e preservação dos dados antigos. |
| `tables/seed_metrics.csv` | Hipervolume, erro de integração, coberturas e melhor índice por seed. |
| `tables/fixed_index_gaps.csv` | Diferença para o ótimo do índice e ganho sobre o melhor baseline inicial. |
| `tables/scalarization_gaps.csv` | Diferenças para os pesos dos objetivos de cada formulação. |
| `tables/comparison_metrics.csv` | Qualidade agrupada, ganhos sobre baselines e espaços de avaliação. |
| `tables/state_constraints.csv` | Limites e atividade nas alternativas NSGA-II. |
| `tables/convex_state_constraints.csv` | Limites e atividade nas preferências convexas. |
| `tables/allocation_shifts_by_seed.csv` | Mudanças estaduais com seeds pareadas, após as novas execuções. |
| `tables/convex_paired_effects.csv` | Mudanças sob preferências fixas. |
| `tables/cross_feasibility.csv` | Viabilidade das alocações novas sob os limites originais. |
| `tables/nsga_solutions.csv`, `tables/convex_solutions.csv` | Soluções, objetivos e metadados completos. |
| `figures/`, `figures.tex`, `convex_comparison_table.tex` | Sete gráficos PDF/PNG, legendas e tabela LaTeX. |

Os gráficos usam pontos, intervalos empíricos e curvas. **Nenhum novo heatmap.** As legendas apresentam uma avaliação única, sem nomes de fases.

## Solvers e validação

- [Interface Python do OSQP](https://osqp.org/docs/interfaces/python.html)
- [Critérios do OSQP](https://osqp.org/docs/solver/)
- [HiGHS em scipy.optimize.linprog](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html)

As versões utilizadas ficam no manifesto; diferenças para a phase5 são expostas em `software_comparison.json`. Os testes executados antes da entrega estão descritos em `VALIDATION.md`.
