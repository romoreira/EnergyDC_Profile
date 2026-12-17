# Phase8 — reexecução com logística do SNV e NSGA-II com reparo

Esta fase refaz a avaliação completa da phase6 com duas correções e nada mais:

1. **Logística pelo SNV.** A proxy anterior somava a última coluna numérica de um levantamento de condição do pavimento do DNIT (a nota ICM, ponto a ponto), e esse levantamento só cobre as federais com contrato de manutenção. Com isso, SP ficava com logística zero. Agora a proxy é a extensão pavimentada (PAV, DUP, EOD) de cada estado no Sistema Nacional de Viação, contando uma vez só os trechos em que mais de uma BR passa pelo mesmo asfalto.
2. **NSGA-II com reparo.** Crossover e mutação quase nunca preservam a soma exata da capacidade, e por isso quase todos os filhos eram inviáveis e a busca ficava presa aos baselines iniciais. Agora cada filho inviável é substituído pela alocação viável mais próxima (projeção euclidiana). Filhos já viáveis ficam exatamente como estão. População, gerações, seeds, amostragem inicial e operadores são os mesmos da phase6.

O resto é a phase6 sem alterações: as mesmas condições, baselines, referências convexas e indicadores, as mesmas figuras e o mesmo pymoo 0.6.1.5. Todas as **720 execuções** são novas: as 300 da ablação de objetivos e as 420 das condições.

## Como rodar

Extraia `phase8/` na raiz do projeto, ao lado de `phase6/`, `phase7/` e do `config.yaml`. Use o mesmo ambiente da phase6.

```bash
python phase8/test_phase8.py
python phase8/run_phase8.py --config config.yaml --smoke --workers 4    # teste rápido, opcional
python phase8/run_phase8.py --config config.yaml --workers 4
```

O `config.yaml` precisa de `data_root`, para achar `DNIT/snv_202407a.xlsx`, e de `output_root`, para achar `phase5/` e `phase6/`. Para indicar caminhos diretamente: `--phase5`, `--phase6`, `--snv` e `--output`.

**Ao terminar, devolva o `summary.txt`** (está em `<output_root>/phase8/`; o conteúdo também é impresso no terminal). O `phase8_results.zip`, na mesma pasta, tem as tabelas e figuras no formato da phase6, caso eu peça.

Se for interrompido, rode de novo com `--resume`: cada execução e cada referência convexa tem checkpoint com SHA-256.

## O que o summary.txt mostra (phase6 → phase8)

| Seção | Conteúdo |
|---|---|
| A | **Conferência:** os planos convexos de 4, 5, 6 e 7 objetivos não usam logística e devem sair idênticos aos da phase6. Isso confirma que a sensibilidade (β, carbono, margem zero, perfil 2023) e o backtest da phase7 continuam válidos. |
| B | Logística por estado: proxy antiga, SNV (todas as jurisdições e só federal) e mudança de ranking |
| C | Readiness descritivo antes e depois (inclui a comparação Bahia × Santa Catarina citada no texto) |
| D | Fração de filhos que precisaram de reparo, por execução |
| E | Equivalente à Tabela 5: índice, hipervolume e coberturas fraca e estrita (seis objetivos) |
| F | Ganho do NSGA-II sobre o melhor baseline inicial e distância ao ótimo convexo |
| G | Equivalente à Tabela 6 (número de objetivos) |
| H | Resultados por seed (cobertura e hipervolume) |
| I | Equivalente à tabela de participação estadual |
| J | Deslocamentos com seeds pareadas e viabilidade cruzada dos candidatos sem margem |

## Escopo da logística

O padrão (`--logistics-scope all`) usa todos os trechos pavimentados do SNV, inclusive os de jurisdição estadual coincidentes com BRs planejadas. A opção `--logistics-scope federal` usa só a jurisdição federal. As duas medidas saem em `processed/logistics_snv.csv`. Em qualquer caso, a proxy cobre a malha do SNV, não a rede estadual completa: em estados com grande malha estadual própria, como SP, ela continua subestimando a rede total. Isso precisa constar como limitação no texto.

## O que muda e o que não muda no artigo

- **Não muda:** os planos convexos de seis objetivos, a Tabela 7, as figuras de margem, β/carbono e perfil 2023 (lado convexo) e o backtest da phase7. A seção A confere isso.
- **Muda:** a Seção 5(iii) (Tabelas 5 e 6, índice por seed e qualidade por seed), o readiness e sua figura de componentes, a tabela de participação estadual (que vem do NSGA-II) e as partes NSGA-II das sensibilidades.
