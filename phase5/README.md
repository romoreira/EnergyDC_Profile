# Phase5 — avaliação corrigida do framework

Extraia a pasta `phase5` na raiz do projeto, ao lado de `config.yaml`. Use o mesmo ambiente Python do projeto (Python 3.10 ou superior).

```bash
python -m pip install -r phase5/requirements.txt
python phase5/run_phase5.py --config config.yaml
```

A execução completa usa 20 sementes (42–61), cinco formulações (4–8 objetivos) e três cenários (250, 500 e 1000 MW): **300 execuções de otimização**. População e gerações vêm de `phase3` no arquivo de configuração; no arquivo fornecido são 120 e 180. O treinamento temporal não é repetido: a previsão sazonal selecionada e sua margem de incerteza são reutilizadas. Não é necessária GPU.

Todos os produtos ficam em `<output_root>/phase5/`. Ao terminar, o arquivo **`phase5_results.zip`** reúne os dados processados, tabelas, figuras PDF/PNG, definições e registros da execução. Este é o arquivo a devolver para atualizar os números e a discussão do artigo. As pastas anteriores são preservadas.

Se a execução for interrompida, retome com os mesmos parâmetros:

```bash
python phase5/run_phase5.py --config config.yaml --resume
```

Cada combinação formulação/cenário/semente tem um checkpoint. A retomada verifica arquivos de entrada, código, parâmetros e versões das bibliotecas principais; alterações exigem uma nova pasta `--output` para evitar misturar experimentos.

## O que é corrigido e recalculado

- **Emissões:** leitura exclusiva de `CO2e (t) GWP-AR5`, categoria emissão, sem somar GTP, AR4 e AR6. O XLSX é lido em fluxo, sem carregar seus grandes caches de tabelas dinâmicas.
- **Renováveis:** potência fiscalizada das tecnologias já definidas no pipeline, somente em operação, convertida de kW para MW. A data do snapshot vem do próprio arquivo ANEEL.
- **Perfil:** reconstrução dos indicadores, utilidades e readiness descritivo. O painel histórico continua em 2007–2020; snapshots atuais mantêm sua identificação. A razão carbono/energia continua sendo o proxy estadual definido pelo artigo, em t CO2e/MWh, e não um fator de emissão da eletricidade.
- **Otimização:** todas as cinco formulações são executadas novamente com o perfil corrigido, a mesma previsão, restrições robustas, baselines, sementes e orçamento computacional.
- **Hipervolume:** todas as soluções não dominadas participam. A comparação usa o mesmo espaço normalizado de oito objetivos, referência unitária e 30.000 amostras Monte Carlo compartilhadas. O hipervolume nativo é salvo separadamente e não deve ser usado para comparar formulações de dimensões diferentes.
- **Alocação:** tabela, mapa opcional, projeção carbono–concentração e heatmap usam a mesma formulação de seis objetivos. As médias usam alocações únicas reunidas das sementes, não dominadas no espaço comum. São resumos de alternativas, não uma recomendação operacional única.
- **Estabilidade:** o coeficiente de variação refere-se ao melhor índice fixo por semente, com desvio padrão amostral. Não mede estabilidade de hipervolume ou da frente inteira.

Haverá **novos resultados corrigidos**. Valores, rankings e a formulação com maior indicador podem mudar. O programa não força a reprodução dos números antigos nem a vitória dos seis objetivos.

## Figuras

| Evidência | Apresentação |
| --- | --- |
| Índice fixo por formulação | Gráfico de pontos em três painéis, com valores |
| Hipervolume no espaço comum | Gráfico de pontos com incerteza da integração Monte Carlo |
| Cobertura de baselines | Barras horizontais agrupadas por cenário |
| Melhor índice por semente | Pontos individuais |
| Carbono e concentração | Dispersão das alternativas de seis objetivos |
| Componentes de readiness | Heatmap 1, com os sete componentes do score |
| Participação estadual | Heatmap 2, consistente com a tabela e o mapa |

Os intervalos do hipervolume descrevem somente erro numérico de integração, não variabilidade entre sementes nem teste de significância. A projeção em dois eixos não implica que todos os pontos sejam não dominados nesses dois eixos isoladamente.

O mapa usa um GeoJSON estadual já disponível no projeto. O script procura `processed/brazil_states_ibge.geojson`, `processed/brazil_states.geojson` ou `geodata/brazil_states.geojson` sob `output_root`. Para indicar outro arquivo:

```bash
python phase5/run_phase5.py --config config.yaml --geojson caminho/brasil_estados.geojson
```

Sem geometria, gera as demais figuras e a tabela estadual, sem reutilizar o mapa antigo. Depois, o mapa pode ser produzido sem repetir a otimização:

```bash
python phase5/run_phase5.py --config config.yaml --figures-only --geojson caminho/brasil_estados.geojson
```

## Entradas necessárias

Os caminhos são relativos à pasta de `config.yaml`, conforme `data_root` e `output_root`:

```text
data/EMISSOES/Dados-nacionais-14.0.xlsx
data/GERACAO_RENOVAVEL/siga-empreendimentos-geracao-diario*.csv
results/processed/anatel_annual.csv
results/processed/ibge_annual.csv
results/processed/epe_annual.csv
results/processed/dnit_current.csv
results/processed/state_current_profile.csv
results/phase3_improved/forecast_selection.json
results/phase3_improved/processed/profile_selected_forecast.csv
```

O pacote de entradas já enviado contém esses arquivos. O pacote `phase5.zip` contém apenas código e instruções; não duplica o XLSX grande.

## Testes e conferência

```bash
python phase5/test_repairs.py
python phase5/run_phase5.py --config config.yaml --smoke
```

`--smoke` usa duas sementes, população 40 e oito gerações. Grava em `phase5_smoke`, marca todas as figuras como teste e não produz resultados para publicação. Para processar somente as fontes, use `--prepare-only`; para continuar a otimização depois, acrescente `--resume`.

Consulte `AUTHOR_NOTES.md` antes de substituir tabelas e frases do artigo. O nome phase5 organiza o código: no texto, apresente uma avaliação coerente do framework, com subseções por questão científica.

As imagens em `preview/` exemplificam o formato com a execução reduzida nos dados enviados. Estão marcadas como teste e não devem entrar no artigo. As figuras finais serão geradas pela execução completa.
