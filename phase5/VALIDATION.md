# Validação do pacote

Validação realizada em 14/11/2026 com os arquivos de entrada enviados.

- Oito testes automatizados passaram: seleção da equivalência SEEG; exclusão de outras equivalências e remoções; agregação XLSX; leitura em fluxo; seleção ANEEL e conversão de unidades; frente com mais de 500 pontos; proteção contra inclusão indevida de alternativas; preservação de empates no índice.
- O teste integrado processou o XLSX SEEG completo e o CSV ANEEL, reconstruiu o perfil das 27 UFs e completou 30 otimizações: cinco formulações × três cenários × duas sementes, população 40 e oito gerações.
- Todas as alocações retornadas passaram pelas verificações de finitude, não negatividade, capacidade estadual, total do cenário e mínimo regional.
- A retomada reutilizou os 30 checkpoints; as métricas coincidiram com tolerância de 1e-12.
- Foram geradas e inspecionadas as alternativas de pontos e barras, a projeção carbono–concentração e os dois heatmaps. A tabela estadual contém as 81 combinações UF/cenário.
- A exportação foi conferida para preservar todos os empates observados no teste reduzido. A regeneração das figuras funciona sem repetir a otimização.
- A geometria estadual não veio no pacote de entradas. O ramo de desenho do mapa não foi validado com essa entrada; o programa registrou sua ausência e produziu as demais saídas. O mapa requer um GeoJSON com as 27 UFs.

Ambiente de validação: Python 3.12, pymoo 0.6.1.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, matplotlib 3.10.8, scikit-learn 1.8.0, PyYAML 6.0.3, lxml 6.1.1, openpyxl 3.1.5 e Jinja2 3.1.6. A execução registra as versões principais usadas localmente.

**A execução científica completa de 20 sementes não foi realizada aqui.** As prévias são produtos do teste reduzido e estão marcadas como tal. Seus valores não sustentam conclusões sobre a formulação vencedora, a estabilidade final ou os ganhos do framework.
