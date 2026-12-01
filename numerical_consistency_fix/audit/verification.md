# Verificação executada

- 5 testes automatizados passaram: métrica SEEG exclusiva, agregação XLSX por métrica, situação operacional, hypervolume sem truncamento e proteção contra inclusão de pontos externos.
- Compilação sintática de todos os módulos passou.
- A origem das 81 linhas do mapa foi comparada com `final_bundle_unpacked/nsga2/state_priority_by_scenario.csv`: diferença máxima de participação = 0.
- O readiness arquivado foi reconstruído pela média de sete componentes: diferença máxima = 5.551115123125783e-17.
- A última observação de emissões e consumo no perfil histórico de SP é 2020.
- O arquivo de ablação identifica o maior índice em 250 MW como `5_core` e em 500/1000 MW como `4_original`.

A reexecução completa não foi realizada: a planilha SEEG, o registro ANEEL e o perfil com a previsão selecionada não estavam disponíveis. O pacote não contém novos resultados científicos nem valores inventados para substituir os ausentes.
