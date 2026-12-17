"""Reproduce the bundled 2020/2023 population excerpt from the official XLSX."""
from pathlib import Path
import pandas as pd
import numpy as np
from core import UFS,csv_write,json_write,digest

URL='https://ftp.ibge.gov.br/Projecao_da_Populacao/Projecao_da_Populacao_2024/projecoes_2024_tab2_grupo_quinquenal.xlsx'

def extract(source=None,destination=None):
    root=Path(__file__).resolve().parent/'assets'
    source=Path(source or root/'ibge_population_2024.xlsx');destination=Path(destination or root/'population_2020_2023.csv')
    f=pd.read_excel(source,sheet_name='2) POP_GRUPO QUINQUENAL',header=5)
    f.columns=[str(c).strip() for c in f.columns]
    f=f.loc[f['SEXO'].astype(str).str.strip().eq('Ambos')].copy()
    f['SIGLA']=f['SIGLA'].astype(str).str.strip()
    rows=[];totals={}
    for year in [2020,2023]:
        part=f.loc[f.SIGLA.isin(UFS)]
        if not (part.groupby('SIGLA').size()==19).all() or set(part.SIGLA)!=set(UFS):
            raise ValueError('Unexpected state/age-group structure in IBGE workbook.')
        values=part.groupby('SIGLA')[str(year)].sum()
        country=f.loc[f.SIGLA.eq('BR'),str(year)].sum()
        if not np.isclose(values.sum(),country,rtol=0,atol=1):raise ValueError('UF sum does not match Brazil total.')
        totals[str(year)]=float(country)
        rows.extend(dict(UF=u,year=year,population=float(values[u]),source_vintage='IBGE revision 2024') for u in UFS)
    csv_write(pd.DataFrame(rows),destination)
    json_write(dict(url=URL,input_sha256=digest(source),output_sha256=digest(destination),national_totals=totals,
        method='Both sexes; sum of 19 disjoint five-year age groups, including open 90+ group.',
        temporal_scope='2020 retrospective estimate; 2023 projection; revision 2024.'),destination.with_suffix('.json'))
    print(destination)

if __name__=='__main__':extract()
