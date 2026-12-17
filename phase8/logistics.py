"""Road logistics proxy from the national road system (SNV), replacing the DNIT pavement-survey sum.

The previous proxy summed the last numeric column of a pavement-condition survey
(the ICM condition score) over survey points, and that survey covers only
federal roads under DNIT maintenance contracts, so concessioned roads (most of
Sao Paulo's federal network) were absent. The SNV lists every segment with its
length, surface and jurisdiction. The proxy is the paved length (PAV, DUP, EOD)
per state, counting once a stretch shared by several BR routes.
"""
from __future__ import annotations
import unicodedata
import numpy as np
import pandas as pd

UFS = ['AC', 'AL', 'AP', 'AM', 'BA', 'CE', 'DF', 'ES', 'GO', 'MA', 'MT', 'MS', 'MG', 'PA', 'PB', 'PR', 'PE', 'PI',
       'RJ', 'RN', 'RS', 'RO', 'RR', 'SC', 'SP', 'SE', 'TO']
PAVED = {'PAV', 'DUP', 'EOD'}


def _key(text):
    s = unicodedata.normalize('NFKD', str(text)).encode('ascii', 'ignore').decode().strip().lower()
    return ' '.join(s.split())


def _find_header(raw):
    for i in range(min(30, len(raw))):
        cells = {_key(v) for v in raw.iloc[i].tolist()}
        if {'uf', 'extensao', 'superficie'} <= cells:
            return i
    raise ValueError('SNV header row with UF, Extensao and Superficie not found in the first 30 rows.')


def _text(series):
    return series.fillna('').astype(str).str.strip()


def _number(series):
    if series.dtype == object:
        series = series.astype(str).str.strip().str.replace(',', '.', regex=False)
    return pd.to_numeric(series, errors='coerce')


def read_snv(path):
    raw = pd.read_excel(path, header=None, dtype=object)
    h = _find_header(raw)
    frame = raw.iloc[h + 1:].copy()
    frame.columns = [_key(c) for c in raw.iloc[h].tolist()]
    need = ['uf', 'extensao', 'superficie', 'codigo']
    missing = [c for c in need if c not in frame.columns]
    if missing:
        raise ValueError(f'SNV columns missing: {missing}. Found: {list(frame.columns)}')
    out = pd.DataFrame({
        'UF': _text(frame['uf']).str.upper(),
        'code': _text(frame['codigo']),
        'length_km': _number(frame['extensao']),
        'surface': _text(frame['superficie']).str.upper(),
        'coincident': _text(frame['federal coincidente']) if 'federal coincidente' in frame else '',
        'jurisdiction': _text(frame['jurisdicao']) if 'jurisdicao' in frame else '',
    })
    out = out[out.UF.isin(UFS) & out.length_km.notna() & (out.length_km >= 0)]
    return out.reset_index(drop=True)


def segment_key(row):
    c = str(row.coincident)
    if c and c.lower() not in ('nan', 'none', '-', ''):
        return row.UF + '|' + ';'.join(sorted(p.strip() for p in c.split(';') if p.strip()))
    return row.UF + '|' + row.code


def logistics_proxy(snv, scope='all'):
    """Paved km per state, shared BR stretches counted once. scope='federal' keeps federal jurisdiction only."""
    s = snv[snv.surface.isin(PAVED)].copy()
    if scope == 'federal':
        s = s[s.jurisdiction.str.lower().str.startswith('federal')]
    elif scope != 'all':
        raise ValueError(scope)
    s['segment'] = [segment_key(r) for r in s.itertuples()]
    dedup = s.drop_duplicates('segment')
    km = dedup.groupby('UF').length_km.sum().reindex(UFS)
    if km.isna().any() or (km <= 0).any():
        raise ValueError(f'SNV paved length missing or zero for: {list(km[km.isna() | (km <= 0)].index)}')
    stats = dict(rows_read=len(snv), paved_rows=len(s), shared_rows_removed=len(s) - len(dedup),
                 surfaces_seen=sorted(snv.surface.unique().tolist()),
                 jurisdictions_seen=sorted(snv.jurisdiction.unique().tolist()), scope=scope)
    return km.to_numpy(float), stats
