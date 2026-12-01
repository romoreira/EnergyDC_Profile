"""Strict, streaming reconciliation of the uploaded physical source data."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from common import normalize_uf, normalize_text
from ingest_sources import selected_seeg_gas, ingest_aneel
from build_panel import merge_sources, build_current, derive_features
from phase3_forecast_aware import load_phase3_profile


def xlsx_rows(path, sheet_name):
    """Stream one worksheet without loading the workbook's large pivot caches."""
    from lxml import etree
    ns="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as archive:
        shared=[]
        if "xl/sharedStrings.xml" in archive.namelist():
            tree=etree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared=["".join(si.itertext()) for si in tree]
        book=etree.fromstring(archive.read("xl/workbook.xml"))
        sheet=next(s for s in book.findall(ns+"sheets/"+ns+"sheet") if s.get("name")==sheet_name)
        rid=sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        rels=etree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target=next(r.get("Target") for r in rels if r.get("Id")==rid)
        target=target.lstrip("/") if target.startswith("/") else "xl/"+target
        with archive.open(target) as stream:
            for _,row in etree.iterparse(stream,events=("end",),tag=ns+"row",resolve_entities=False,no_network=True):
                values=[]
                for cell in row:
                    if cell.tag!=ns+"c":continue
                    letters=re.match(r"[A-Z]+",cell.get("r")).group()
                    index=0
                    for char in letters:index=index*26+ord(char)-64
                    while len(values)<index:values.append(None)
                    v=cell.find(ns+"v")
                    if cell.get("t")=="s":value=shared[int(v.text)] if v is not None else None
                    elif cell.get("t")=="inlineStr":value="".join(cell.find(ns+"is").itertext())
                    else:value=v.text if v is not None else None
                    values[index-1]=value
                yield values
                row.clear()
                while row.getprevious() is not None:del row.getparent()[0]


def read_seeg(path, out):
    print("[inputs] Reading SEEG workbook; selecting CO2e (t) GWP-AR5",flush=True)
    rows=xlsx_rows(path,"Dados")
    try:
        names=[normalize_text(v) for v in next(rows)]
        def index(name):
            return next(i for i,v in enumerate(names) if v.casefold()==name.casefold())
        ui,ki,gi,si=[index(x) for x in ["Estado","Emissão/Remoção/Bunker","Gás","Setor de emissão"]]
        years=[(i,int(v)) for i,v in enumerate(names) if re.fullmatch(r"(?:19|20)\d{2}",v)]
        if not years:raise ValueError("SEEG has no year columns")
        sums=defaultdict(lambda:np.zeros((2,len(years))))
        counts=Counter();labels=Counter();last=time.monotonic()
        for row in rows:
            counts["rows_read"]+=1
            uf=normalize_uf(row[ui]);gas=normalize_text(row[gi])
            if uf:
                labels[gas]+=1
                kind=normalize_text(row[ki]).casefold()
                if kind=="emissão" or kind=="emissao":
                    if selected_seeg_gas(gas):
                        counts["selected_rows"]+=1
                        energy="energia" in normalize_text(row[si]).casefold()
                        for j,(col,year) in enumerate(years):
                            v=row[col] if col<len(row) else None
                            if v is None or v=="":continue
                            try:value=float(v)
                            except (TypeError,ValueError):
                                raise ValueError(f"Non-numeric SEEG value in selected row {counts['rows_read']}, year {year}: {v!r}")
                            if not math.isfinite(value):raise ValueError("Non-finite SEEG amount")
                            sums[uf][0,j]+=value
                            if energy:sums[uf][1,j]+=value
            if time.monotonic()-last>20:
                print(f"[inputs] SEEG rows read: {counts['rows_read']:,}; selected: {counts['selected_rows']:,}",flush=True);last=time.monotonic()
        if len(sums)!=27:raise ValueError(f"Expected 27 states in SEEG, found {len(sums)}")
        result=pd.DataFrame([{"UF":uf,"year":year,"emissions_co2e_ar5_total":values[0,j],"emissions_co2e_ar5_energy":values[1,j]} for uf,values in sums.items() for j,(_,year) in enumerate(years)])
        result.to_csv(out/"seeg_annual.csv",index=False)
        (out/"seeg_diagnostics.json").write_text(json.dumps({**counts,"gas_labels_seen":dict(labels),"selected_gas":"CO2e (t) GWP-AR5","unit":"t CO2e"},indent=2,ensure_ascii=False),encoding="utf-8")
        return result
    finally:rows.close()


def prepare(data,source,out):
    import shutil
    processed=out/"processed";processed.mkdir(parents=True,exist_ok=True)
    # Copy only the unaffected processed inputs; never reuse old carbon totals.
    for name in ["anatel_annual.csv","ibge_annual.csv","epe_annual.csv","dnit_current.csv"]:
        shutil.copy2(source/"processed"/name,processed/name)
    read_seeg(data/"EMISSOES/Dados-nacionais-14.0.xlsx",processed)
    ingest_aneel(data,processed)
    panel,provenance=merge_sources(processed)
    current,current_provenance=build_current(processed,panel)
    panel,current=derive_features(panel,current)
    panel.to_csv(processed/"state_year_panel.csv",index=False)
    current.to_csv(processed/"state_current_profile.csv",index=False)
    pd.DataFrame(provenance+current_provenance).drop_duplicates().to_csv(processed/"source_provenance.csv",index=False)
    old=pd.read_csv(source/"processed/state_current_profile.csv")
    comparison=old.merge(current,on="UF",suffixes=("_archived","_corrected"))
    comparison.to_csv(processed/"profile_before_after.csv",index=False)
    previous=pd.read_csv(source/"phase3_improved/processed/profile_selected_forecast.csv")
    forecast=previous[["UF","forecast_energy_mwh","forecast_low_mwh","forecast_high_mwh"]].copy()
    profile=load_phase3_profile(out,forecast)
    required=["gdp_current_brl","broadband_value","renewable_capacity_mw","energy_consumption_mwh","emissions_co2e_ar5_total","population","road_paved_km_proxy","forecast_energy_mwh","forecast_low_mwh","forecast_high_mwh"]
    if len(profile)!=27 or profile.UF.duplicated().any() or not np.isfinite(profile[required].to_numpy(float)).all():
        raise ValueError("Corrected profile is incomplete or non-finite")
    profile.to_csv(processed/"profile_used.csv",index=False)
    shutil.copy2(source/"phase3_improved/forecast_selection.json",processed/"forecast_selection.json")
    # Preserve the actual historical year of each numerator and denominator.
    temporal=[]
    for column in ["energy_consumption_mwh","emissions_co2e_ar5_total"]:
        latest=panel.dropna(subset=[column]).sort_values("year").groupby("UF").tail(1)
        temporal.extend({"UF":r.UF,"feature":column,"year":int(r.year)} for r in latest.itertuples())
    pd.DataFrame(temporal).to_csv(processed/"profile_reference_years.csv",index=False)
    print("[inputs] Corrected profile: 27 states; forecast reused",flush=True)
    return profile
