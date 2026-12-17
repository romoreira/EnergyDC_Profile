import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from phase3_diagnostics import hypervolume, coverage
from ingest_sources import selected_seeg_gas, operating_status, ingest_seeg


class NumericalRepairs(unittest.TestCase):
    def test_index_winners_preserve_ties(self):
        import pandas as pd
        from figures import index_winners
        frame=pd.DataFrame({"scenario_mw":[250,250,250,500,500],"variant":["a","b","c","a","b"],"best_fixed_index":[.5,.5,.4,.6,.6-1e-8]})
        winners=index_winners(frame)
        self.assertEqual(winners.variant.tolist(),["a","b","a"])
        self.assertEqual(winners.tied_variants.tolist(),[2,2,1])

    def test_streaming_seeg_matches_selected_totals(self):
        from openpyxl import Workbook
        from prepare_data import read_seeg
        from common import UF_CODES
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);book=Workbook();sheet=book.active;sheet.title="Dados"
            sheet.append(["Estado","Emissão/Remoção/Bunker","Gás","Setor de emissão",2020])
            for uf in UF_CODES:
                for kind,gas,sector,value in [
                    ("Emissão","CO2e (t) GWP-AR5","Energia",10),
                    ("Emissão","CO2e (t) GWP-AR5","Agropecuária",20),
                    ("Emissão","CO2e (t) GTP-AR5","Energia",100),
                    ("Remoção","CO2e (t) GWP-AR5","Energia",1000)]:
                    sheet.append([uf,kind,gas,sector,value])
            path=root/"source.xlsx";book.save(path)
            result=read_seeg(path,root)
            self.assertEqual(len(result),27)
            self.assertTrue(result.emissions_co2e_ar5_total.eq(30).all())
            self.assertTrue(result.emissions_co2e_ar5_energy.eq(10).all())

    def test_aneel_filters_status_and_converts_units(self):
        import pandas as pd
        from ingest_sources import ingest_aneel
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/"GERACAO_RENOVAVEL";folder.mkdir()
            pd.DataFrame([
                ["SP","UFV","Operação",2000,"2026-11-10"],
                ["SP","EOL","Construção",9000,"2026-11-10"],
                ["SP","UTE","Operação",10000,"2026-11-10"],
            ],columns=["SigUFPrincipal","SigTipoGeracao","DscFaseUsina","MdaPotenciaFiscalizadaKw","DatGeracaoConjuntoDados"]).to_csv(folder/"siga-empreendimentos-geracao-diario.csv",sep=";",index=False)
            result=ingest_aneel(root,root)
            self.assertEqual(result.renewable_capacity_mw.iloc[0],2)
            self.assertEqual(result.aneel_snapshot_date.iloc[0],"2026-11-10")

    def test_gas_does_not_mix_equivalence_metrics(self):
        self.assertTrue(selected_seeg_gas("CO2e (t) GWP-AR5"))
        for label in ["CO2e (t) GWP-AR4","CO2e (t) GWP-AR6","CO2e (t) GTP-AR5","CO2 (t)",""]:
            self.assertFalse(selected_seeg_gas(label))

    def test_operating_status(self):
        self.assertTrue(operating_status("Operação"))
        self.assertTrue(operating_status("Em operação"))
        for label in ["Outorga","Construção","Construção não iniciada","Revogada",""]:
            self.assertFalse(operating_status(label))

    def test_seeg_workbook_aggregation(self):
        from openpyxl import Workbook
        import pandas as pd
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"EMISSOES").mkdir();out=root/"out";out.mkdir()
            book=Workbook();sheet=book.active;sheet.title="Dados"
            sheet.append(["Estado","Emissão/Remoção/Bunker","Gás","Setor de emissão",2020])
            sheet.append(["SP","Emissão","CO2e (t) GWP-AR5","Energia",10])
            sheet.append(["SP","Emissão","CO2e (t) GWP-AR5","Agropecuária",20])
            sheet.append(["SP","Emissão","CO2e (t) GWP-AR4","Energia",100])
            sheet.append(["SP","Emissão","CO2e (t) GTP-AR5","Energia",1000])
            sheet.append(["SP","Remoção","CO2e (t) GWP-AR5","Energia",10000])
            book.save(root/"EMISSOES/Dados-nacionais-14.0.xlsx")
            frame=ingest_seeg(root,out)
            self.assertEqual(frame.emissions_co2e_ar5_total.iloc[0],30)
            self.assertEqual(frame.emissions_co2e_ar5_energy.iloc[0],10)

    def test_large_front_has_no_point_reduction(self):
        # Every point is nondominated; the old implementation dropped 101.
        x=np.linspace(.01,.99,601)
        front=np.column_stack([x,1-x])
        baseline=front[[0,300,600]]
        actual,method=hypervolume(front,True)
        samples=np.random.default_rng(12345).random((30000,2))
        flags=np.zeros(len(samples),dtype=bool)
        for point in front:flags|=np.all(point<=samples,axis=1)
        self.assertEqual(actual,float(flags.mean()))
        self.assertEqual(method,"monte_carlo_full_front_shared_30000")
        self.assertEqual(coverage(front,baseline),1)
        self.assertGreaterEqual(actual,hypervolume(baseline,True)[0])
        union=np.vstack([front,baseline])
        self.assertEqual(actual,hypervolume(union,True,protected=union)[0])

    def test_protected_points_cannot_inflate_a_set(self):
        with self.assertRaises(ValueError):
            hypervolume(np.array([[.6,.6]]),True,protected=np.array([[.2,.2]]))


if __name__=="__main__":unittest.main(verbosity=2)
