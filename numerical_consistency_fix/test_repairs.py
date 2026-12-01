import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from phase3_diagnostics import hypervolume, coverage
from ingest_sources import selected_seeg_gas, operating_status, ingest_seeg


class NumericalRepairs(unittest.TestCase):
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
