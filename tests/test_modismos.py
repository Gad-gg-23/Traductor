import csv
import tempfile
import unittest
from pathlib import Path

import config
from modismos import cargar_modismos, expandir_pares_entrenamiento


class PruebasModismos(unittest.TestCase):
    def _escribir_tsv(self, ruta, filas):
        with open(ruta, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", *config.IDIOMAS], delimiter="\t",
                                quoting=csv.QUOTE_NONE, escapechar="\\", lineterminator="\n")
            w.writeheader()
            w.writerows(filas)

    def test_carga_valida_columnas(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta = Path(temporal) / "modismos.tsv"
            self._escribir_tsv(ruta, [{"id": "x1", "de": "A", "en": "B", "es": "C", "ro": "D"}])
            filas = cargar_modismos(ruta)
            self.assertEqual(filas, [{"id": "x1", "de": "A", "en": "B", "es": "C", "ro": "D"}])

    def test_rechaza_columnas_faltantes(self):
        with tempfile.TemporaryDirectory() as temporal:
            ruta = Path(temporal) / "modismos.tsv"
            with open(ruta, "w", encoding="utf-8", newline="") as f:
                f.write("id\tde\ten\tes\n")
                f.write("x1\tA\tB\tC\n")
            with self.assertRaises(ValueError):
                cargar_modismos(ruta)

    def test_expande_las_6_direcciones_con_ambos_sentidos(self):
        filas = [{"id": "x1", "de": "A", "en": "B", "es": "C", "ro": "D"}]
        df = expandir_pares_entrenamiento(filas, repeticiones=1)
        # 6 pares x 2 sentidos = 12 filas por cada modismo
        self.assertEqual(len(df), 12)
        direcciones = set(zip(df.origen, df.destino))
        esperadas = set()
        for par in config.PARES:
            a, b = par.split("-")
            esperadas.add((a, b))
            esperadas.add((b, a))
        self.assertEqual(direcciones, esperadas)
        fila = df[(df.origen == "de") & (df.destino == "en")].iloc[0]
        self.assertEqual(fila.texto_origen, "A")
        self.assertEqual(fila.texto_destino, "B")

    def test_repeticiones_multiplica_el_total(self):
        filas = [{"id": "x1", "de": "A", "en": "B", "es": "C", "ro": "D"}]
        df = expandir_pares_entrenamiento(filas, repeticiones=5)
        self.assertEqual(len(df), 12 * 5)

    def test_proporcion_de_modismos_en_el_afinamiento(self):
        # Que los modismos no desplacen a la traducción general (ver config.py).
        filas = cargar_modismos(config.RUTA_MODISMOS)
        ejemplos = len(filas) * len(config.PARES) * 2 * config.REPETICIONES_MODISMOS
        generales = config.EJEMPLOS_POR_DIRECCION * len(config.PARES) * 2
        self.assertLess(ejemplos / (ejemplos + generales), 0.10)

    def test_rechaza_repeticiones_invalidas(self):
        filas = [{"id": "x1", "de": "A", "en": "B", "es": "C", "ro": "D"}]
        with self.assertRaises(ValueError):
            expandir_pares_entrenamiento(filas, repeticiones=0)


class PruebasConjuntosDeModismos(unittest.TestCase):
    """Integridad de data/modismos/*.tsv, que se edita a mano."""

    @staticmethod
    def _concepto(identificador):
        return identificador.rsplit("_", 1)[0]

    def test_filas_completas_y_limpias(self):
        for ruta in (config.RUTA_MODISMOS, config.RUTA_MODISMOS_HELDOUT):
            filas = cargar_modismos(ruta)
            ids = [fila["id"] for fila in filas]
            self.assertEqual(len(ids), len(set(ids)), f"ids repetidos en {ruta.name}")
            for fila in filas:
                textos = [fila[idioma] for idioma in config.IDIOMAS]
                with self.subTest(archivo=ruta.name, id=fila["id"]):
                    self.assertTrue(all(t and t == t.strip() for t in textos))
                    self.assertFalse(any(c in t for t in textos for c in "\t\n\\"))
                    # Cada idioma debe tener su propia versión, no una copia.
                    self.assertEqual(len(set(textos)), len(textos))

    def test_held_out_no_se_filtra_al_entrenamiento(self):
        entrenamiento = cargar_modismos(config.RUTA_MODISMOS)
        held_out = cargar_modismos(config.RUTA_MODISMOS_HELDOUT)
        conceptos = {self._concepto(f["id"]) for f in entrenamiento}
        oraciones = {f[i].casefold() for f in entrenamiento for i in config.IDIOMAS}
        for fila in held_out:
            with self.subTest(id=fila["id"]):
                self.assertNotIn(self._concepto(fila["id"]), conceptos)
                for idioma in config.IDIOMAS:
                    self.assertNotIn(fila[idioma].casefold(), oraciones)


if __name__ == "__main__":
    unittest.main()
