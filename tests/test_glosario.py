import csv
import unittest
from unittest.mock import Mock

import config
from glosario_modismos import Glosario, Regla
from motor_traduccion import InformacionModelo, MotorTraduccion


class PruebasGlosario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glosario = Glosario.desde_archivo()

    def test_cada_regla_cumple_sus_casos(self):
        # Incluye las reglas desactivadas: deben seguir siendo correctas por si
        # se reactivan (p. ej. al cambiar de modelo).
        reglas = Glosario.desde_archivo().reglas
        for regla in reglas:
            regla.activa = True
        todas = Glosario(reglas)
        for regla in reglas:
            self.assertTrue(regla.casos, f"{regla.id} no tiene casos de prueba")
            for entrada, esperado in regla.casos:
                with self.subTest(regla=regla.id, entrada=entrada):
                    obtenido, _ = todas.normalizar(entrada, regla.idioma)
                    self.assertEqual(obtenido, esperado)

    def test_reglas_vecinas_no_atrapan_lo_desactivado(self):
        # Modismos que el modelo actual ya traduce bien deben llegarle intactos,
        # aunque haya otra regla activa parecida.
        intactos = {
            "es": ["Estoy hasta las narices de este ruido.", "Ponte las pilas o vas a reprobar."],
            "en": ["Break a leg tonight!"],
            "de": ["Hals- und Beinbruch für die Prüfung!"],
        }
        for idioma, frases in intactos.items():
            for frase in frases:
                with self.subTest(frase=frase):
                    self.assertEqual(self.glosario.normalizar(frase, idioma), (frase, []))

    def test_regla_desactivada_no_se_aplica(self):
        datos = {"id": "x", "idioma": "es", "patron": "hecho polvo", "reemplazo": "cansado"}
        self.assertEqual(Glosario([Regla(datos)]).normalizar("Estoy hecho polvo.", "es")[0], "Estoy cansado.")
        apagada = Glosario([Regla({**datos, "activa": False})])
        self.assertEqual(apagada.normalizar("Estoy hecho polvo.", "es"), ("Estoy hecho polvo.", []))

    def test_cubre_los_cuatro_idiomas(self):
        self.assertEqual({regla.idioma for regla in self.glosario.reglas}, set(config.IDIOMAS))

    def test_modismo_del_ejemplo_conserva_concordancia(self):
        texto, detecciones = self.glosario.normalizar("Las dos llegaron hechas polvo.", "es")
        self.assertEqual(texto, "Las dos llegaron muy cansadas.")
        self.assertEqual(detecciones[0].expresion, "hechas polvo")

    def test_no_toca_usos_literales(self):
        literales = {
            "es": ["Pon las pilas en el control remoto.", "Habló con mi padre.", "La cabra come pasto."],
            "en": ["The carpet is worn out.", "He broke his leg skiing."],
            "de": ["Das Auto ist kaputt.", "Das Schwein frisst."],
            "ro": ["Am un ochi albastru."],
        }
        for idioma, frases in literales.items():
            for frase in frases:
                with self.subTest(frase=frase):
                    self.assertEqual(self.glosario.normalizar(frase, idioma), (frase, []))

    def test_sin_falsos_positivos_en_validacion_y_prueba(self):
        # 3,000 oraciones reales x 4 idiomas: ninguna contiene estos modismos,
        # así que el glosario no debe cambiar la evaluación con BLEU/chrF.
        for nombre in ("validacion.tsv", "prueba.tsv"):
            ruta = config.RUTA_PROCESADOS / nombre
            with open(ruta, encoding="utf-8", newline="") as archivo:
                lector = csv.DictReader(archivo, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
                for fila in lector:
                    for idioma in config.IDIOMAS:
                        _, detecciones = self.glosario.normalizar(fila[idioma], idioma)
                        self.assertEqual(detecciones, [], f"{nombre} [{idioma}]: {fila[idioma]}")

    def test_regla_invalida_se_rechaza(self):
        with self.assertRaises(ValueError):
            Regla({"id": "x", "idioma": "es", "patron": "(", "reemplazo": "y"})
        with self.assertRaises(ValueError):
            Regla({"id": "x", "idioma": "es", "patron": "a", "reemplazo": "{inexistente}"})
        with self.assertRaises(ValueError):
            Regla({"id": "x", "idioma": "xx", "patron": "a", "reemplazo": "b"})


class PruebasMotorConGlosario(unittest.TestCase):
    def setUp(self):
        self.motor = MotorTraduccion()
        self.motor._info = InformacionModelo(estado="listo", fuente="simulado", dispositivo="cpu")
        # Simula el modelo: registra el texto que realmente recibiría.
        self.recibidos = []

        def generar(peticiones, perfil=None):
            textos = [self.motor._texto_para_modelo(t, o) for t, o, _d in peticiones]
            self.recibidos.extend(textos)
            return [f"{d}:{t}" for t, (_t, _o, d) in zip(textos, peticiones)]

        self.motor._generar_peticiones = Mock(side_effect=generar)

    def test_el_modelo_recibe_el_sentido(self):
        self.assertEqual(self.motor.traducir("Estoy hecho polvo.", "es", "en"), "en:Estoy muy cansado.")
        self.assertEqual(self.recibidos, ["Estoy muy cansado."])

    def test_detecta_modismos_para_mostrarlos(self):
        detecciones = self.motor.detectar_modismos("Estoy hecho polvo.", "es")
        self.assertEqual([d.sentido for d in detecciones], ["muy cansado"])

    def test_se_puede_desactivar_y_limpia_la_cache(self):
        self.motor.traducir("Estoy hecho polvo.", "es", "en")
        self.motor.usar_glosario = False
        self.assertEqual(self.motor.traducir("Estoy hecho polvo.", "es", "en"), "en:Estoy hecho polvo.")
        self.assertEqual(self.motor.detectar_modismos("Estoy hecho polvo.", "es"), [])


if __name__ == "__main__":
    unittest.main()
