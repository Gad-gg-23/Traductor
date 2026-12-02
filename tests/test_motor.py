import unittest
from unittest.mock import Mock

from motor_traduccion import (
    ErrorConfiguracion,
    ErrorTraductor,
    InformacionModelo,
    MotorTraduccion,
    limpiar_texto,
    validar_direccion,
    validar_orden,
    validar_perfil,
)


class PruebasValidacion(unittest.TestCase):
    def test_limpia_bordes_sin_destruir_contenido(self):
        self.assertEqual(limpiar_texto("  Hola\nmundo  "), "Hola\nmundo")

    def test_rechaza_texto_vacio(self):
        with self.assertRaises(ErrorConfiguracion):
            limpiar_texto("   ")

    def test_rechaza_misma_direccion(self):
        with self.assertRaises(ErrorConfiguracion):
            validar_direccion("es", "es")

    def test_valida_los_tres_idiomas_de_cadena(self):
        self.assertEqual(validar_orden("es", ["en", "ro", "de"]), ("en", "ro", "de"))
        with self.assertRaises(ErrorConfiguracion):
            validar_orden("es", ["en", "en", "de"])

    def test_valida_perfil_de_velocidad(self):
        self.assertEqual(validar_perfil(None), "equilibrada")
        with self.assertRaises(ErrorConfiguracion):
            validar_perfil("inventada")


class PruebasMotorSinModelo(unittest.TestCase):
    def setUp(self):
        self.motor = MotorTraduccion()
        self.motor._generar_peticiones = Mock(
            side_effect=lambda peticiones, perfil=None: [f"{destino}:{t}" for t, _o, destino in peticiones]
        )
        self.motor._info = InformacionModelo(estado="listo", fuente="simulado", dispositivo="cpu")

    def test_traduccion_directa(self):
        self.assertEqual(self.motor.traducir("Hola", "es", "en"), "en:Hola")

    def test_cadena_incluye_original_y_regreso(self):
        pasos = self.motor.traducir_cadena("Hola", "es", ["en", "ro", "de"])
        self.assertEqual([p["idioma"] for p in pasos], ["es", "en", "ro", "de", "es"])
        self.assertEqual(len(pasos), 5)

    def test_rechaza_salida_vacia(self):
        self.motor._generar_peticiones = Mock(return_value=[""])
        with self.assertRaises(ErrorTraductor):
            self.motor.traducir("Hola", "es", "en")

    def test_seis_rutas_reutilizan_primeros_saltos(self):
        cadenas = self.motor.traducir_todas_las_cadenas("Hola", "es", "rapida")
        self.assertEqual(len(cadenas), 6)
        # 3 + 6 + 6 + 6 = 21 traducciones únicas, agrupadas en un lote por salto.
        llamadas = self.motor._generar_peticiones.call_args_list
        self.assertEqual([len(llamada.args[0]) for llamada in llamadas], [3, 6, 6, 6])

    def test_seis_rutas_equivalen_a_seis_cadenas(self):
        todas = self.motor.traducir_todas_las_cadenas("Hola", "es", "rapida")
        for ruta in todas:
            self.assertEqual(ruta["pasos"], self.motor.traducir_cadena("Hola", "es", ruta["orden"], "rapida"))
        self.assertEqual(
            [ruta["orden"] for ruta in todas],
            [["de", "en", "ro"], ["de", "ro", "en"], ["en", "de", "ro"],
             ["en", "ro", "de"], ["ro", "de", "en"], ["ro", "en", "de"]],
        )

    def test_cache_evita_regenerar(self):
        self.motor.traducir_todas_las_cadenas("Hola", "es", "rapida")
        llamadas = self.motor._generar_peticiones.call_count
        self.motor.traducir_cadena("Hola", "es", ["en", "ro", "de"], "rapida")
        self.assertEqual(self.motor._generar_peticiones.call_count, llamadas)

    def test_lote_conserva_orden(self):
        textos = ["uno", "una frase bastante larga", "dos"]
        self.assertEqual(self.motor.traducir_lote(textos, "es", "de"), [f"de:{t}" for t in textos])


if __name__ == "__main__":
    unittest.main()
