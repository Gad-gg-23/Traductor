"""Capa de modismos en inferencia: traducir el sentido, no las palabras.

Un modelo de traducción de 418 M parámetros solo traduce bien los modismos
que vio durante el afinamiento (ver data/modismos/modismos.tsv); con uno
nuevo, como "estoy hecho polvo", traduce palabra por palabra ("I'm made of
dust") y en la ida y vuelta el sentido se pierde.

Este módulo aplica la técnica que la literatura recomienda para modelos
pequeños ("Translate Meanings, Not Just Words", Li et al., AAAI 2024):
antes de traducir, cada modismo conocido se sustituye por su SENTIDO en el
mismo idioma ("estoy hecho polvo" -> "estoy muy cansado"). El modelo traduce
entonces una frase literal, que sí sabe traducir, y el significado se
conserva en todos los saltos de la cadena.

Las reglas viven en data/modismos/glosario.json para que el equipo pueda
agregar modismos sin tocar código. No depende de PyTorch ni de Transformers.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import config

_MARCADOR = re.compile(r"\{(\w+)\}")
_INICIO_ORACION = re.compile(r"(?:^|[.!?¡¿:;]\s*|\n\s*)$")


@dataclass(frozen=True)
class Deteccion:
    """Un modismo encontrado en un texto y el sentido con que se sustituyó."""

    id: str
    idioma: str
    expresion: str
    sentido: str
    significado: str

    def como_dict(self) -> dict:
        return asdict(self)


class Regla:
    def __init__(self, datos: dict):
        for campo in ("id", "idioma", "patron", "reemplazo"):
            if not isinstance(datos.get(campo), str) or not datos[campo]:
                raise ValueError(f"Regla de modismo sin '{campo}': {datos!r}")
        self.id = datos["id"]
        self.idioma = datos["idioma"]
        if self.idioma not in config.IDIOMAS:
            raise ValueError(f"{self.id}: idioma desconocido {self.idioma!r}.")
        self.significado = datos.get("significado", "")
        # "activa": false deja la regla documentada y probada, pero no la
        # aplica: sirve cuando un afinamiento ya enseñó al modelo el
        # equivalente real de ese modismo y conviene dejar que lo use.
        self.activa = datos.get("activa", True)
        if not isinstance(self.activa, bool):
            raise ValueError(f"{self.id}: 'activa' debe ser true o false.")
        self.reemplazo = datos["reemplazo"]
        self.mapas = {
            grupo: {clave.casefold(): valor for clave, valor in tabla.items()}
            for grupo, tabla in datos.get("mapas", {}).items()
        }
        self.casos = [tuple(caso) for caso in datos.get("casos", [])]
        try:
            # Los límites de palabra se agregan aquí para que una regla nunca
            # coincida dentro de otra palabra ("padre" en "compadre").
            self.patron = re.compile(rf"(?<!\w)(?:{datos['patron']})(?!\w)", re.IGNORECASE)
        except re.error as error:
            raise ValueError(f"{self.id}: patrón inválido: {error}") from error

        grupos = set(self.patron.groupindex)
        usados = set(_MARCADOR.findall(self.reemplazo))
        if not usados <= grupos:
            raise ValueError(f"{self.id}: el reemplazo usa grupos inexistentes {sorted(usados - grupos)}.")
        if not set(self.mapas) <= grupos:
            raise ValueError(f"{self.id}: hay mapas para grupos inexistentes {sorted(set(self.mapas) - grupos)}.")

    def _sentido(self, coincidencia: re.Match, al_inicio: bool) -> str:
        def valor(marcador: re.Match) -> str:
            nombre = marcador.group(1)
            texto = coincidencia.group(nombre) or ""
            mapa = self.mapas.get(nombre)
            if mapa:
                return mapa.get(texto.casefold(), texto)
            if al_inicio and texto and coincidencia.start(nombre) == coincidencia.start():
                # Solo iba en mayúscula por abrir la oración ("Me importa..."):
                # al reordenar no debe quedar "No Me importa...".
                texto = texto[0].lower() + texto[1:]
            return texto

        sentido = _MARCADOR.sub(valor, self.reemplazo)
        # Un grupo opcional vacío no debe dejar espacios dobles.
        return re.sub(r" {2,}", " ", sentido).strip()

    def aplicar(self, texto: str) -> tuple[str, list[Deteccion]]:
        detecciones: list[Deteccion] = []

        def sustituir(coincidencia: re.Match) -> str:
            al_inicio = bool(_INICIO_ORACION.search(coincidencia.string[: coincidencia.start()]))
            sentido = self._sentido(coincidencia, al_inicio)
            if sentido and al_inicio:
                sentido = sentido[0].upper() + sentido[1:]
            detecciones.append(
                Deteccion(self.id, self.idioma, coincidencia.group(0), sentido, self.significado)
            )
            return sentido

        return self.patron.sub(sustituir, texto), detecciones


class Glosario:
    def __init__(self, reglas: list[Regla]):
        ids = [regla.id for regla in reglas]
        repetidos = sorted({i for i in ids if ids.count(i) > 1})
        if repetidos:
            raise ValueError("Hay reglas de modismos con id repetido: " + ", ".join(repetidos))
        self.reglas = reglas
        self._por_idioma = {
            idioma: [regla for regla in reglas if regla.idioma == idioma and regla.activa]
            for idioma in config.IDIOMAS
        }

    @classmethod
    def desde_archivo(cls, ruta: Path | None = None) -> "Glosario":
        ruta = Path(ruta or config.RUTA_GLOSARIO_MODISMOS)
        with open(ruta, encoding="utf-8") as archivo:
            datos = json.load(archivo)
        return cls([Regla(regla) for regla in datos.get("reglas", [])])

    def normalizar(self, texto: str, idioma: str) -> tuple[str, list[Deteccion]]:
        """Sustituye cada modismo conocido de `idioma` por su sentido."""
        detecciones: list[Deteccion] = []
        for regla in self._por_idioma.get(idioma, []):
            texto, encontradas = regla.aplicar(texto)
            detecciones.extend(encontradas)
        return texto, detecciones
