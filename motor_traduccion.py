"""Núcleo robusto y reutilizable de inferencia.

Este módulo no importa PyTorch ni Transformers al cargarse. Así, la ayuda de
la CLI, las pruebas y la interfaz pueden arrancar y explicar qué dependencia
falta en vez de fallar con un traceback antes de mostrar información útil.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path
from typing import Iterable, Sequence

import config

LOGGER = logging.getLogger(__name__)

# (texto, idioma_origen, idioma_destino): una traducción individual pendiente.
Peticion = tuple[str, str, str]

_CLASE_FORZAR_IDIOMA = None


def _clase_forzar_idioma_por_fila():
    """Devuelve (creándola una sola vez) la versión por fila de ForcedBOS.

    ``forced_bos_token_id`` de Transformers fuerza el MISMO idioma destino en
    todo el lote, lo que obligaba a generar una dirección a la vez. Este
    procesador hace exactamente lo mismo que ``ForcedBOSTokenLogitsProcessor``
    (en el primer paso deja -inf en todo salvo el token del idioma destino),
    pero con un destino distinto por fila. Así, traducciones a idiomas
    diferentes comparten una sola llamada a ``generate`` sin cambiar cómo se
    puntúan los candidatos del beam search (a diferencia de pasar el token
    de idioma como prefijo del decodificador, que altera la penalización
    por longitud).
    """
    global _CLASE_FORZAR_IDIOMA
    if _CLASE_FORZAR_IDIOMA is None:
        from transformers import LogitsProcessor

        class ForzarIdiomaPorFila(LogitsProcessor):
            def __init__(self, ids_por_fila):
                # Forma (lote * num_beams, 1), en el dispositivo del modelo.
                self.ids_por_fila = ids_por_fila

            def __call__(self, input_ids, scores):
                if input_ids.shape[-1] != 1:
                    return scores
                forzado = scores.new_full(scores.shape, -math.inf)
                return forzado.scatter_(1, self.ids_por_fila, 0.0)

        _CLASE_FORZAR_IDIOMA = ForzarIdiomaPorFila
    return _CLASE_FORZAR_IDIOMA


class ErrorTraductor(RuntimeError):
    """Error esperado que puede mostrarse directamente a una persona."""


class ErrorConfiguracion(ErrorTraductor):
    """La instalación o un argumento no permiten continuar."""


class ErrorCargaModelo(ErrorTraductor):
    """No fue posible cargar un modelo válido."""


@dataclass(frozen=True)
class InformacionModelo:
    estado: str
    fuente: str | None = None
    revision: str | None = None
    dispositivo: str | None = None
    modelo_base: bool = False
    advertencia: str | None = None

    def como_dict(self) -> dict:
        return asdict(self)


def limpiar_texto(texto: str) -> str:
    if not isinstance(texto, str):
        raise ErrorConfiguracion("El texto debe ser una cadena de caracteres.")
    texto = texto.strip()
    if not texto:
        raise ErrorConfiguracion("Escribe una frase antes de traducir.")
    if "\x00" in texto:
        raise ErrorConfiguracion("El texto contiene un carácter nulo no permitido.")
    if len(texto) > config.MAX_CARACTERES_ENTRADA:
        raise ErrorConfiguracion(
            f"El texto supera el límite de {config.MAX_CARACTERES_ENTRADA:,} caracteres."
        )
    return texto


def validar_idioma(idioma: str, nombre: str = "idioma") -> str:
    if idioma not in config.IDIOMAS:
        permitidos = ", ".join(config.IDIOMAS)
        raise ErrorConfiguracion(f"{nombre} debe ser uno de: {permitidos}.")
    return idioma


def validar_direccion(origen: str, destino: str) -> tuple[str, str]:
    validar_idioma(origen, "El idioma de origen")
    validar_idioma(destino, "El idioma de destino")
    if origen == destino:
        raise ErrorConfiguracion("El idioma de destino debe ser diferente al de origen.")
    return origen, destino


def validar_orden(origen: str, orden: Sequence[str]) -> tuple[str, ...]:
    validar_idioma(origen, "El idioma de origen")
    otros = sorted(i for i in config.IDIOMAS if i != origen)
    orden_limpio = tuple(i.strip() for i in orden)
    if sorted(orden_limpio) != otros:
        raise ErrorConfiguracion(
            "La cadena debe incluir exactamente una vez los otros tres idiomas: "
            + ", ".join(otros)
            + "."
        )
    return orden_limpio


def validar_perfil(perfil: str | None) -> str:
    perfil = perfil or config.PERFIL_GENERACION_PREDETERMINADO
    if perfil not in config.PERFILES_GENERACION:
        raise ErrorConfiguracion(
            "El perfil de generación debe ser uno de: "
            + ", ".join(config.PERFILES_GENERACION)
            + "."
        )
    return perfil


def _modelo_local_completo(ruta: Path) -> bool:
    if not ruta.is_dir() or not (ruta / "config.json").is_file():
        return False
    pesos = (
        ruta / "model.safetensors",
        ruta / "pytorch_model.bin",
        ruta / "model.safetensors.index.json",
        ruta / "pytorch_model.bin.index.json",
    )
    return any(p.is_file() for p in pesos)


class MotorTraduccion:
    """Carga perezosa, validación y traducción segura para CLI, web y evaluación."""

    def __init__(
        self,
        permitir_modelo_base: bool = False,
        dispositivo: str = "auto",
        usar_glosario: bool | None = None,
    ):
        if dispositivo not in {"auto", "cpu", "cuda", "mps"}:
            raise ErrorConfiguracion("El dispositivo debe ser auto, cpu, cuda o mps.")
        self.permitir_modelo_base = permitir_modelo_base
        self.dispositivo_solicitado = dispositivo
        self._modelo = None
        self._tokenizer = None
        self._torch = None
        self._candado = threading.RLock()
        self._cache: OrderedDict[tuple[str, str, str, str], str] = OrderedDict()
        self._info = InformacionModelo(estado="sin_cargar")
        self._glosario = None
        self._usar_glosario = (
            config.USAR_GLOSARIO_MODISMOS if usar_glosario is None else bool(usar_glosario)
        )

    @property
    def informacion(self) -> InformacionModelo:
        return self._info

    @property
    def usar_glosario(self) -> bool:
        return self._usar_glosario

    @usar_glosario.setter
    def usar_glosario(self, valor: bool) -> None:
        with self._candado:
            if bool(valor) != self._usar_glosario:
                self._usar_glosario = bool(valor)
                self._cache.clear()  # las traducciones guardadas dependían del modo anterior

    def _obtener_glosario(self):
        if self._glosario is None:
            from glosario_modismos import Glosario

            try:
                self._glosario = Glosario.desde_archivo()
            except (OSError, ValueError) as error:
                raise ErrorConfiguracion(f"No se pudo leer el glosario de modismos: {error}") from error
        return self._glosario

    def detectar_modismos(self, texto: str, idioma: str) -> list:
        """Modismos del glosario presentes en `texto` (vacío si está desactivado)."""
        if not self._usar_glosario or idioma not in config.IDIOMAS or not isinstance(texto, str):
            return []
        return self._obtener_glosario().normalizar(texto, idioma)[1]

    def _texto_para_modelo(self, texto: str, idioma: str) -> str:
        if not self._usar_glosario:
            return texto
        return self._obtener_glosario().normalizar(texto, idioma)[0]

    @property
    def cargado(self) -> bool:
        return self._modelo is not None and self._tokenizer is not None

    def _elegir_dispositivo(self, torch) -> str:
        solicitado = self.dispositivo_solicitado
        if solicitado == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        if solicitado == "cuda" and not torch.cuda.is_available():
            raise ErrorConfiguracion("Se pidió CUDA, pero PyTorch no detecta una GPU CUDA.")
        if solicitado == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise ErrorConfiguracion("Se pidió MPS, pero PyTorch no detecta Apple Silicon compatible.")
        return solicitado

    @staticmethod
    def _importar_dependencias():
        try:
            # PyTorch emite una advertencia irrelevante en macOS al importar
            # utilidades de redirección que este proyecto no usa.
            logging.getLogger(
                "torch.distributed.elastic.multiprocessing.redirects"
            ).setLevel(logging.ERROR)
            import torch
            from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        except ImportError as error:
            raise ErrorConfiguracion(
                "Faltan dependencias de inferencia. Ejecuta: pip install -r requirements.txt"
            ) from error
        return torch, M2M100ForConditionalGeneration, M2M100Tokenizer

    def _cargar_desde(self, fuente, revision, es_base: bool):
        torch, clase_modelo, clase_tokenizer = self._importar_dependencias()
        dispositivo = self._elegir_dispositivo(torch)

        kwargs = {"revision": revision} if revision else {}
        tokenizer = clase_tokenizer.from_pretrained(fuente, **kwargs)

        # En CPU se conserva float32. En GPU/MPS, float16 reduce a la mitad la
        # memoria sin modificar los pesos guardados en disco.
        dtype = torch.float16 if dispositivo in {"cuda", "mps"} else torch.float32
        modelo = clase_modelo.from_pretrained(fuente, dtype=dtype, **kwargs)
        modelo.to(dispositivo)
        modelo.eval()
        modelo.config.use_cache = True
        if getattr(modelo, "generation_config", None) is not None:
            modelo.generation_config.use_cache = True

        self._torch = torch
        self._tokenizer = tokenizer
        self._modelo = modelo
        self._info = InformacionModelo(
            estado="listo",
            fuente=str(fuente),
            revision=revision,
            dispositivo=dispositivo,
            modelo_base=es_base,
        )

    def cargar(self) -> InformacionModelo:
        with self._candado:
            if self.cargado:
                return self._info

            self._info = InformacionModelo(estado="cargando")
            local = config.RUTA_MODELO_DIR
            anterior = config.RUTA_SALIDAS / "modelo_m2m100.anterior"
            if not local.exists() and _modelo_local_completo(anterior):
                LOGGER.warning("Recuperando modelo local anterior desde %s", anterior)
                os.replace(anterior, local)
            if local.exists() and not _modelo_local_completo(local):
                self._info = InformacionModelo(estado="error")
                raise ErrorCargaModelo(
                    f"Hay un modelo local incompleto en {local}. Elimínalo o vuelve a entrenarlo."
                )

            fuente = local if _modelo_local_completo(local) else config.HF_REPO_MODELO
            revision = None if fuente == local else config.HF_REVISION_MODELO
            try:
                self._cargar_desde(fuente, revision, es_base=False)
                return self._info
            except Exception as error:
                detalle = f"{type(error).__name__}: {error}"
                LOGGER.exception("No se pudo cargar el modelo afinado desde %s", fuente)
                if not self.permitir_modelo_base:
                    self._info = InformacionModelo(
                        estado="error", fuente=str(fuente), revision=revision, advertencia=detalle
                    )
                    raise ErrorCargaModelo(
                        "No se pudo cargar el modelo afinado. No se usó el modelo base para evitar "
                        f"resultados engañosos. Detalle: {detalle}"
                    ) from error

            try:
                self._cargar_desde(config.MODELO_BASE, revision=None, es_base=True)
                self._info = InformacionModelo(
                    **{
                        **self._info.como_dict(),
                        "advertencia": "Se usa el modelo base porque se autorizó explícitamente.",
                    }
                )
                return self._info
            except Exception as error:
                detalle = f"{type(error).__name__}: {error}"
                self._info = InformacionModelo(
                    estado="error", fuente=config.MODELO_BASE, modelo_base=True, advertencia=detalle
                )
                raise ErrorCargaModelo(f"Tampoco se pudo cargar el modelo base: {detalle}") from error

    def _generar_peticiones(
        self, peticiones: Sequence[Peticion], perfil: str | None = None
    ) -> list[str]:
        """Traduce peticiones que pueden mezclar idiomas de origen y destino.

        Optimizaciones sin cambiar el modelo ni los parámetros de generación:

        - Las peticiones se agrupan en lotes aunque vayan a idiomas distintos
          (idioma de origen al tokenizar e idioma destino forzado por fila).
        - Se ordenan por longitud antes de formar lotes: cada lote tiene
          entradas de tamaño parecido, se desperdicia menos relleno y las
          filas terminan de generar casi al mismo tiempo. El resultado se
          regresa en el orden original.
        """
        if not peticiones:
            return []
        perfil = validar_perfil(perfil)
        with self._candado:
            self.cargar()
            parametros = config.PERFILES_GENERACION[perfil]
            num_beams = parametros["num_beams"]
            tokenizer = self._tokenizer
            modelo = self._modelo
            torch = self._torch
            max_tokens = getattr(config, "MAX_TOKENS_ENTRADA", config.MAX_TOKENS)

            # Mismos ids que produce el tokenizador por lote: [__origen__] + texto + </s>.
            ids_entrada: list[list[int]] = []
            for texto, origen, _destino in peticiones:
                # Los modismos del glosario llegan al modelo ya como su sentido.
                texto = self._texto_para_modelo(texto, origen)
                tokenizer.src_lang = origen
                ids_entrada.append(
                    tokenizer(texto, truncation=True, max_length=max_tokens)["input_ids"]
                )
            ids_destino = [tokenizer.get_lang_id(destino) for _t, _o, destino in peticiones]

            orden = sorted(range(len(peticiones)), key=lambda i: len(ids_entrada[i]), reverse=True)
            salidas: list[str | None] = [None] * len(peticiones)
            forzar_idioma = _clase_forzar_idioma_por_fila()
            pad_id = tokenizer.pad_token_id

            with torch.inference_mode():
                for inicio in range(0, len(orden), config.TAMANO_LOTE_GENERACION):
                    indices = orden[inicio : inicio + config.TAMANO_LOTE_GENERACION]
                    largo = max(len(ids_entrada[i]) for i in indices)
                    # Relleno a la derecha, igual que el tokenizador de M2M100.
                    input_ids = torch.full((len(indices), largo), pad_id, dtype=torch.long)
                    mascara = torch.zeros((len(indices), largo), dtype=torch.long)
                    for fila, i in enumerate(indices):
                        n = len(ids_entrada[i])
                        input_ids[fila, :n] = torch.tensor(ids_entrada[i], dtype=torch.long)
                        mascara[fila, :n] = 1
                    destinos = torch.tensor(
                        [ids_destino[i] for i in indices], dtype=torch.long, device=modelo.device
                    ).repeat_interleave(num_beams).unsqueeze(1)

                    opciones_generacion = {
                        "forced_bos_token_id": None,
                        "logits_processor": [forzar_idioma(destinos)],
                        "max_length": config.LONGITUD_MAXIMA_GENERACION,
                        "num_beams": num_beams,
                        "no_repeat_ngram_size": config.NO_REPEAT_NGRAM_SIZE,
                        "use_cache": True,
                    }
                    if num_beams > 1:
                        opciones_generacion["early_stopping"] = True
                    generados = modelo.generate(
                        input_ids=input_ids.to(modelo.device),
                        attention_mask=mascara.to(modelo.device),
                        **opciones_generacion,
                    )
                    textos = tokenizer.batch_decode(generados, skip_special_tokens=True)
                    for i, texto in zip(indices, textos):
                        salidas[i] = texto.strip()
        return [salida or "" for salida in salidas]

    def _generar(
        self, textos: Sequence[str], origen: str, destino: str, perfil: str | None = None
    ) -> list[str]:
        """Compatibilidad: lote de una sola dirección."""
        return self._generar_peticiones([(texto, origen, destino) for texto in textos], perfil)

    def _traducir_con_cache(
        self, peticiones: Sequence[Peticion], perfil: str
    ) -> list[str]:
        """Resuelve peticiones ya validadas usando la caché LRU.

        Las que no están en caché (sin duplicados) se generan juntas en lote.
        """
        with self._candado:
            pendientes: list[Peticion] = []
            vistas: set[Peticion] = set()
            for peticion in peticiones:
                if (*peticion, perfil) not in self._cache and peticion not in vistas:
                    vistas.add(peticion)
                    pendientes.append(peticion)
            nuevas: dict[Peticion, str] = {}
            if pendientes:
                generadas = self._generar_peticiones(pendientes, perfil)
                if len(generadas) != len(pendientes) or any(not salida for salida in generadas):
                    raise ErrorTraductor("El modelo devolvió una traducción vacía.")
                nuevas = dict(zip(pendientes, generadas))

            resultados = []
            for peticion in peticiones:
                clave = (*peticion, perfil)
                if peticion in nuevas:
                    self._cache[clave] = nuevas[peticion]
                else:
                    self._cache.move_to_end(clave)
                resultados.append(self._cache[clave])
            while len(self._cache) > config.MAX_TRADUCCIONES_EN_CACHE:
                self._cache.popitem(last=False)
        return resultados

    def traducir(
        self, texto: str, origen: str, destino: str, perfil: str | None = None
    ) -> str:
        texto = limpiar_texto(texto)
        validar_direccion(origen, destino)
        perfil = validar_perfil(perfil)
        return self._traducir_con_cache([(texto, origen, destino)], perfil)[0]

    def traducir_lote(
        self,
        textos: Iterable[str],
        origen: str,
        destino: str,
        perfil: str | None = None,
    ) -> list[str]:
        validar_direccion(origen, destino)
        limpios = [limpiar_texto(texto) for texto in textos]
        if not limpios:
            return []
        salidas = self._generar_peticiones([(texto, origen, destino) for texto in limpios], perfil)
        if len(salidas) != len(limpios) or any(not salida for salida in salidas):
            raise ErrorTraductor("El modelo no devolvió una salida válida para cada entrada.")
        return salidas

    def traducir_cadena(
        self,
        texto: str,
        origen: str,
        orden: Sequence[str],
        perfil: str | None = None,
    ) -> list[dict[str, str]]:
        texto = limpiar_texto(texto)
        orden = validar_orden(origen, orden)
        pasos = [{"idioma": origen, "texto": texto}]
        idioma_actual, texto_actual = origen, texto
        for siguiente in (*orden, origen):
            texto_actual = self.traducir(texto_actual, idioma_actual, siguiente, perfil)
            idioma_actual = siguiente
            pasos.append({"idioma": idioma_actual, "texto": texto_actual})
        return pasos

    def traducir_todas_las_cadenas(
        self, texto: str, origen: str, perfil: str | None = None
    ) -> list[dict]:
        """Las seis rutas, avanzando un salto a la vez para todas juntas.

        Cada salto depende del anterior, pero los saltos de la MISMA
        profundidad son independientes: 3 + 6 + 6 + 6 = 21 traducciones se
        resuelven en 4 llamadas por lote en vez de 21 llamadas sucesivas.
        """
        texto = limpiar_texto(texto)
        validar_idioma(origen, "El idioma de origen")
        perfil = validar_perfil(perfil)
        otros = [idioma for idioma in config.IDIOMAS if idioma != origen]
        rutas = [(*orden, origen) for orden in permutations(otros)]

        # textos[prefijo] = texto tras recorrer los idiomas de `prefijo`.
        textos: dict[tuple[str, ...], str] = {(): texto}
        for profundidad in range(1, len(rutas[0]) + 1):
            prefijos = list(dict.fromkeys(ruta[:profundidad] for ruta in rutas))
            peticiones = [
                (textos[prefijo[:-1]], prefijo[-2] if len(prefijo) > 1 else origen, prefijo[-1])
                for prefijo in prefijos
            ]
            for prefijo, salida in zip(prefijos, self._traducir_con_cache(peticiones, perfil)):
                textos[prefijo] = salida

        return [
            {
                "orden": list(ruta[:-1]),
                "pasos": [{"idioma": origen, "texto": texto}]
                + [
                    {"idioma": ruta[profundidad - 1], "texto": textos[ruta[:profundidad]]}
                    for profundidad in range(1, len(ruta) + 1)
                ],
            }
            for ruta in rutas
        ]

    def calentar(self, perfil: str | None = None) -> None:
        """Carga el modelo y ejecuta una traducción mínima (sin caché).

        En GPU/MPS la primera generación compila kernels; hacerlo en segundo
        plano evita que la primera traducción real cargue con ese costo.
        """
        self._generar_peticiones([("Hola.", "es", "en")], perfil)
