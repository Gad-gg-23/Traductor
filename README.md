# Cuatro Voces — traductor multilingüe

Traductor local para **español, inglés, rumano y alemán** construido sobre
`facebook/m2m100_418M`. Un solo modelo cubre las 12 direcciones y puede recorrer
los otros tres idiomas en cualquier orden antes de volver al original.

```text
es → en → ro → de → es
ro → de → es → en → ro
```

Incluye interfaz gráfica, CLI, preparación reproducible de OPUS, entrenamiento
reanudable, evaluación BLEU/chrF, diagnóstico y pruebas automatizadas.

## Probar el traductor

Se recomienda Python 3.10–3.13 y al menos 4 GB libres. El primer uso descarga el
modelo afinado (~1.94 GB); después queda en la caché de Hugging Face.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python Traductor.py diagnostico
python Traductor.py interfaz
```

La interfaz se abre en `http://127.0.0.1:7860` y ofrece:

- traducción directa entre dos idiomas;
- una cadena en el orden elegido;
- comparación de las seis rutas posibles;
- perfiles rápido, equilibrado y máxima calidad;
- estado verificable del modelo cargado;
- ejecución local sin enviar el texto a una API externa.

Para iniciar sin abrir automáticamente el navegador:

```bash
python Traductor.py interfaz --no-abrir
```

Al iniciar, la interfaz carga y calienta el modelo en segundo plano, de modo que
la primera traducción no espera la carga. Para desactivarlo: `--sin-precarga`.

## Uso por terminal

```bash
# Directa
python Traductor.py predecir --texto "Hola, ¿cómo estás?" --origen es --destino en

# es → en → ro → de → es
python Traductor.py predecir --texto "Hola, ¿cómo estás?" --origen es --cadena en,ro,de

# Las seis permutaciones
python Traductor.py predecir --texto "Hola, ¿cómo estás?" --origen es --todas-las-cadenas

# Menor latencia en CPU
python Traductor.py predecir --texto "Hola" --origen es --destino ro --perfil rapida

# Salida estructurada
python Traductor.py predecir --texto "Hola" --origen es --destino de --json

# Modelo, revisión y dispositivo realmente cargados
python Traductor.py predecir --info-modelo
```

El programa **no sustituye silenciosamente** el modelo afinado por el modelo
base. Si se desea aceptar esa degradación de calidad, debe autorizarse de forma
explícita con `--permitir-modelo-base`.

El perfil predeterminado usa dos candidatos. `--perfil rapida` usa generación
greedy y es especialmente útil para las cadenas; `--perfil maxima` usa cinco
candidatos y puede ser varias veces más lento. Las seis rutas reutilizan los
primeros saltos compartidos (21 traducciones en vez de 24) y, como los saltos de
una misma profundidad son independientes, se generan juntos en lote: 4 llamadas
al modelo en vez de 21. Cada fila del lote conserva su propio idioma de origen y
de destino, así que el resultado es el mismo que traducir una por una (idéntico
en CPU; en GPU/MPS con float16 puede variar alguna palabra por redondeo).

## Diagnóstico

```bash
python Traductor.py diagnostico                 # dependencias, datos y modelo remoto
python Traductor.py diagnostico --cargar-modelo # prueba también los pesos completos
python Traductor.py diagnostico --json          # utilizable desde scripts/CI
```

El diagnóstico revisa versiones, espacio disponible, forma de los TSV y la
revisión inmutable del modelo en Hugging Face.

## Datos y entrenamiento

Los corpus provienen de [OPUS](https://opus.nlpl.eu): TED2020 v1 y Europarl v8.
No se guardan en Git porque ocupan aproximadamente 2.6 GB extraídos.

```bash
python Traductor.py descargar
python Traductor.py preparar
```

La descarga usa reintentos, archivos temporales, validación de tamaño y CRC del
ZIP. Los archivos definitivos solo se reemplazan cuando la extracción termina
correctamente. La preparación también escribe de forma atómica: un corte no
destruye conjuntos válidos anteriores.

### Limpieza

- normalización Unicode NFC y de espacios;
- descarte de vacíos, textos demasiado largos, relaciones de longitud
  sospechosas y pares sin traducir;
- deduplicación por corpus/par;
- validación y prueba multi-paralelas mediante pivote inglés;
- exclusión de las 3,000 oraciones de evaluación de todos los pares de
  entrenamiento.

| Archivo | Contenido |
|---|---|
| `entrenamiento.tsv` | 4.18 M pares aproximados; se regenera localmente |
| `validacion.tsv` | 1,000 oraciones en los cuatro idiomas |
| `prueba.tsv` | 2,000 oraciones en los cuatro idiomas |
| `resumen.json` | conteos y SHA-256 de los conjuntos de evaluación |

### Afinamiento

El entrenamiento está pensado para GPU en
[`colab/Traductor_Colab.ipynb`](colab/Traductor_Colab.ipynb):

```bash
python Traductor.py entrenar
```

- muestreo de reservorio: no carga el TSV de 1.1 GB completo en RAM;
- 15,000 ejemplos por dirección, 180,000 en total;
- tokenización por dirección y en fragmentos de 1,000;
- precisión mixta en CUDA y gradient checkpointing;
- checkpoint por época y reanudación automática;
- selección del menor `eval_loss`;
- guardado transaccional del modelo y metadatos de versiones.

Para conservar checkpoints en Google Drive u otra ubicación persistente:

```bash
export TRADUCTOR_SALIDAS=/ruta/persistente/salidas
python Traductor.py entrenar
```

El tiempo real depende de la GPU y puede ser considerable; no se debe asumir
que 180,000 ejemplos terminarán en pocos minutos.

## Evaluación

```bash
python Traductor.py evaluar
```

Genera atómicamente:

- `salidas/resultados_directos.csv`: BLEU y chrF para las 12 direcciones;
- `salidas/resultados_cadenas.csv`: 24 cadenas, BLEU, chrF y coincidencia exacta;
- `salidas/metadata_evaluacion.json`: modelo/revisión, semilla y tamaño de muestra.

BLEU y chrF miden coincidencia textual, no equivalencia semántica perfecta. Para
una entrega importante se deben conservar estos resultados y complementarlos
con revisión humana de una muestra por dirección.

## Reproducibilidad del modelo

El modelo compartido es
[`GadiGG/traductor-escom`](https://huggingface.co/GadiGG/traductor-escom). El
código fija una revisión concreta en `config.HF_REVISION_MODELO`; una subida
nueva no altera silenciosamente resultados anteriores.

Transformers está fijado a **5.21.0**, la versión con la que se publicó el
artefacto actual. El tokenizador guardado por esa versión no es compatible con
Transformers 4.x; por eso no se debe relajar esa restricción sin ejecutar todas
las pruebas y volver a validar el modelo.

## Pruebas

```bash
python -m compileall -q -x '(^|/)(\.venv|\.git)/' .
python -m unittest discover -v
```

Las pruebas cubren validación de entradas, cadenas, muestreo balanceado, API de
la interfaz y enrutamiento de la CLI. GitHub Actions las ejecuta en Python 3.11
y 3.12.

## Estructura

```text
Traductor.py              entrada única
motor_traduccion.py       carga segura, dispositivos e inferencia
interfaz.py               servidor web local
web/                      interfaz HTML/CSS/JS offline
descargar_datos.py        descarga transaccional de OPUS
preparar_datos.py         limpieza y particiones
muestreo.py               muestreo de reservorio
entrenar.py               afinamiento y checkpoints
evaluar.py                BLEU/chrF directo y round-trip
modismos.py               pares modismo->equivalente para el afinamiento
glosario_modismos.py      modismos -> su sentido antes de traducir (inferencia)
evaluar_modismos.py       compara modismos antes/después y generalización
data/modismos/            modismos.tsv (entrenamiento), _heldout.tsv (generalización)
                          y glosario.json (reglas de inferencia)
diagnostico.py            verificación de instalación
tests/                    pruebas automatizadas
```

### Modismos (`modismos.py`, `evaluar_modismos.py`)

TED2020 y Europarl casi no enseñan "modismo -> equivalente real": enseñan
traducción general, así que el modelo tiende a traducir modismos palabra por
palabra. `data/modismos/modismos.tsv` tiene 112 oraciones (57 modismos, casi
todos con 2 variantes). Cada una lleva el **equivalente real** en los 4 idiomas,
no la traducción literal:

```text
es  Estoy hecho polvo.          en  I'm wiped out.
de  Ich bin fix und fertig.     ro  Sunt frânt de oboseală.
```

`entrenar.py` repite el conjunto `config.REPETICIONES_MODISMOS` veces (8), así
que suma ~5.6 % de los ejemplos del afinamiento. Ese peso basta para aprenderlos
sin desplazar la traducción general. Una prueba impide que pase del 10 %.

`data/modismos/modismos_heldout.tsv` tiene 7 modismos **nunca usados en el
afinamiento** ("pagar los platos rotos", "hacerse el loco", "consultar con la
almohada"...) para medir generalización real y no solo memorización. Las pruebas
verifican que no compartan concepto ni oración con el entrenamiento. Después de
reentrenar, corre:

```bash
python Traductor.py evaluar-modismos
```

y compara `modismos_directos_antes.csv` contra `modismos_directos_despues.csv`
(memorización). El archivo "antes" se generó con el modelo actual (revisión
`45c9f9e`) sobre las mismas 112 oraciones, así que la comparación es directa.
Revisa también `modismos_heldout_revision.csv` a mano (generalización
honesta: BLEU/chrF no bastan para juzgar un modismo nunca visto).

### Glosario de modismos en inferencia (`glosario_modismos.py`)

El afinamiento solo enseña bien los modismos que vio. Con uno nuevo, como
"Estoy hecho polvo", el modelo traducía "I'm made from dust" y la ida y vuelta
regresaba como "Estoy hecha de polvo". Para que **el sentido no cambie**, antes
de cada salto el texto pasa por `data/modismos/glosario.json`, donde cada
modismo conocido se sustituye por lo que significa, en el mismo idioma:

```text
Estoy hecho polvo.  ->  Estoy muy cansado.  ->  I'm very tired. -> ... -> Estoy muy cansado.
```

Es la técnica que la literatura recomienda para modelos pequeños: traducir el
significado y no las palabras (Li et al., *Translate Meanings, Not Just Words:
IdiomKB*, AAAI 2024).

- Hay 81 reglas en español (incluye mexicanismos como "me vale", "chido" y
  "reprobar"), inglés, alemán y rumano. Con el modelo `c3da6b0` hay 40 activas;
  las demás están desactivadas porque el modelo ya las traduce bien.
- Las reglas reconocen conjugaciones y concordancias ("hecha polvo",
  "metiste la pata", "Échame una mano") y respetan los usos literales ("Pon
  las pilas en el control remoto").
- La interfaz, la CLI y la respuesta JSON indican qué modismo se detectó y
  qué sentido se usó.
- Los 6 modismos de `modismos.tsv` **no** están en el glosario, porque el
  modelo afinado ya los traduce por su equivalente real ("pan comido" ->
  "piece of cake").
- Para comparar contra el modelo solo, agrega `--sin-glosario` a `predecir` o
  a `interfaz`.

**Después de reentrenar.** Mientras una regla esté activa, el modelo recibe el
sentido ("estoy muy cansado") y no el modismo. Así el significado está
garantizado, pero el resultado no es idiomático. Revisa
`modismos_glosario_revision.csv`: si el modelo nuevo ya traduce un modismo por
su equivalente real en todas las direcciones (columnas `*_sin_glosario`), pon
`"activa": false` en esa regla para que el modelo use el equivalente ("I'm wiped
out"). La regla sigue probada y se puede reactivar si se cambia de modelo.

Para agregar un modismo, añade una regla al JSON con `patron` (expresión
regular), `reemplazo` y al menos un caso `[entrada, salida esperada]`.
`python -m unittest` verifica todos los casos y que ninguna regla altere las
3,000 oraciones de validación y prueba. Después revisa la ida y vuelta real con
`python Traductor.py evaluar-modismos` (`modismos_glosario_revision.csv`). El
sentido se elige probándolo en las 4 direcciones, porque este modelo invierte
algunas frases: con "mala suerte" llegó a regresar "suerte".

## Límites conocidos

- Ningún traductor automático garantiza traducciones perfectas.
- En CPU, cargar y generar con un modelo de ~484 M parámetros puede ser lento.
- Las seis cadenas realizan 24 traducciones y son mucho más costosas que una
  traducción directa.
- El contenido legal, médico o académico crítico requiere revisión humana.
- Los modismos que no están ni en `modismos.tsv` ni en `glosario.json` se
  siguen traduciendo literalmente en la mayoría de direcciones. Ninguna lista
  es exhaustiva: cada modismo nuevo debe agregarse y probarse.
- El sentido que usa el glosario no siempre conserva el género ("está como
  una cabra" -> "está completamente loco") ni el tono coloquial del original.
- El rumano "nouă" ("nueva"/"nueve") es ambiguo para el modelo y puede
  confundirse con el número; es una limitación heredada del modelo base.
