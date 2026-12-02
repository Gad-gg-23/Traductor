---
library_name: transformers
pipeline_tag: translation
license: mit
base_model: facebook/m2m100_418M
language:
  - de
  - en
  - es
  - ro
tags:
  - m2m100
  - multilingual-translation
  - opus
---

# Cuatro Voces — M2M100 afinado

Modelo muchos-a-muchos para traducción directa entre alemán (`de`), inglés
(`en`), español (`es`) y rumano (`ro`). Es un afinamiento de
`facebook/m2m100_418M` con pares de TED2020 y Europarl obtenidos de OPUS.

## Uso

```python
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

repo = "GadiGG/traductor-escom"
tokenizer = M2M100Tokenizer.from_pretrained(repo)
model = M2M100ForConditionalGeneration.from_pretrained(repo)

tokenizer.src_lang = "es"
inputs = tokenizer("Hola, ¿cómo estás?", return_tensors="pt")
output = model.generate(
    **inputs,
    forced_bos_token_id=tokenizer.get_lang_id("en"),
    max_new_tokens=96,
)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

El repositorio de código incluye una interfaz gráfica local, CLI, preparación
de datos, evaluación y pruebas:
https://github.com/Gad-gg-23/Traductor

## Entrenamiento

- 12 direcciones equilibradas.
- 15,000 ejemplos por dirección; 180,000 en total.
- 2 épocas, lote efectivo 32.
- Longitud máxima de 96 subpalabras.
- Validación multi-paralela separada del entrenamiento.
- Transformers 5.21.0.

Los conteos exactos, semilla y versiones se guardan junto al modelo en
`metadata_entrenamiento.json`.

## Evaluación

El proyecto calcula BLEU y chrF sobre 2,000 oraciones multi-paralelas para las
12 direcciones, además de 24 recorridos completos de cuatro saltos. Los CSV y
`metadata_evaluacion.json` se generan con `python Traductor.py evaluar` y deben
publicarse junto con cada versión validada.

Promedio de BLEU/chrF por idioma de inicio sobre las 24 cadenas de cuatro
saltos (round-trip). La revisión actual es `c3da6b0`, afinada con 112 oraciones
de modismos; la anterior era `45c9f9e`, con 12:

| Idioma de inicio | BLEU `45c9f9e` | BLEU `c3da6b0` | chrF `45c9f9e` | chrF `c3da6b0` |
|---|---|---|---|---|
| de | 28.62 | 27.49 | 55.85 | 55.02 |
| en | 33.90 | 34.29 | 57.72 | 57.80 |
| es | 32.42 | 33.50 | 57.99 | 58.53 |
| ro | 24.68 | 24.31 | 52.84 | 52.72 |
| **Promedio** | **29.91** | **29.90** | **56.10** | **56.02** |

Agregar más modismos no degradó la traducción general: las diferencias por
idioma (±1 punto) están dentro del ruido de 100 oraciones por cadena.

Traducción directa de `c3da6b0` (2,000 oraciones por dirección):

| Origen | → de | → en | → es | → ro |
|---|---|---|---|---|
| de | — | 31.86 / 55.56 | 24.42 / 50.70 | 18.41 / 45.44 |
| en | 24.99 / 53.68 | — | 36.82 / 62.19 | 25.16 / 53.67 |
| es | 21.01 / 49.36 | 40.10 / 62.27 | — | 21.76 / 49.86 |
| ro | 20.50 / 48.45 | 34.64 / 58.10 | 28.32 / 54.18 | — |

(BLEU / chrF.)

El rumano rinde más bajo de forma consistente, esperable por tener menos datos
en OPUS para ese idioma. El detalle completo por dirección y por cadena está en
`resultados_directos.csv` y `resultados_cadenas.csv`, publicados junto al
modelo.

### Modismos (afinamiento dirigido)

**Revisión `45c9f9e` (publicada).** `data/modismos/modismos.tsv` tenía 12
oraciones (6 modismos × 2 variantes) con su equivalente real -no literal- en
los 4 idiomas, repetidas 30 veces durante el afinamiento. Resultado:

- **Modismos entrenados:** BLEU subió de ~19–30 a ~99–100 frente al modelo
  anterior. Es memorización esperada, pero también generaliza a frases nuevas
  con esos mismos modismos (p. ej. "El examen final fue pan comido" ->
  "piece of cake" / "Kinderspiel" / "floare la ureche").
- **Modismos held-out** (2 modismos nunca vistos en el afinamiento, evaluados
  en las 12 direcciones): la generalización es **parcial**. Cuando la frase de
  origen es semánticamente transparente, el modelo produce un equivalente real
  razonable (p. ej. alemán "ein Vermögen kosten" -> español "costó una
  fortuna"). Pero en la mayoría de direcciones todavía traduce el modismo
  palabra por palabra (p. ej. "un ojo de la cara" -> inglés literal "one eye on
  his face" en vez de "an arm and a leg").

**Revisión `c3da6b0` (actual).** El conjunto creció a 112 oraciones (57
modismos) con 8 repeticiones (~5.6 % del afinamiento), y el held-out a 7
modismos. Los equivalentes en alemán y rumano los redactó el equipo con apoyo
de IA; conviene que una persona nativa los revise.

- **Modismos entrenados:** BLEU subió de 24–33 (línea base `45c9f9e`, en
  `salidas/modismos_directos_antes.csv`) a **95–99** en las 12 direcciones.
- **Generalizan a frases nuevas.** Con las oraciones del glosario, que son
  distintas a las de entrenamiento, 41 modismos regresan intactos en las 6
  rutas y con el equivalente real en cada salto. Por ejemplo: "Ponte las
  pilas" -> "Reiß dich am Riemen" -> "Pull your socks up" -> "Pune-te serios
  pe treabă" -> "Ponte las pilas".
- **Confusiones nuevas:** el modelo mezcla "agotado" con "sin dinero" ("wiped
  out" -> "pleite" / "sin blanca") y "loco" con "de mal humor" ("einen Vogel
  haben" -> "cu capsa pusă"). Para esos modismos el glosario sigue activo.
- **Modismos held-out:** BLEU 17–35. La generalización a modismos nunca vistos
  sigue siendo parcial.

### Glosario de inferencia

Además del afinamiento, el sistema aplica `data/modismos/glosario.json` antes de
cada traducción. Cada modismo conocido se sustituye por su sentido literal, para
que el modelo traduzca el significado. Esto no cambia los pesos del modelo, y
las métricas BLEU/chrF de TED2020 no se alteran: las pruebas verifican que
ninguna regla toca las oraciones de validación y prueba.

De las 81 reglas, **40 están activas con `c3da6b0`**: son los modismos que el
modelo todavía no traduce bien en las 6 rutas ("hecho polvo", "meter la pata",
"como una cabra", "fix und fertig", los held-out...). Las otras **41 están
desactivadas** (`"activa": false`) porque el modelo ya las traduce por su
equivalente real; ahí el sentido literal estorbaba, e incluso invertía frases
("Ponte las pilas o vas a reprobar" -> "...no vas a reprobar"). Las reglas
desactivadas siguen probadas por si se cambia de modelo.

## Limitaciones

- Puede producir errores, omisiones o traducciones demasiado literales,
  especialmente en modismos que no estuvieron en el conjunto de afinamiento
  dirigido (ver sección Modismos).
- BLEU/chrF no garantizan equivalencia semántica.
- TED2020 y Europarl no representan todos los registros ni variedades de cada
  idioma.
- El rumano "nouă" ("nueva"/"nueve") es ambiguo para el modelo: se observó al
  menos un caso de confusión real (p. ej. "Mașina aceea nouă..." tradujo
  "nouă" como el número en vez del adjetivo). Es una limitación heredada del
  modelo base, no introducida por este afinamiento.
- Textos médicos, legales o de alto impacto requieren revisión humana.

## Licencia y fuentes

La arquitectura y pesos base se publican con licencia MIT. Los corpus proceden
de OPUS y conservan sus condiciones y atribuciones originales.
