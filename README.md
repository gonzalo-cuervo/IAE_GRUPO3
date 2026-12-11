# IAE_GRUPO3 — TP final: competencia de compresión (CIFAR-100 → ESP32-S3)

Trabajo práctico final de **Inteligencia Artificial Embebida** (CEIA / CESE, edición a25).

El objetivo es comprimir un clasificador de CIFAR-100 (partiendo de una ResNet-56) hasta que entre en un **ESP32-S3 sin PSRAM** (~300 KB de SRAM interna disponible y lectura desde flash), cumpliendo los niveles **Bronce, Plata y Oro** y minimizando el **score de competencia**. Todas las métricas oficiales se miden en CPU con [`evaluar.py`](evaluar.py) (`int8` simulado con `esp-ppq`). El enunciado completo está en [`ENUNCIADO.md`](ENUNCIADO.md).

## Requisitos por nivel y score

| Nivel  | Pesos (`.espdl`) | Pico de activaciones | MACs   | Accuracy int8 |
|--------|-----------------:|---------------------:|-------:|--------------:|
| Bronce | ≤ 160 KB         | ≤ 32 KB              | ≤ 30 M | ≥ 63 %        |
| Plata  | ≤ 128 KB         | ≤ 24 KB              | ≤ 8 M  | ≥ 62 %        |
| Oro    | ≤ 64 KB          | ≤ 16 KB              | ≤ 2 M  | ≥ 52 %        |

`score = ½ · (pesos / pesos_baseline) + ½ · (MACs / MACs_baseline)`. Menor es mejor (el baseline vale `1.0000`) y compiten los modelos que cumplen la fila completa de **Bronce**.

## Resumen de entregables finales

| Archivo entregado | Corrida (`salidas/`) | Técnica principal | Test float | Test int8 | Pesos `.espdl` | MACs | Pico RAM | Niveles cumplidos | Compite | **Score** |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `bronce.onnx`, `plata.onnx` | `bronce_poda_unif_p35_r2` | `bronce_dws` + KD (α 0.9, T 4) + **poda estructurada iterativa (-25 % canales, r2) + FT con KD** | 65.19 % | **63.31 %** | **90.0 KB** | **2.75 M** | **20.0 KB** | **Bronce, Plata** | **sí** | **`0.0584`** |
| `oro.onnx` | `oro_dws_kd_a05_t2_e200` | `oro_dws` (stem stride 2 + 4 DWS) + KD suave (α 0.5, T 2) | 54.52 % | **53.46 %** | **47.8 KB** | **0.94 M** | **12.0 KB** | **Oro** | no | `0.0289` |

- **Reducción total del modelo competidor (`bronce.onnx` / `plata.onnx`) respecto al baseline ResNet-56:**
  - **Pesos `.espdl`:** `949.0 KB → 90.0 KB` (**10.5× más chico**, -90.5 %)
  - **MACs:** `125.75 M → 2.75 M` (**45.7× menos operaciones**, -97.8 %)
  - **Pico de activaciones:** `48.0 KB → 20.0 KB` (**2.4× menos RAM**, con `4 KB` de margen bajo el tope de Plata y `12 KB` bajo Bronce)
  - **Score oficial:** `1.0000 → 0.0584` (y mejora un **23.9 %** adicional sobre el mejor modelo sin poda, `0.0767`)

---

## Punto de partida: diagnóstico del baseline ResNet-56

Al medir `baseline_resnet56.onnx` con `evaluar.py` en CPU se reproducen los valores de referencia: **859 492 parámetros**, **949.0 KB** de `.espdl` (ya en `int8`), **125.75 M MACs**, **48.0 KB** de pico de activaciones, **72.06 %** float y **71.83 %** `int8`.

No cumple ningún nivel por tres motivos estructurales:
1. **Pico de activaciones (48 KB en `/features/features.1/c2/c2.0/Conv`):** en el primer stage a resolución `32×32`, un bloque residual `Basic` mantiene vivos en simultáneo la entrada del atajo, la salida intermedia y la salida de la segunda convolución (`3 × 32 × 32 × 16 B = 48 KB`).
2. **MACs (125.75 M):** las convoluciones densas `3×3` a `32×32` y `16×16` concentran la mayor parte del cómputo.
3. **Pesos (949.0 KB):** excede casi **6×** el límite de Bronce (`160 KB`) y **15×** el de Oro (`64 KB`), además del overhead fijo de metadatos por capa del formato `.espdl`.

---

## Resultados experimentales completos

Todas las métricas provienen de `evaluar.py` en **CPU** (archivos oficiales en `salidas/*.eval.json` y tabla consolidada en [`salidas/experimentos.csv`](salidas/experimentos.csv)). La selección de época y de hiperparámetros se hizo exclusivamente por **Val float** (5 000 imágenes del split fijo de `datos.py`); el conjunto de test (10 000 imágenes) sólo lo tocó `evaluar.py`. `"Params"` reporta los parámetros contados por `evaluar.py` tras simplificar el grafo ONNX (`BatchNorm` plegada).

| ID | Corrida (`salidas/`) | Origen / técnica | Params | Val float | Test float | Test int8 | Pesos | MACs | Pico | Niveles | Score |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | `baseline_resnet56` | ResNet-56 provista (referencia y *teacher*) | 859 492 | — | 72.06 % | 71.83 % | 949.0 KB | 125.75 M | 48.0 KB | ninguno | 1.0000 |
| 1 | `bronce_dws_grande_e200` | NAS DWS ancho (9 bloques hasta 176 ch), sin KD | 125 652 | 67.92 % | 66.46 % | 65.18 % | 151.2 KB | 6.06 M | 24.0 KB | Bronce | 0.1037 |
| 2 | `bronce_ir_e200` | NAS Inverted Residual (MobileNetV2), sin KD | 113 684 | 65.46 % | 64.95 % | 63.58 % | 141.2 KB | 4.36 M | 24.0 KB | Bronce | 0.0917 |
| 3 | `bronce_dws_e200` | NAS DWS (stem 32×32 + 8 DWS hasta 192 ch), sin KD | 109 476 | 66.60 % | 65.81 % | 64.56 % | 132.4 KB | 4.34 M | 24.0 KB | Bronce | 0.0870 |
| 4 | `bronce_dws_kd_a09_t4_e200` | id. 3 + KD (α 0.9, T 4) | 109 476 | 68.42 % | 67.16 % | 65.01 % | 132.4 KB | 4.34 M | 24.0 KB | Bronce | 0.0870 |
| 5 | `plata_dws_e200` | NAS DWS angosto (hasta 160 ch), sin KD | 91 556 | 65.84 % | 64.65 % | 62.83 % | 114.7 KB | 4.10 M | 24.0 KB | Plata | 0.0767 |
| 6 | `plata_dws_kd_a09_t4_e200` | id. 5 + KD (α 0.9, T 4) | 91 556 | 67.78 % | 67.24 % | 65.43 % | 114.7 KB | 4.10 M | 24.0 KB | Bronce, Plata | 0.0767 |
| 7 | `plata_poda_unif_p30_r1` | Poda iter. uniforme sobre id. 6 — ronda 1 (-11 %, 40 ép. KD) | 75 140 | 66.84 % | 66.30 % | 64.93 % | 98.4 KB | 3.41 M | 22.0 KB | Bronce, Plata | 0.0654 |
| 8 | `plata_poda_unif_p30_r2` | Poda iter. uniforme sobre id. 6 — ronda 2 (-21 %, 40 ép. KD) | 61 552 | 64.66 % | 63.80 % | 61.67 % | 84.8 KB | 2.75 M | 20.0 KB | ninguno | 0.0556 |
| 9 | `plata_poda_unif_p30_r3` | Poda iter. uniforme sobre id. 6 — ronda 3 (-30 %, 40 ép. KD) | 50 224 | 63.30 % | 62.98 % | 58.63 % | 73.3 KB | 2.35 M | 20.0 KB | ninguno | 0.0480 |
| 10 | `plata_poda_oneshot_p30` | Poda *one-shot* uniforme sobre id. 6 (-30 %, 60 ép. KD) | 50 224 | 62.88 % | 62.42 % | 60.07 % | 73.3 KB | 2.35 M | 20.0 KB | ninguno | 0.0480 |
| 11 | `plata_poda_glob_p30_r1` | Poda iter. global sobre id. 6 — ronda 1 (-11 %, 40 ép. KD) | 73 028 | 66.40 % | 66.03 % | 64.62 % | 96.3 KB | 3.53 M | 22.0 KB | Bronce, Plata | 0.0648 |
| 12 | `plata_poda_glob_p30_r2` | Poda iter. global sobre id. 6 — ronda 2 (-21 %, 40 ép. KD) | 57 352 | 64.12 % | 63.83 % | 60.75 % | 80.6 KB | 3.06 M | 22.0 KB | ninguno | 0.0546 |
| 13 | `plata_poda_glob_p30_r3` | Poda iter. global sobre id. 6 — ronda 3 (-30 %, 40 ép. KD) | 47 008 | 62.10 % | 62.01 % | 59.63 % | 70.1 KB | 2.60 M | 21.0 KB | ninguno | 0.0473 |
| 14 | `bronce_poda_unif_p35_r1` | Poda iter. uniforme sobre id. 4 — ronda 1 (-13 %, 40 ép. KD) | 86 460 | 66.84 % | 66.70 % | 64.78 % | 109.7 KB | 3.42 M | 20.0 KB | Bronce, Plata | 0.0714 |
| 15 | **`bronce_poda_unif_p35_r2`** | **Poda iter. uniforme sobre id. 4 — ronda 2 (-25 %, 40 ép. KD)** | **66 876** | **65.26 %** | **65.19 %** | **63.31 %** | **90.0 KB** | **2.75 M** | **20.0 KB** | **Bronce, Plata** | **`0.0584`** |
| 16 | `bronce_poda_unif_p35_r3` | Poda iter. uniforme sobre id. 4 — ronda 3 (-35 %, 40 ép. KD) | 53 168 | 63.62 % | 63.13 % | 59.77 % | 76.1 KB | 2.27 M | 20.0 KB | ninguno | 0.0491 |
| 17 | `oro_dws_e200` | NAS Oro (stem stride 2 + 4 DWS hasta 128 ch), sin KD | 34 516 | 53.12 % | 53.46 % | 52.46 % | 47.8 KB | 0.94 M | 12.0 KB | Oro | 0.0289 |
| 18 | **`oro_dws_kd_a05_t2_e200`** | **id. 17 + KD suave (α 0.5, T 2)** | **34 516** | **54.60 %** | **54.52 %** | **53.46 %** | **47.8 KB** | **0.94 M** | **12.0 KB** | **Oro** | **`0.0289`** |

### Frontera de Pareto (Accuracy `int8` vs Score)

![Frontera de Pareto — IAE Grupo 3](salidas/pareto.png)

---

## Camino recorrido y análisis de técnicas

### 1. Diseño de arquitectura compacta (NAS manual + chequeo estático)
Antes de gastar GPU diseñamos familias compactas con `modelos.construir` (`configs/*.json`) y medimos pesos reales de `.espdl`, MACs y pico sobre el ONNX sin entrenar (ya que el tamaño del `.espdl` no depende del valor numérico de los pesos):
- **Convoluciones Depthwise Separable (`DWS`, MobileNetV1) sin rama residual:** al eliminar el atajo residual, cada capa mantiene vivos sólo entrada y salida (2 buffers en lugar de 3), bajando el pico de `48 KB` a `20–24 KB`.
- **Resolución espacial temprana:** `stem` de `16` canales a `32×32` bajando de inmediato con `stride 2` a `16×16`; los canales anchos (`96–192`) recién aparecen en `8×8` y `4×4`, donde los tensores pesan pocos bytes y aportan pocos MACs. Para **Oro**, el `stem` usa directamente `stride 2` (`16×16` desde la primera capa), bajando el pico a `12.0 KB` y los MACs a `0.94 M`.
- **`DWS` vs `Inverted Residual (IR)`:** a parámetros y MACs similares (`id. 3` vs `id. 2`), `DWS` logró **+0.98 puntos `int8`** (`64.56 %` vs `63.58 %`) y pesó **8.8 KB menos** en `.espdl` (`132.4 KB` vs `141.2 KB`) porque cada capa extra en `.espdl` paga ~1.4 KB fijos de metadatos y biases. Por la misma razón descartamos agregar un `head` `1×1`.

### 2. Knowledge Distillation desde el baseline
Entrenar con pérdida de Hinton (`α · T² · KL + (1 − α) · CE`) usando `baseline_resnet56.pth` como *teacher* mejoró consistentemente todas las arquitecturas sin alterar un solo byte ni MAC:
- En modelos medianos (`plata_dws`, `id. 5 → 6`), KD (`α = 0.9, T = 4`) subió la accuracy `int8` **+2.60 puntos** (`62.83 % → 65.43 %`), haciendo que un modelo diseñado para Plata superara también el umbral de `63 %` de Bronce.
- En el modelo muy chico de Oro (`oro_dws`, `id. 17 → 18`), por el *capacity gap* frente al *teacher* de 859k parámetros, usamos KD más suave (`α = 0.5, T = 2`), ganando **+1.00 punto `int8`** (`52.46 % → 53.46 %`).

### 3. Poda estructurada de canales + recalibración de BatchNorm + fine-tuning (`podar.py`)
En `evaluar.py` la poda no estructurada (máscaras de ceros) no reduce ni MACs ni pico ni tamaño del `.espdl`. Implementamos en [`podar.py`](podar.py) **poda estructurada física** sobre redes `DWS`:
- **Criterio de importancia (Taylor de 1.er orden):** medimos $|\frac{\partial \mathcal{L}}{\partial a} \cdot a|$ sobre batches de `train` (incluyendo la pérdida de KD) en la entrada de cada capa que mezcla canales (`1×1` pointwise y `Linear` final), y recortamos físicamente los tensores en `Conv2d` productor, `BatchNorm2d`, grupos del `Conv2d` depthwise siguiente y canales de entrada de la capa consumidora (manteniendo múltiplos de 4 canales y protegiendo los 16 canales del `stem`, que sólo pesan 432 parámetros).
- **Recalibración de `BatchNorm` + fine-tuning corto con KD:** tras eliminar canales, una pasada rápida sin gradientes sobre `train` recalibra `running_mean` y `running_var` antes de iniciar el fine-tuning (`40` épocas por ronda, `OneCycleLR` con `lr = 0.02`, sin `weight_decay` sobre `BatchNorm`/`bias`). Por ejemplo, en `bronce_poda_unif_p35_r2` la accuracy en `val` pasa de `66.84 %` (previo al corte) → `19.04 %` (corte crudo) → **`42.62 %` sólo recalibrando `BatchNorm`** → **`65.26 %` tras fine-tuning con KD**.

### 4. Qué funcionó y qué no funcionó en la poda (ablaciones clave)

1. **Partir de un modelo inicial más ancho y podarlo le ganó a podar un modelo más chico (confirmado):**
   - Comparando a **igualdad de cómputo (`2.75 M` MACs) y pico (`20.0 KB`)**: podar `plata_dws_kd` (que partía de `160` canales finales → `plata_poda_unif_p30_r2`, `[16, 24, 36, 36, 76, 76, 76, 128, 128]`) quedó en **`61.67 %` `int8`** (afuera de Plata y Bronce). En cambio, partir del modelo más grande `bronce_dws_kd` (`192` canales finales → `bronce_poda_unif_p35_r2`, `[16, 24, 36, 36, 72, 72, 72, 144, 144]`) alcanzó **`63.31 %` `int8` (+1.64 puntos)**, cumpliendo **Bronce y Plata** y bajando el mejor score del grupo de `0.0767` a **`0.0584` (-23.9 %)**.
2. **Poda iterativa vs *One-shot* al mismo presupuesto (`-30 %` canales en `plata_dws_kd`, `id. 9` vs `id. 10`):**
   - El corte *one-shot* derrumbó la accuracy inicial a `2.90 %` (`19.18 %` post-BN) y tras 60 épocas llegó a `62.88 %` val (`62.42 %` test float), mientras que la poda iterativa en 3 rondas sostuvo caídas graduales y logró mejor convergencia float (`63.30 %` val / `62.98 %` test float).
3. **Poda uniforme vs ranking global (`id. 7–9` vs `id. 11–13`):**
   - El ranking global concentró el recorte en los bloques profundos `4×4` (bajando más parámetros y logrando `score 0.0648` con `64.62 %` `int8` en `r1`), pero conservó más canales en `16×16` y `8×8`, dejando más MACs (`3.53 M` vs `3.41 M`) y mayor pico (`22 KB` vs `20 KB` en `r2`). La poda uniforme equilibró mejor pesos, MACs y pico de RAM.
4. **Límite encontrado en la ronda 3 (`-30 % / -35 %` canales): degradación en PTQ `int8`:**
   - En la tercera ronda (`bronce_poda_unif_p35_r3`, `76.1 KB`, `2.27 M` MACs, `score 0.0491`), el modelo **sí superó el 63 % en float** (`63.62 %` val / `63.13 %` test float), pero al cuantizar con PTQ cayó **3.36 puntos** (`59.77 %` `int8`), frente a sólo ~1.8 puntos de caída en los modelos menos podados. Al quedar pocos canales por capa, los filtros sobrevivientes amplifican su rango dinámico de activaciones para compensar capacidad, sufriendo más error de cuantización en `int8` (donde haría falta QAT o activaciones acotadas tipo `ReLU6`/`Clip`).

---

## Cómo reproducir

### 1. Entorno
```bash
uv sync    # Python 3.10–3.11, dependencias fijadas en uv.lock (incluye esp-ppq y onnxsim)
```

### 2. Entrenamiento y poda (GPU / Google Colab)
El notebook [`TP_colab.ipynb`](TP_colab.ipynb) automatiza todo el flujo en Google Colab (setup, chequeo estático, entrenamiento base con KD, poda estructurada + fine-tuning, evaluación oficial en CPU y generación de `salidas/experimentos.csv` y `salidas/pareto.png`).

Comandos exactos para reproducir desde cero los **dos modelos entregados**:

```bash
# 1) Bronce + Plata + Competencia (bronce.onnx y plata.onnx, score 0.0584):
#    Paso A: entrenar modelo inicial ancho bronce_dws con KD (200 épocas)
uv run python entrenar.py configs/bronce_dws.json --epocas 200 --seed 0 \
    --teacher baseline_resnet56.pth --alpha 0.9 --T 4 \
    --nombre bronce_dws_kd_a09_t4_e200

#    Paso B: poda estructurada iterativa + fine-tuning con KD (ronda 2 -> bronce_poda_unif_p35_r2.onnx)
uv run python podar.py salidas/bronce_dws_kd_a09_t4_e200.pth \
    --ratio 0.35 --rondas 3 --epocas 40 --lr 0.02 \
    --criterio taylor --modo uniforme --seed 0 \
    --teacher baseline_resnet56.pth --alpha 0.9 --T 4 \
    --nombre bronce_poda_unif_p35

# 2) Oro (oro.onnx, score 0.0289):
uv run python entrenar.py configs/oro_dws.json --epocas 200 --seed 0 \
    --teacher baseline_resnet56.pth --alpha 0.5 --T 2 \
    --nombre oro_dws_kd_a05_t2_e200
```

Para explorar configuraciones estáticamente en local sin GPU:
```bash
uv run python barrer_cfgs.py configs/*.json
```

### 3. Evaluación oficial (en CPU)
> Nota: `onnxsim==0.4.36` no tiene wheel precompilado para macOS arm64; en Linux x86_64 (Colab) y Windows x86_64 corre directamente con `uv sync`.

```bash
# Chequeo estático rápido (MACs, pico, ops permitidos)
uv run python evaluar.py bronce.onnx --rapido
uv run python evaluar.py oro.onnx --rapido

# Evaluación oficial completa (cuantización esp-ppq + accuracy int8 en CPU)
uv run python evaluar.py bronce.onnx
uv run python evaluar.py plata.onnx
uv run python evaluar.py oro.onnx
```

### Estructura de scripts del repositorio
- `datos.py`, `evaluar.py`, `reglas.json`: scripts y reglas oficiales provistos por la cátedra (**sin modificaciones**).
- `modelos.py`: constructor declarativo `construir(cfg)` (`Basic`, `InvRes`, `DWS`) y `exportar_onnx` (`[1, 3, 32, 32]`, opset 13).
- `entrenar.py`: entrenamiento en GPU con AMP, SGD + Nesterov + `OneCycleLR`, KD opcional y guardado del mejor checkpoint según **`val`**.
- `podar.py`: poda estructurada física de canales (criterios `taylor` y `l1_bn`, modos `uniforme` y `global`, esquemas iterativo y *one-shot*), recalibración de `BatchNorm` sobre `train` y fine-tuning con KD.
- `barrer_cfgs.py`: estimación estática rápida de pesos `.espdl`, MACs, pico y score.
- `TP_colab.ipynb`: pipeline reproducible completo en Google Colab + generación de tablas y gráfico de Pareto.
