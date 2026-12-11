# Informe Técnico Final — Compresión de Redes Convolucionales sobre CIFAR-100 para ESP32-S3

**Materia:** Inteligencia Artificial Embebida (CEIA / CESE — Edición a25)  
**Grupo:** Grupo 3 (`IAE_GRUPO3`)  
**Objetivo:** Comprimir un clasificador de imágenes sobre CIFAR-100 (baseline ResNet-56) para su ejecución en un microcontrolador **ESP32-S3 sin PSRAM**, acreditando los niveles **Bronce, Plata y Oro** del enunciado y minimizando el **score oficial de competencia**.

---

## Índice

1. [Respuesta al Enunciado y Restricciones del Hardware Embebido](#1-respuesta-al-enunciado-y-restricciones-del-hardware-embebido)
2. [Arquitectura de la Red: Cómo Funciona y Cómo Está Armada por Dentro](#2-arquitectura-de-la-red-cómo-funciona-y-cómo-está-armada-por-dentro)
3. [Metodología de Entrenamiento y Knowledge Distillation](#3-metodología-de-entrenamiento-y-knowledge-distillation)
4. [Poda Estructurada de Canales y Prácticas de Compresión](#4-poda-estructurada-de-canales-y-prácticas-de-compresión)
5. [Problemas Encontrados y Soluciones Aplicadas](#5-problemas-encontrados-y-soluciones-aplicadas)
6. [Análisis Integral de Resultados y Frontera de Pareto](#6-análisis-integral-de-resultados-y-frontera-de-pareto)
7. [Consideraciones de Despliegue en ESP32-S3, Reproducibilidad y Trabajo Futuro](#7-consideraciones-de-despliegue-en-esp32-s3-reproducibilidad-y-trabajo-futuro)

---

## 1. Respuesta al Enunciado y Restricciones del Hardware Embebido

### 1.1. El problema físico en el microcontrolador
El enunciado plantea desplegar un clasificador de 100 clases ([CIFAR-100](datos.py), imágenes RGB de $32 \times 32$ píxeles) sobre un **ESP32-S3 sin PSRAM externa**. En esta configuración de hardware existen tres cuellos de botella físicos simultáneos:

1. **Almacenamiento de pesos (Flash vs SRAM):** El ESP32-S3 dispone únicamente de **512 KB de SRAM interna**, de los cuales el firmware base (WiFi, cámara, stack RTOS y aplicación) deja libres alrededor de **300 KB**. Sin PSRAM, si el modelo es grande debe leerse desde la memoria Flash externa a través de caché SPI, penalizando drásticamente la latencia. Comprimir el archivo binario `.espdl` por debajo de `64–160 KB` permite alojar pesos y metadatos de forma compacta e incluso copiarlos a SRAM interna.
2. **Memoria RAM dinámica (Pico de activaciones):** Los tensores intermedios producidos capa a capa durante la inferencia viven en la misma SRAM interna compartida. Si en cualquier instante de la ejecución la suma de tensores vivos supera el presupuesto asignado (`32 KB`, `24 KB` o `16 KB`), el modelo simplemente no puede ejecutarse sin desbordar memoria (*out-of-memory*).
3. **Presupuesto de cómputo y tiempo real (MACs) con aritmética `int8`:** Menos multiplicaciones-acumulaciones (MACs) equivalen directamente a mayor tasa de cuadros por segundo (FPS) y menor consumo energético por inferencia, siempre que todas las operaciones pertenezcan al subconjunto soportado en `int8` por la librería **ESP-DL** de Espressif.

### 1.2. Métricas oficiales, niveles y criterio de competencia
Todas las métricas se miden de manera determinista en CPU mediante [`evaluar.py`](evaluar.py) y [`reglas.json`](reglas.json), utilizando **`esp-ppq`** (el cuantizador oficial de Espressif para `target="esp32s3"`, 8 bits, calibrado con 512 imágenes de validación):

| Nivel / Referencia | Pesos (`.espdl`) | Pico de activaciones | MACs / inferencia | Accuracy `int8` (test) | Rol en el TP |
|---|---:|---:|---:|---:|---|
| **Baseline ResNet-56** | `949.0 KB` (`971 760 B`) | `48.0 KB` (`49 152 B`) | `125.75 M` (`125 753 600`) | `71.83 %` (`72.06 %` float) | Punto de partida y *teacher* (`score = 1.0000`) |
| **Nivel Bronce** | `≤ 160 KB` (`163 840 B`) | `≤ 32 KB` (`32 768 B`) | `≤ 30.00 M` | `≥ 63.00 %` | Acredita nivel + **habilita a competir** |
| **Nivel Plata** | `≤ 128 KB` (`131 072 B`) | `≤ 24 KB` (`24 576 B`) | `≤ 8.00 M` | `≥ 62.00 %` | Compromiso intermedio de la frontera |
| **Nivel Oro** | `≤ 64 KB` (`65 536 B`) | `≤ 16 KB` (`16 384 B`) | `≤ 2.00 M` | `≥ 52.00 %` | Máxima restricción de memoria y cómputo |

Los tres niveles son puntos independientes sobre la **frontera de Pareto** tamaño-calidad (alcanzar los tres otorga la calificación máxima de **10**). En paralelo, entre todos los modelos que cumplen la fila completa de **Bronce** (`acc_int8 ≥ 63 %`), la competencia premia el **menor score**:

$$\text{score} = \frac{1}{2} \cdot \frac{\text{pesos\_bytes}}{971\,760} + \frac{1}{2} \cdot \frac{\text{MACs}}{125\,753\,600}$$

### 1.3. Síntesis de nuestra respuesta al enunciado
A través de una estrategia combinada en tres etapas —**1) Rediseño arquitectónico con convoluciones Depthwise Separable (`DWS`)**, **2) Knowledge Distillation (KD)** desde el baseline y **3) Poda estructurada física iterativa + recalibración de BatchNorm + fine-tuning con KD**— acreditamos **los tres niveles** con dos modelos entregables:

- **`bronce.onnx` y `plata.onnx` (`bronce_poda_unif_p35_r2`):** cumple simultáneamente **Bronce y Plata** y participa en la competencia con **`score = 0.0584`**, **`90.0 KB`** de `.espdl` (**10.5× menos** que el baseline), **`2.75 M` MACs** (**45.7× menos**), **`20.0 KB` de pico de RAM** (**2.4× menos**, con `4 KB` de margen en Plata) y **`63.31 %` de accuracy `int8`**.
- **`oro.onnx` (`oro_dws_kd_a05_t2_e200`):** acredita **Oro** con **`score = 0.0289`**, **`47.8 KB`** de `.espdl` (**19.9× menos**), **`0.94 M` MACs** (**133.6× menos**), **`12.0 KB` de pico de RAM** (**4.0× menos**) y **`53.46 %` de accuracy `int8`** (+1.46 puntos sobre el mínimo exigido).

![Resumen de compresión alcanzada](slides/figuras/resumen_compresion_niveles.png)

**Cumplimiento estricto de las reglas:**
- **Separación de datos:** Se respetó sin cambios el split fijo de [`datos.py`](datos.py) (`SEMILLA_SPLIT = 2026`: 45 000 imágenes de entrenamiento y 5 000 de validación). Toda selección de época, arquitectura e hiperparámetros se realizó exclusivamente sobre **validación**; el conjunto de test (10 000 imágenes) sólo fue evaluado al final mediante `evaluar.py`.
- **Sin datos ni pesos externos:** Sólo se utilizaron las imágenes de CIFAR-100 y el checkpoint `baseline_resnet56.pth` provisto por la cátedra como *teacher*.
- **Inferencia simple y operaciones válidas:** Una imagen `[1, 3, 32, 32]`, una única pasada hacia `[1, 100]` logits, sin *ensembles* ni *test-time augmentation*, usando exclusivamente operadores dentro de `OPS_PERMITIDOS` en opset 13.

---

## 2. Arquitectura de la Red: Cómo Funciona y Cómo Está Armada por Dentro

### 2.1. Por qué el Baseline ResNet-56 no entra en el ESP32-S3
La ResNet-56 provista (`resnet_cifar(n=9)` en [`modelos.py`](modelos.py)) aplica un `stem` `3×3` a resolución completa $32 \times 32 \times 16$, seguido de tres *stages* de 9 bloques residuales `Basic` cada uno (anchos $16 \to 32 \to 64$), sumando **55 capas convolucionales + 1 capa `Linear`**. Aunque sus canales parecen angostos, presenta dos problemas fatales para un MCU:

1. **Convoluciones `3×3` densas a alta resolución:** Una convolución estándar mezcla simultáneamente el vecindario espacial ($3 \times 3$) y todos los canales ($C_{\text{in}} \to C_{\text{out}}$), requiriendo $9 \cdot C_{\text{in}} \cdot C_{\text{out}}$ pesos y $H' \cdot W' \cdot 9 \cdot C_{\text{in}} \cdot C_{\text{out}}$ MACs.
2. **Tres buffers simultáneos por la rama residual:** En el primer stage ($32 \times 32 \times 16$, donde cada tensor ocupa $16\,384\text{ B} = 16\text{ KB}$ en `int8`), al ejecutar la segunda convolución de cualquier bloque `Basic` deben mantenerse vivos en SRAM al mismo tiempo:
   - la **entrada del bloque** (retenida a la espera de la suma residual `Add`),
   - la **salida de la primera convolución** (entrada de la segunda), y
   - la **salida de la segunda convolución**.
   Esto clava el piso de RAM en $3 \times 16\text{ KB} = \mathbf{48.0\text{ KB}}$ a lo largo de todo el primer stage (superando incluso los `32 KB` de Bronce).

### 2.2. Nuestra arquitectura: `Red` basada en bloques Depthwise Separable (`DWS`)
En [`modelos.py`](modelos.py), la clase `Red` construye una red convolucional secuencial de clasificación de extremo a extremo compuesta por cuatro regiones funcionales:

```mermaid
flowchart LR
    IN["Entrada RGB\n[1, 3, 32, 32]"] --> STEM["StemInicial\nConv 3×3 + BN + ReLU"]
    STEM --> STAGES[" Pirámide de Bloques DWS\nDW 3×3 (espacial) → PW 1×1 (canales)\n16×16 → 8×8 → 4×4"]
    STAGES --> GAP["GlobalAveragePool\n[1, C, 4, 4] → [1, C, 1, 1]"]
    GAP --> FC["Clasificador Linear\n[1, C] → [1, 100] logits"]
```

#### ¿En qué consiste cada capa y qué función cumple?

1. **Capa `Stem` (`Conv2d 3×3 + BatchNorm2d + ReLU`):**
   - Es la única convolución `3×3` densa de la red (porque la entrada sólo tiene 3 canales RGB). Extrae patrones locales primarios (bordes, gradientes cromáticos y texturas finas) expandiendo de `3` a `16` canales.
   - En los modelos de **Bronce/Plata** usa `stride = 1` (conserva $32 \times 32$ en esta única capa para no perder detalle espacial fino en imágenes chicas de CIFAR-100) y reduce a $16 \times 16$ inmediatamente en el primer bloque `DWS`. En **Oro**, el `stem` usa directamente `stride = 2`, bajando a $16 \times 16$ desde la primera operación.

2. **Bloques Depthwise Separable (`DWS`, estilo MobileNetV1):**
   Factorizan una convolución `3×3` tradicional en dos sub-capas consecutivas sin rama residual:
   - **Sub-capa 1 — Convolución *Depthwise* `3×3` (`groups = C_in`, stride `1` o `2`):** Aplica **un único filtro espacial $3 \times 3$ independiente a cada canal**, sin mezclar canales entre sí. Requiere apenas $9 \cdot C_{\text{in}}$ pesos (por ejemplo, para 36 canales son sólo 324 pesos + 36 de bias plegado = 360 parámetros). Cuando lleva `stride = 2`, también cumple el rol de *downsampling* espacial ($32 \to 16 \to 8 \to 4$) reemplazando al `MaxPool`.
   - **Sub-capa 2 — Convolución *Pointwise* `1×1` (`groups = 1`, stride `1`):** Combina linealmente todos los canales en cada posición espacial $(h, w)$ mediante filtros $1 \times 1$, expandiendo o proyectando la representación de $C_{\text{in}} \to C_{\text{out}}$ con $C_{\text{in}} \cdot C_{\text{out}}$ pesos.
   - **Ventaja doble (Cómputo + SRAM):** El costo frente a una convolución `3×3` densa cae en un factor $\frac{1}{C_{\text{out}}} + \frac{1}{9} \approx \frac{1}{8}$ (casi **8–9× menos pesos y MACs**). Además, **al no tener atajo residual**, apenas termina una convolución el buffer de su entrada puede liberarse: en todo momento **sólo coexisten 2 tensores vivos en RAM** (entrada y salida de la capa actual), nunca 3.

3. **`BatchNorm2d` y plegado (*Operator Folding*) + `ReLU` *in-place*:**
   - Durante el entrenamiento, cada convolución va seguida de `BatchNorm2d` y `ReLU`.
   - Al exportar a ONNX y simplificar/cuantizar con `onnxsim` y `esp-ppq`, cada `BatchNorm2d` se **pliega algebraicamente** dentro de los pesos y el bias de la `Conv2d` anterior:
     $$W_{\text{fold}, o} = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}} W_o, \qquad b_{\text{fold}, o} = \beta_o - \frac{\gamma_o \mu_o}{\sqrt{\sigma_o^2 + \epsilon}}$$
     De este modo, en el microcontrolador **la capa `BatchNorm` desaparece por completo** (costo cero en operaciones y buffers; únicamente agrega un vector de bias de tamaño $C_{\text{out}}$ a la convolución, que originalmente tenía `bias=False`). Asimismo, `ReLU` pertenece a `OPS_EN_LUGAR` en `evaluar.py`: modifica el tensor sobre su mismo buffer sin pedir RAM adicional.

4. **Por qué descartamos `Inverted Residual` (`InvRes`, MobileNetV2) y el `head` `1×1`:**
   - Probamos bloques `InvRes` (`1×1 expand → DW 3×3 → 1×1 project lineal + atajo`). A igualdad de parámetros (~110k) y MACs (`4.35 M`), `bronce_ir` obtuvo **0.98 puntos menos en `int8`** que `bronce_dws` (`63.58 %` vs `64.56 %`) y su archivo `.espdl` pesó **8.8 KB más** (`141.2 KB` vs `132.4 KB`).
   - ¿Por qué pesa más con parámetros similares? Porque cada bloque `InvRes` tiene **3 convoluciones** en lugar de **2**, y el formato binario `.espdl` agrega **~1.4 KB de metadatos fijos + descriptores + cuantización por cada nodo convolucional**. Tener menos capas más expresivas ahorra Flash real; por el mismo motivo eliminamos cualquier `head` `1×1` previo al pooling.

5. **`AdaptiveAvgPool2d(1)` (`GlobalAveragePool`) y Clasificador `Linear(C_final, 100)` (`Gemm`):**
   - El pooling global promedia cada mapa $4 \times 4$ final en un escalar ($[1, C_{\text{final}}, 4, 4] \to [1, C_{\text{final}}, 1, 1]$) con **0 parámetros**.
   - La capa `Linear` final proyecta esos $C_{\text{final}}$ rasgos en los 100 logits de CIFAR-100. Representa un costo estructural importante en pesos ($100 \cdot C_{\text{final}} + 100$ parámetros: `14 500` parámetros en `bronce.onnx` y `12 900` en `oro.onnx`, es decir **22 % a 37 % de todos los parámetros del modelo**), pero aporta apenas `~14k` MACs.

### 2.3. Radiografía interna capa por capa de los modelos entregados

A continuación se detalla la estructura exacta del grafo ONNX simplificado (tal como la ejecuta `evaluar.py` tras plegar `BatchNorm`) de ambos entregables finales:

#### A. Modelo `bronce.onnx` / `plata.onnx` (`bronce_poda_unif_p35_r2` — 17 Convs + GAP + Gemm)

| # | Bloque / Sub-capa | Tensor entrada | Tensor salida | Params (c/bias plegado) | MACs | SRAM viva |
|---:|---|---|---|---:|---:|---:|
| 1 | `Stem` Conv 3×3 (`s=1`) | `[1, 3, 32, 32]` | `[1, 16, 32, 32]` | 448 | 442 368 | 19.0 KB |
| 2 | **`DWS 1` DW 3×3 (`s=2`, g=16)** | **`[1, 16, 32, 32]`** | **`[1, 16, 16, 16]`** | **160** | **36 864** | **20.0 KB (Pico)** |
| 3 | `DWS 1` PW 1×1 (`16 → 24`) | `[1, 16, 16, 16]` | `[1, 24, 16, 16]` | 408 | 98 304 | 10.0 KB |
| 4 | `DWS 2` DW 3×3 (`s=1`, g=24) | `[1, 24, 16, 16]` | `[1, 24, 16, 16]` | 240 | 55 296 | 12.0 KB |
| 5 | `DWS 2` PW 1×1 (`24 → 36`) | `[1, 24, 16, 16]` | `[1, 36, 16, 16]` | 900 | 221 184 | 15.0 KB |
| 6 | `DWS 3` DW 3×3 (`s=1`, g=36) | `[1, 36, 16, 16]` | `[1, 36, 16, 16]` | 360 | 82 944 | 18.0 KB |
| 7 | `DWS 3` PW 1×1 (`36 → 36`) | `[1, 36, 16, 16]` | `[1, 36, 16, 16]` | 1 332 | 331 776 | 18.0 KB |
| 8 | `DWS 4` DW 3×3 (`s=2`, g=36) | `[1, 36, 16, 16]` | `[1, 36, 8, 8]` | 360 | 20 736 | 11.2 KB |
| 9 | `DWS 4` PW 1×1 (`36 → 72`) | `[1, 36, 8, 8]` | `[1, 72, 8, 8]` | 2 664 | 165 888 | 6.8 KB |
| 10–11 | `DWS 5` DW 3×3 + PW 1×1 (`72 → 72`) | `[1, 72, 8, 8]` | `[1, 72, 8, 8]` | 5 976 | 373 248 | 9.0 KB |
| 12–13 | `DWS 6` DW 3×3 + PW 1×1 (`72 → 72`) | `[1, 72, 8, 8]` | `[1, 72, 8, 8]` | 5 976 | 373 248 | 9.0 KB |
| 14 | `DWS 7` DW 3×3 (`s=2`, g=72) | `[1, 72, 8, 8]` | `[1, 72, 4, 4]` | 720 | 10 368 | 5.6 KB |
| 15 | `DWS 7` PW 1×1 (`72 → 144`) | `[1, 72, 4, 4]` | `[1, 144, 4, 4]` | 10 512 | 165 888 | 3.4 KB |
| 16–17 | `DWS 8` DW 3×3 + PW 1×1 (`144 → 144`) | `[1, 144, 4, 4]` | `[1, 144, 4, 4]` | 22 320 | 352 512 | 4.5 KB |
| 18–19 | `GlobalAveragePool` + `Gemm (144 → 100)` | `[1, 144, 4, 4]` | `[1, 100]` | 14 500 | 14 400 | 2.4 / 0.2 KB |
| **Total** | **Pirámide piramidal invertida (RAM temprano, pesos al final)** | | | **66 876** | **2 745 024 (2.75 M)** | **Pico: 20.0 KB** |

> **Observación clave de diseño embebido:** Notar cómo se desacoplan memoria RAM y memoria Flash a lo largo de la profundidad de la red. Las primeras 7 capas (`32×32` y `16×16`) determinan el **100 % del pico de SRAM (`20.0 KB`)**, pero contienen apenas **3 848 parámetros (5.7 % del modelo)**. A la inversa, los últimos bloques `4×4` + `Linear` (`capas 14–19`) concentran **48 052 parámetros (71.9 % de los pesos)**, pero apenas usan **3.4–5.6 KB de SRAM**.

![Perfil exacto de RAM por capa](slides/figuras/perfil_ram_capas.png)

#### B. Modelo `oro.onnx` (`oro_dws_kd_a05_t2_e200` — 9 Convs + GAP + Gemm)
Para entrar simultáneamente en `≤ 64 KB` de `.espdl`, `≤ 16 KB` de SRAM y `≤ 2 M` MACs, `oro.onnx` aplica `stride = 2` directamente en el `stem` (`[1,3,32,32] → [1,16,16,16]`, sólo `7.0 KB` vivos) y encadena 4 bloques `DWS` con canales `[32, 48, 96, 128]`:
- **Parámetros totales:** `34 516` → archivo `.espdl` de **`47.8 KB`** (`48 944 B`, `16.2 KB` de margen bajo `64 KB`).
- **MACs totales:** `941 056` (**`0.94 M`**, menos de la mitad del tope de `2.0 M`).
- **Pico de SRAM:** **`12.0 KB`** (`12 288 B`), ubicado en la primera pointwise `1×1` (`[1, 16, 16, 16] = 4 KB` + `[1, 32, 16, 16] = 8 KB`).

---

## 3. Metodología de Entrenamiento y Knowledge Distillation

### 3.1. Pipeline de datos en VRAM y receta de optimización
Dado que las 50 000 imágenes de entrenamiento/validación de CIFAR-100 en `uint8` ocupan ~150 MB, [`datos.py`](datos.py) y [`entrenar.py`](entrenar.py) cargan los tensores completos directamente en la memoria de la GPU, eliminando cuellos de botella de CPU/disco y aplicando *data augmentation* vectorizado por batch en GPU:
- **Augmentation:** *Random Crop* $32 \times 32$ con padding simétrico de 4 píxeles + *Horizontal Flip* aleatorio ($p = 0.5$), previa normalización por canal RGB oficial (`MEAN = (0.5071, 0.4865, 0.4409)`, `STD = (0.2673, 0.2564, 0.2762)`).
- **Optimizador y planificador:** `SGD` con `momentum = 0.9`, Nesterov activo, `weight_decay = 5e-4`, tamaño de batch `128` y `OneCycleLR` con decaimiento coseno (`max_lr = 0.1`, `pct_start = 0.05`, `div_factor = 10`, `final_div_factor = 1000`) durante **200 épocas**.
- **Aceleración y selección:** Entrenamiento con precisión mixta automática (`AMP float16`) y formato de memoria `channels_last` (~13 min por corrida sin KD y ~24 min con KD en una GPU Tesla T4 de Google Colab). Al finalizar cada época se evalúa sobre las 5 000 imágenes de `val` y **se exporta el checkpoint de la mejor época en validación** (`val_mejor`), protegiendo contra fluctuaciones finales y sin mirar jamás el conjunto de test.

### 3.2. Knowledge Distillation (KD) y adaptación al *capacity gap*
Para transferir la capacidad representacional del baseline ResNet-56 (`72.06 %` float) hacia redes entre 8× y 25× más chicas sin agregar ningún costo en inferencia, incorporamos en [`entrenar.py`](entrenar.py) la pérdida de destilación de Hinton:

$$\mathcal{L}_{\text{total}} = \alpha \, T^2 \, D_{\text{KL}}\!\left(\text{softmax}\!\left(\frac{z_s}{T}\right) \,\middle\|\, \text{softmax}\!\left(\frac{z_t}{T}\right)\right) + (1 - \alpha)\,\mathcal{L}_{\text{CE}}(z_s, y)$$

El factor $T^2$ compensa el escalado $1/T^2$ de los gradientes respecto de los logits suavizados, y las probabilidades blandas del *teacher* informan al estudiante sobre la similitud visual entre las 100 clases (por ejemplo, entre distintas especies de árboles o vehículos en CIFAR-100).

- **Modelos medianos (`bronce_dws` y `plata_dws`, ~91k–109k params):** Con destilación fuerte (`α = 0.9, T = 4.0`), `plata_dws` subió de `64.65 % → 67.24 %` en test float y de **`62.83 % → 65.43 %` en `int8` (+2.60 puntos)**. Ese salto fue decisivo: permitió que una arquitectura de `114.7 KB` pensada para Plata superara holgadamente el `63 %` requerido para competir en Bronce.
- **Modelo diminuto (`oro_dws`, 34.5k params):** Con un estudiante 25× menor que el *teacher*, forzar `α = 0.9, T = 4.0` sufre de *capacity gap* (el estudiante no tiene grados de libertad suficientes para imitar toda la cola de distribución suave de 100 clases). Reducir a una destilación moderada (**`α = 0.5, T = 2.0`**) equilibró etiquetas duras y guía suave, elevando `oro_dws` de **`52.46 % → 53.46 %` en `int8` (+1.00 punto)**.

---

## 4. Poda Estructurada de Canales y Prácticas de Compresión

### 4.1. Por qué la poda debe ser estructurada y física
Como advierte el enunciado, en `evaluar.py` la poda no estructurada (anular pesos individuales con máscaras de ceros) **no comprime nada**: los tensores mantienen sus dimensiones, los MACs son idénticos y el archivo `.espdl` almacena los ceros ocupando los mismos bytes en Flash.

Para lograr una reducción real implementamos [`podar.py`](podar.py), que realiza **cirugía estructural de canales** sobre checkpoints entrenados de redes `DWS`, construyendo una nueva instancia `Red(cfg_podada)` con tensores físicamente más angostos.

### 4.2. Acoplamiento estructural en bloques `DWS`
En una red `DWS` sin ramas residuales, eliminar un subconjunto de canales a la salida de una convolución *pointwise* `1×1` (frontera $b$, pasando de $C_b \to C'_b$ canales) exige recortar exactamente los mismos índices en **cinco tensores acoplados**:

```mermaid
flowchart LR
    PW1["Bloque b: Pointwise 1×1\nConv2d [C_b, C_{b-1}, 1, 1]\nRecorte dim 0 (salida)"] --> BN1["Bloque b: BatchNorm2d\nγ, β, μ, σ² [C_b]\nRecorte dim 0"]
    BN1 --> DW2["Bloque b+1: Depthwise 3×3\nConv2d [C_b, 1, 3, 3] (groups=C_b)\nRecorte dim 0 y groups=C'_b"]
    DW2 --> BNDW["Bloque b+1: BatchNorm2d\nγ, β, μ, σ² [C_b]\nRecorte dim 0"]
    BNDW --> PW2["Bloque b+1: Pointwise 1×1 (o Linear)\nConv2d [C_{b+1}, C_b, 1, 1]\nRecorte dim 1 (entrada)"]
```

Verificamos localmente que, al conservar el 100 % de los canales, esta reconstrucción produce error numérico exactamente nulo (`max_diff = 0.00e+00`) respecto del checkpoint original en todos los modelos del repositorio.

### 4.3. Criterio de importancia de Taylor, alineación y esquemas de poda
1. **Sensibilidad de Taylor de 1.er orden (`--criterio taylor`):** Basándonos en Molchanov et al. (CVPR 2019), enganchamos *hooks* a la entrada $a$ de cada capa mezcladora de canales (*pointwise* `1×1` o `Linear` final) —donde anular el canal $j$ equivale exactamente a eliminar toda la cadena productora + depthwise de ese canal— y estimamos sobre 16 batches de `train` (2 048 imágenes, usando la pérdida completa de KD + CE y sin tocar `val` ni `test`) el cambio de primer orden en la función de pérdida:
   $$I_j = \mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{train}}} \left[ \left| \sum_{h, w} a_{j, h, w} \, \frac{\partial \mathcal{L}}{\partial a_{j, h, w}} \right| \right]$$
   *(También implementamos `--criterio l1_bn`, basado en la norma $\ell_1$ efectiva con `BatchNorm` plegada, útil para pruebas estáticas instantáneas sin datos).*
2. **Protección del `stem` y alineación a múltiplos de 4 (`--multiplo 4`):** Protegemos por defecto los 16 canales del `stem` (apenas 432 pesos, pero críticos para no degradar la captura RGB inicial) y redondeamos los canales sobrevivientes a múltiplos de 4 para mantener alineación amigable con kernels SIMD de 8 bits.
3. **Progresión geométrica iterativa vs *One-Shot*:** Cuando se poda una fracción total $r$ en $R$ rondas (`--rondas 3`), la ronda $k \in \{1, \dots, R\}$ apunta a una reducción acumulada $r_k = 1 - (1 - r)^{k/R}$ medida siempre respecto de los canales originales. Esto garantiza que `--rondas 3 --ratio 0.30` y `--rondas 1 --ratio 0.30` (*one-shot*) terminen **exactamente con la misma arquitectura y cantidad de parámetros**, permitiendo una comparación científica justa.
4. **Recalibración inmediata de `BatchNorm` + Fine-Tuning suave con KD:**
   - Al suprimir canales, la distribución de suma en la siguiente convolución cambia y las estadísticas acumuladas (`running_mean`, `running_var`) quedan descalibradas. Antes de dar un solo paso de gradiente, `recalibrar_bn()` ejecuta una pasada `no_grad` sobre `train` para realinear `BatchNorm`. Como muestra la **Figura A**, en `bronce_poda_unif_p35_r2` esa simple pasada **recupera +23.6 puntos de accuracy instantáneamente** (`19.04 % → 42.62 %`).
   - Luego se ejecuta un fine-tuning corto (`40` épocas por ronda) con learning rate reducido (`max_lr = 0.02`, 5× menor que desde cero para no destruir los filtros heredados), desactivando `weight_decay` sobre `BatchNorm` y `bias` para no aplastar las escalas de los canales sobrevivientes, y manteniendo la guía de KD desde `baseline_resnet56.pth`.

![Caída, recuperación y ablaciones de poda](slides/figuras/recuperacion_y_ablaciones_poda.png)

---

## 5. Problemas Encontrados y Soluciones Aplicadas

Durante el desarrollo enfrentamos seis obstáculos concretos propios de IA embebida:

1. **Overhead fijo por capa en el archivo `.espdl`:** Al inicio observamos que el `.espdl` pesaba entre `15 KB` y `27 KB` más que `1 byte × parámetros`, y que `bronce_ir` (MobileNetV2) pesaba `8.8 KB` más que `bronce_dws` con casi los mismos parámetros. **Causa:** metadatos de grafo, escalas de cuantización y biases `int32` (~1.4 KB por capa `Conv`/`Gemm`). **Solución:** preferir bloques `DWS` (2 convs por bloque en vez de 3), eliminar el `head` `1×1` y validar cada `cfg` con `evaluar.py` en frío antes de entrenar (`salidas/estaticas_cfgs.csv`).
2. **Pico de SRAM al filo del límite en Plata (`24.0 KB` exactos):** Nuestro mejor modelo previo sin poda (`plata_dws_kd_a09_t4_e200`) tenía `24 576 B` (`24.0 KB`) en el bloque 3 (`48` canales a `16×16`: `12 KB + 12 KB`), exactamente en el tope legal de Plata (`24 576 B`), sin un solo byte de margen. **Solución:** al aplicar poda estructurada (`48 → 36` canales en `16×16`), ese nodo cayó a `18.0 KB` y el pico global bajó a **`20.0 KB`** (`20 480 B` en `DW1`), ganando `4 KB` limpios de margen en SRAM.
3. ***Capacity gap* al destilar hacia el modelo de Oro:** Los hiperparámetros de KD óptimos en Bronce/Plata (`α = 0.9, T = 4`) eran excesivos para una red de `34.5k` parámetros. **Solución:** suavizar la destilación a `α = 0.5, T = 2`, logrando `53.46 %` `int8` en `47.8 KB`.
4. **Sub-capacidad al podar un modelo ya angosto vs partir de uno más ancho:** Al podar `plata_dws_kd` (160 canales finales) hasta `2.75 M` MACs (`plata_poda_unif_p30_r2`), la accuracy `int8` cayó a `61.67 %` (perdiendo Plata y Bronce). **Solución:** aplicar la recomendación de **partir de un modelo inicial más grande (`bronce_dws_kd`, 192 canales finales) y podarlo iterativamente**. A los mismos `2.75 M` MACs y `20.0 KB` de pico, `bronce_poda_unif_p35_r2` retuvo mejores representaciones y alcanzó **`63.31 %` `int8` (+1.64 puntos)**, convirtiéndose en el modelo ganador.
5. **Ensanchamiento de la brecha `float → int8` en podas agresivas (Ronda 3, `-30 % / -35 %` canales):** Este fue el hallazgo experimental más interesante del límite de compresión. En `bronce_poda_unif_p35_r3` (`76.1 KB`, `2.27 M` MACs, `score = 0.0491`), el modelo **sí superó el 63 % en precisión flotante** (`63.62 %` val / `63.13 %` test float), pero al cuantizar con PTQ en `esp-ppq` perdió **3.36 puntos** (`59.77 %` `int8`), y `plata_poda_unif_p30_r3` perdió **4.35 puntos** (`62.98 % → 58.63 %`), frente a ~1.8 puntos en modelos menos podados (ver **Figura B** arriba). **Diagnóstico:** cuando quedan pocos canales por capa, los filtros sobrevivientes amplifican sus pesos y activaciones para sostener la capacidad expresiva, generando colas largas (*outliers*) que estiran la escala lineal de 8 bits por tensor de `esp-ppq` y degradan la resolución efectiva.
6. **Detalles de entorno y reproducibilidad:** `onnxsim==0.4.36` carece de wheel estable en macOS ARM64 y la simulación `int8` de `esp-ppq` en GPU difiere en décimas respecto de CPU por redondeo paralelo. **Solución:** estandarizar todo el entrenamiento en GPU de Colab (`TP_colab.ipynb`) pero ejecutar **100 % de las evaluaciones oficiales en CPU** (con `PYTHONHASHSEED=0` fijado por `evaluar.py` para determinismo byte a byte del `.espdl`).

---

## 6. Análisis Integral de Resultados y Frontera de Pareto

### 6.1. Tabla completa de experimentos oficiales (CPU)

| ID | Corrida (`salidas/`) | Familia / Técnica | Params | Val float | Test float | Test int8 | Δ PTQ | Pesos | MACs | Pico | Niveles | Score |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | `baseline_resnet56` | ResNet-56 provista (*teacher*) | 859 492 | — | 72.06 % | 71.83 % | -0.23 | 949.0 KB | 125.75 M | 48.0 KB | ninguno | 1.0000 |
| 1 | `bronce_dws_grande_e200` | NAS DWS grande (9 bloques), sin KD | 125 652 | 67.92 % | 66.46 % | 65.18 % | -1.28 | 151.2 KB | 6.06 M | 24.0 KB | Bronce | 0.1037 |
| 2 | `bronce_ir_e200` | NAS Inverted Residual, sin KD | 113 684 | 65.46 % | 64.95 % | 63.58 % | -1.37 | 141.2 KB | 4.36 M | 24.0 KB | Bronce | 0.0917 |
| 3 | `bronce_dws_e200` | NAS DWS (hasta 192 ch), sin KD | 109 476 | 66.60 % | 65.81 % | 64.56 % | -1.25 | 132.4 KB | 4.34 M | 24.0 KB | Bronce | 0.0870 |
| 4 | `bronce_dws_kd_a09_t4_e200` | id. 3 + KD (α 0.9, T 4) | 109 476 | 68.42 % | 67.16 % | 65.01 % | -2.15 | 132.4 KB | 4.34 M | 24.0 KB | Bronce | 0.0870 |
| 5 | `plata_dws_e200` | NAS DWS (hasta 160 ch), sin KD | 91 556 | 65.84 % | 64.65 % | 62.83 % | -1.82 | 114.7 KB | 4.10 M | 24.0 KB | Plata | 0.0767 |
| 6 | `plata_dws_kd_a09_t4_e200` | id. 5 + KD (α 0.9, T 4) | 91 556 | 67.78 % | 67.24 % | 65.43 % | -1.81 | 114.7 KB | 4.10 M | 24.0 KB | Bronce, Plata | 0.0767 |
| 7 | `plata_poda_unif_p30_r1` | Poda iter. unif. sobre id. 6 (r1, -11 %) | 75 140 | 66.84 % | 66.30 % | 64.93 % | -1.37 | 98.4 KB | 3.41 M | 22.0 KB | Bronce, Plata | 0.0654 |
| 8 | `plata_poda_unif_p30_r2` | Poda iter. unif. sobre id. 6 (r2, -21 %) | 61 552 | 64.66 % | 63.80 % | 61.67 % | -2.13 | 84.8 KB | 2.75 M | 20.0 KB | ninguno | 0.0556 |
| 9 | `plata_poda_unif_p30_r3` | Poda iter. unif. sobre id. 6 (r3, -30 %) | 50 224 | 63.30 % | 62.98 % | 58.63 % | -4.35 | 73.3 KB | 2.35 M | 20.0 KB | ninguno | 0.0480 |
| 10 | `plata_poda_oneshot_p30` | Poda *one-shot* sobre id. 6 (-30 %, 60 ép.) | 50 224 | 62.88 % | 62.42 % | 60.07 % | -2.35 | 73.3 KB | 2.35 M | 20.0 KB | ninguno | 0.0480 |
| 11 | `plata_poda_glob_p30_r1` | Poda iter. global sobre id. 6 (r1, -11 %) | 73 028 | 66.40 % | 66.03 % | 64.62 % | -1.41 | 96.3 KB | 3.53 M | 22.0 KB | Bronce, Plata | 0.0648 |
| 12 | `plata_poda_glob_p30_r2` | Poda iter. global sobre id. 6 (r2, -21 %) | 57 352 | 64.12 % | 63.83 % | 60.75 % | -3.08 | 80.6 KB | 3.06 M | 22.0 KB | ninguno | 0.0546 |
| 13 | `plata_poda_glob_p30_r3` | Poda iter. global sobre id. 6 (r3, -30 %) | 47 008 | 62.10 % | 62.01 % | 59.63 % | -2.38 | 70.1 KB | 2.60 M | 21.0 KB | ninguno | 0.0473 |
| 14 | `bronce_poda_unif_p35_r1` | Poda iter. unif. sobre id. 4 (r1, -13 %) | 86 460 | 66.84 % | 66.70 % | 64.78 % | -1.92 | 109.7 KB | 3.42 M | 20.0 KB | Bronce, Plata | 0.0714 |
| 15 | **`bronce_poda_unif_p35_r2`** | **Poda iter. unif. sobre id. 4 (r2, -25 %)** | **66 876** | **65.26 %** | **65.19 %** | **63.31 %** | **-1.88** | **90.0 KB** | **2.75 M** | **20.0 KB** | **Bronce, Plata** | **`0.0584`** |
| 16 | `bronce_poda_unif_p35_r3` | Poda iter. unif. sobre id. 4 (r3, -35 %) | 53 168 | 63.62 % | 63.13 % | 59.77 % | -3.36 | 76.1 KB | 2.27 M | 20.0 KB | ninguno | 0.0491 |
| 17 | `oro_dws_e200` | NAS Oro (stem s=2 + 4 DWS), sin KD | 34 516 | 53.12 % | 53.46 % | 52.46 % | -1.00 | 47.8 KB | 0.94 M | 12.0 KB | Oro | 0.0289 |
| 18 | **`oro_dws_kd_a05_t2_e200`** | **id. 17 + KD suave (α 0.5, T 2)** | **34 516** | **54.60 %** | **54.52 %** | **53.46 %** | **-1.06** | **47.8 KB** | **0.94 M** | **12.0 KB** | **Oro** | **`0.0289`** |

### 6.2. Lectura de la Frontera de Pareto y descomposición del Score

![Frontera de Pareto](salidas/pareto.png)

La frontera de Pareto (arriba) ilustra con claridad cómo cada familia de técnicas empujó el compromiso tamaño-calidad:
1. **NAS con `DWS` (`score 1.0000 → 0.0870 / 0.0767`):** produjo el salto estructural grueso (~11–13× de mejora en score) al eliminar bloques `3×3` densos y ramas residuales.
2. **Knowledge Distillation (desplazamiento vertical puro):** movió los puntos hacia arriba entre `+1.0` y `+2.6` puntos `int8` con **costo cero** en el eje horizontal.
3. **Poda estructurada iterativa + FT (desplazamiento diagonal hacia la izquierda dentro de la zona verde `≥ 63 %`):** generó **cuatro nuevos modelos competitivos** (`id. 14, 7, 11, 15`) todos mejores que el óptimo previo sin poda (`0.0767`), llevando la frontera competitiva hasta **`0.0584`**.

**¿De dónde proviene el `score = 0.0584` de `bronce.onnx` / `plata.onnx`?**
$$\text{score} = 0.5 \times \underbrace{\frac{92\,208\text{ B}}{971\,760\text{ B}}}_{0.09489 \text{ (81.3 \% del score)}} + 0.5 \times \underbrace{\frac{2\,745\,024}{125\,753\,600}}_{0.02183 \text{ (18.7 \% del score)}} = 0.04744 + 0.01091 = \mathbf{0.05836}$$

Este desglose muestra que, una vez adoptadas las convoluciones `DWS`, **el 81.3 % del score remanente está dominado por el peso en bytes del archivo `.espdl`** (y sólo el 18.7 % por los MACs). Por eso la poda de los bloques finales `4×4` (`192 → 144` canales) fue tan rentable para bajar el score sin sacrificar resolución espacial temprana.

### 6.3. Comparación entre poda uniforme y poda global
- El modo **global (`id. 11–13`)** normaliza la sensibilidad de Taylor por capa y elige libremente dónde recortar: en la ronda 1 mantuvo intactos los 32 canales del primer bloque y recortó agresivamente el penúltimo bloque `4×4` (`160 → 108` canales), logrando un score levemente menor que `uniforme` en `r1` (`0.0648` vs `0.0654`). Sin embargo, en `r2` dejó un cuello de botella asimétrico (`72 → 156` canales al final) y conservó más MACs (`3.06 M` vs `2.75 M`) y más pico de RAM (`22 KB` vs `20 KB`).
- El modo **uniforme sobre modelo ancho (`id. 15`, `bronce_poda_unif_p35_r2`)** preservó proporciones piramidales armónicas `[16 → 24 → 36 → 72 → 144]`, bajando al unísono pesos (`90.0 KB`), MACs (`2.75 M`) y pico (`20.0 KB`) mientras sostuvo la brecha PTQ en `-1.88` puntos.

---

## 7. Consideraciones de Despliegue en ESP32-S3, Reproducibilidad y Trabajo Futuro

### 7.1. Comportamiento real esperado en el hardware ESP32-S3
Al desplegar `bronce.espdl` (`90.0 KB`) u `oro.espdl` (`47.8 KB`) en un ESP32-S3 real con **ESP-DL**:
- **Presupuesto total en SRAM interna (~300 KB libres):** Con `90.0 KB` de pesos + `20.0 KB` de buffers de activación = **`110.0 KB` totales** (y apenas **`59.8 KB` totales** en el modelo de Oro), **tanto los pesos completos como las activaciones caben simultáneamente dentro de la SRAM interna del ESP32-S3**, evitando por completo los *cache misses* de lectura desde Flash SPI durante la inferencia.
- **Aceleración SIMD PIE (Processor Instruction Extensions):** El núcleo dual Xtensa LX7 del ESP32-S3 incluye registros vectoriales de **128 bits** capaces de procesar **16 valores `int8` por instrucción**. Haber mantenido todos los canales en múltiplos exactos de 4 (`16, 24, 36, 72, 144` en `bronce/plata.onnx` y `16, 32, 48, 96, 128` en `oro.onnx`, con la mayoría múltiplos de 8 o 16) favorece el empaquetado vectorial de los kernels de ESP-DL, con pequeñas diferencias esperables de redondeo de acumulador respecto del simulador `esp-ppq`.

### 7.2. Comandos exactos de reproducción
```bash
# 1. Instalar entorno reproducible (Python 3.10-3.11 + uv.lock)
uv sync

# 2. Reentrenar y podar el modelo Bronce + Plata + Competencia (bronce.onnx / plata.onnx)
uv run python entrenar.py configs/bronce_dws.json --epocas 200 --seed 0 \
    --teacher baseline_resnet56.pth --alpha 0.9 --T 4 --nombre bronce_dws_kd_a09_t4_e200

uv run python podar.py salidas/bronce_dws_kd_a09_t4_e200.pth \
    --ratio 0.35 --rondas 3 --epocas 40 --lr 0.02 --criterio taylor --modo uniforme \
    --seed 0 --teacher baseline_resnet56.pth --alpha 0.9 --T 4 --nombre bronce_poda_unif_p35

# 3. Reentrenar el modelo Oro (oro.onnx)
uv run python entrenar.py configs/oro_dws.json --epocas 200 --seed 0 \
    --teacher baseline_resnet56.pth --alpha 0.5 --T 2 --nombre oro_dws_kd_a05_t2_e200

# 4. Evaluar oficialmente en CPU los tres entregables
uv run python evaluar.py bronce.onnx
uv run python evaluar.py plata.onnx
uv run python evaluar.py oro.onnx
```

### 7.3. Líneas concretas de trabajo futuro
Los experimentos de la ronda 3 dejaron identificado con precisión dónde está el próximo salto de compresión (hacia `score ~0.048`):
1. **Quantization-Aware Training (QAT) y activaciones acotadas (`ReLU6` / `Clip`):** Dado que `bronce_poda_unif_p35_r3` ya alcanza **`63.13 %` en float** con `score = 0.0491` y sólo queda fuera de Bronce por la caída de `3.36` puntos en PTQ `int8`, incorporar *fake-quantization* en las últimas épocas de fine-tuning y reemplazar `ReLU` por `Clip(0, 6)` (operador permitido e *in-place* en `evaluar.py`) permitiría recuperar ~1.5–2 puntos en `int8` sin sumar un solo byte ni MAC.
2. **Destilación intermedia de características (*Feature-map KD*) y *Data Augmentation* fuerte (Mixup/Cutout):** Alinear las representaciones espaciales antes del `GlobalAveragePool` y entrenar más épocas de fine-tuning (80–100 épocas en la última ronda, dado que el óptimo de validación se alcanzó en la época 39/40) para empujar aún más la frontera de Pareto.
