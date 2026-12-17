---
marp: true
theme: default
paginate: true
size: 16:9
---

# Compresión de CNNs sobre CIFAR-100 para ESP32-S3
### Inteligencia Artificial Embebida — CEIA / CESE (Edición a25) — **Grupo 3 (`IAE_GRUPO3`)**

De **ResNet-56** (`949.0 KB`, `125.75 M` MACs, `48.0 KB` RAM) a redes **Depthwise Separable (`DWS`)** con **Knowledge Distillation** y **Poda Estructurada Física Iterativa**.

- **Niveles acreditados:** **Bronce, Plata y Oro (3 / 3 — Nota 10)**
- **Modelo Competidor (`bronce.onnx` / `plata.onnx`):** **`score = 0.0584`** (`63.31 %` int8 · `90.0 KB` · `2.75 M` MACs · `20.0 KB` RAM)
- **Modelo Oro (`oro.onnx`):** **`score = 0.0289`** (`53.46 %` int8 · `47.8 KB` · `0.94 M` MACs · `12.0 KB` RAM)

> **Guión oral (0:00–1:00):** Presentar el objetivo: comprimir un clasificador de 100 clases sobre imágenes 32×32 hasta que corra en un ESP32-S3 sin PSRAM. Destacar que cumplimos los tres niveles independientes del enunciado y bajamos el score de competencia de `1.0000` a `0.0584` (-23.9 % adicional gracias a poda estructurada sobre el mejor modelo NAS+KD).

---

## 1. El Problema del Enunciado y Diagnóstico del Baseline *(Informe §1 y §2.1)*

**Hardware objetivo: ESP32-S3 sin PSRAM** (~300 KB libres de SRAM interna compartida + Flash SPI + ops `int8` de ESP-DL).

| Nivel / Entregable | Pesos (`.espdl`) | Pico SRAM | MACs | Accuracy `int8` | Estado |
|---|---:|---:|---:|---:|---|
| **Baseline ResNet-56** | `949.0 KB` | `48.0 KB` | `125.75 M` | `71.83 %` | No cumple ninguno (`score = 1.0000`) |
| **Bronce** *(habilita competir)* | `≤ 160 KB` | `≤ 32 KB` | `≤ 30.0 M` | `≥ 63.0 %` | **Cumplido** (`bronce.onnx`) |
| **Plata** | `≤ 128 KB` | `≤ 24 KB` | `≤ 8.0 M` | `≥ 62.0 %` | **Cumplido** (`plata.onnx`) |
| **Oro** | `≤ 64 KB` | `≤ 16 KB` | `≤ 2.0 M` | `≥ 52.0 %` | **Cumplido** (`oro.onnx`) |

- **Por qué falla el baseline:** ya está en `int8` (`949 KB`), usa 55 convoluciones `3×3` densas y su rama residual en `32×32×16` mantiene **3 tensores vivos a la vez** (`3 × 16 KB = 48.0 KB`).
- **Regla clave de competencia:** $\text{score} = 0.5 \cdot \frac{\text{pesos}}{971\,760} + 0.5 \cdot \frac{\text{MACs}}{125\,753\,600}$ cumpliendo Bronce (`≥ 63 %`). Split estricto 45k/5k (`datos.py`), selección 100 % por `val`.

> **Guión oral (1:00–2:15):** Mostrar por qué cuantizar a int8 no alcanza (los 949 KB ya son int8) y explicar físicamente de dónde salen los 48 KB de RAM del baseline: el atajo residual retiene la entrada mientras corren dos convoluciones de 16 KB.

---

## 2. Cómo Funciona Nuestra Red por Dentro (`Red` DWS) *(Informe §2.2)*

1. **`Stem` (`Conv 3×3 + BN + ReLU`):** única convolución densa (`3 → 16` canales). `stride = 1` en Bronce/Plata; `stride = 2` directo en Oro.
2. **Pirámide de bloques `DWS` (MobileNetV1, sin atajo residual):**
   - **Depthwise `3×3` (`groups = Cin`):** un filtro espacial por canal ($9 \cdot C_{\text{in}}$ pesos) + reducción espacial `32 → 16 → 8 → 4`.
   - **Pointwise `1×1` (`groups = 1`):** mezcla lineal entre canales ($C_{\text{in}} \cdot C_{\text{out}}$ pesos).
   - **Ahorro doble:** **~8–9× menos MACs/pesos** que `Conv 3×3` densa y **sólo 2 tensores vivos en RAM** (sin rama residual).
3. **Plegado de `BatchNorm` + `ReLU` *in-place*:** `BN` se fusiona algebraicamente en peso y bias de `Conv` al exportar (costo 0 en MCU).
4. **`GlobalAveragePool (4×4 → 1×1)` + `Linear(C, 100)`:** sin `head` `1×1` intermedio.
5. **`DWS` superó a `Inverted Residual` (MobileNetV2):** **+0.98 pts `int8`** (`64.56 %` vs `63.58 %`) y **-8.8 KB** en `.espdl` porque cada capa extra agrega ~1.4 KB fijos de metadatos.

> **Guión oral (2:15–3:30):** Describir qué hace cada bloque por dentro y por qué en este formato `.espdl` menos capas con bloques DWS rinde mejor y pesa menos que MobileNetV2.

---

## 3. Radiografía Capa por Capa y Perfil de Memoria SRAM *(Informe §2.3)*

![w:760](figuras/perfil_ram_capas.png)

- **Asimetría RAM vs Flash en `bronce/plata.onnx` (`16 → [24, 36, 36, 72, 72, 72, 144, 144] → 100`):**
  - Las primeras 7 capas (`32×32` y `16×16`) fijan el **100 % del pico de RAM (`20.0 KB`)** pero tienen sólo el **5.7 % de los pesos**.
  - Los bloques `4×4` + `Linear(144, 100)` concentran el **71.9 % de los pesos** usando `≤ 5.6 KB` de RAM.
- **Margen ganado en Plata:** podar `48 → 36` canales en `16×16` bajó el pico de `24.0 KB` (límite exacto) a **`20.0 KB`** (`16 KB + 4 KB` en `DW1`).

> **Guión oral (3:30–4:45):** Explicar cómo este perfil medido sobre el ONNX real nos permitió atacar RAM en las capas tempranas y atacar tamaño `.espdl` en las capas profundas `4×4`.

---

## 4. Entrenamiento en GPU y Knowledge Distillation *(Informe §3)*

- **Receta base (`entrenar.py`):** dataset residente en VRAM (~150 MB `uint8`), *RandomCrop* (`pad=4`) + *Flip* en GPU, `SGD` Nesterov (`lr=0.1`, `OneCycleLR` coseno, `wd=5e-4`, `bs=128`, 200 épocas, `AMP float16`), guardando siempre la **mejor época en `val`**.
- **Knowledge Distillation (Hinton) desde `baseline_resnet56.pth` (`72.06 %` float) — mejora gratis en inferencia:**
  $$\mathcal{L} = \alpha T^2 D_{\text{KL}}(\sigma(z_s/T) \parallel \sigma(z_t/T)) + (1-\alpha)\mathcal{L}_{\text{CE}}(z_s, y)$$

| Modelo | Sin KD (`int8`) | Con KD (`int8`) | Hiperparámetros KD | Impacto clave |
|---|---:|---:|---|---|
| `bronce_dws` (`132.4 KB`) | `64.56 %` | `65.01 %` | `α = 0.9, T = 4` | Eleva `val` a `68.42 %` (base para podar) |
| **`plata_dws` (`114.7 KB`)** | `62.83 %` | **`65.43 %`** | `α = 0.9, T = 4` | **+2.60 pts**: supera `63 %` y compite |
| **`oro_dws` (`47.8 KB`)** | `52.46 %` | **`53.46 %`** | `α = 0.5, T = 2` | **+1.00 pt**: evita *capacity gap* (25× menor) |

> **Guión oral (4:45–5:45):** Remarcar que KD no modifica el ONNX exportado y explicar por qué hubo que suavizar `alpha` y `T` en el modelo diminuto de Oro.

---

## 5. Poda Estructurada de Canales y Fine-Tuning (`podar.py`) *(Informe §4)*

- **Cirugía física real (las máscaras de ceros no achican `.espdl` ni MACs):** recorte acoplado de 5 tensores por bloque (`PW out → BN → DW groups → BN_dw → PW_next/Linear in`) en múltiplos de 4 canales, protegiendo el `stem`.
- **Criterio Taylor 1.er orden en `train`:** $I_j = \mathbb{E}[|\sum_{h,w} a_{j,h,w} \frac{\partial \mathcal{L}}{\partial a_{j,h,w}}|]$ evaluado con pérdida KD.
- **Recuperación en 2 fases:** **1) Recalibración de `BatchNorm`** en `train` sin gradientes (**+23.6 pts instantáneos**) → **2) Fine-tuning suave** (40 épocas/ronda, `lr=0.02`, `wd=0` en BN/bias, con KD).

![w:830](figuras/recuperacion_y_ablaciones_poda.png)

> **Guión oral (5:45–7:15):** Mostrar en A cómo recalibrar BN rescata la red antes del fine-tuning y por qué *One-Shot* colapsa a 2.9 %. Mostrar en B que partir de `bronce_dws_kd` (192 ch) le gana por +1.64 pts `int8` a podar `plata_dws_kd` (160 ch) a iguales `2.75 M` MACs.

---

## 6. Problemas Encontrados y Cómo los Resolvimos *(Informe §5)*

| Problema encontrado | Causa / Evidencia experimental | Solución aplicada |
|---|---|---|
| **1. Overhead oculto `.espdl`** | ~1.4 KB fijos por capa (`bronce_ir` pesó +8.8 KB con iguales params). | Bloques `DWS` (2 convs vs 3), sin `head` `1×1` y chequeo estático previo. |
| **2. Pico RAM al filo (24.0 KB)** | `plata_dws` medía `24 576 B` exactos en `16×16×48 ch` (margen 0). | Poda estructurada `48 → 36 ch` bajó el pico global a **`20.0 KB`**. |
| **3. *Capacity gap* en Oro** | Red 25× menor al teacher no asimila `T = 4, α = 0.9`. | KD moderada (`α = 0.5, T = 2`) → **`53.46 %` `int8`**. |
| **4. Podar red chica pierde 63 %** | `plata_dws` podado a `2.75 M` MACs dio `61.67 %` `int8` (no compite). | **Partir de red más ancha (`bronce_dws_kd`, 192 ch) y podar** → **`63.31 %` `int8`**. |
| **5. Brecha PTQ en Ronda 3** | `bronce_unif_r3` (`0.0491`) da **`63.13 %` float** pero cae **-3.36 pts** en `int8`. | Menos canales amplifican outliers de activación → próximo paso: QAT / `ReLU6`. |
| **6. Redondeo GPU vs CPU** | `esp-ppq` en GPU difiere en décimas y hashes variaban bytes del `.espdl`. | Evaluación 100 % oficial en CPU con `PYTHONHASHSEED=0`. |

> **Guión oral (7:15–8:15):** Recorrer los obstáculos reales demostrando comprensión profunda de qué limitó cada etapa y cómo diagnosticamos el cuello de botella de PTQ en la ronda 3.

---

## 7. Resultados Oficiales y Frontera de Pareto *(Informe §6)*

![w:740](figuras/pareto.png)

- **19 modelos evaluados en CPU:** la poda iterativa produjo **4 modelos competitivos** mejores que `0.0767`, llevando el score ganador a **`0.0584` (-23.9 %)**.
- **Descomposición del score `0.0584`:** el **81.3 %** proviene de los pesos (`90.0 KB`) y sólo el **18.7 %** de los MACs (`2.75 M`).

> **Guión oral (8:15–9:15):** Explicar cómo NAS logró el salto grueso, KD desplazó verticalmente la frontera y la poda iterativa sobre `bronce_dws_kd` empujó la curva hacia la izquierda dentro de la zona competitiva `≥ 63 %`.

---

## 8. Despliegue en ESP32-S3, Conclusiones y Trabajo Futuro *(Informe §7)*

![w:840](figuras/resumen_compresion_niveles.png)

- **En el ESP32-S3 real:** Pesos + RAM = **`110.0 KB`** en Bronce/Plata (`59.8 KB` en Oro) → **caben íntegros en los ~300 KB libres de SRAM interna** (0 *cache misses* a Flash SPI), con canales múltiplos de 4/8/16 alineados para **SIMD PIE de 128 bits (`16×int8`)**.
- **Trabajo futuro directo:** aplicar **QAT + `ReLU6`/`Clip` (*in-place*)** sobre `bronce_poda_unif_p35_r3` (`score 0.0491`, que ya supera `63 %` en float) para cerrar la brecha PTQ de `3.36` puntos.
- **100 % reproducible:** `uv sync` → `entrenar.py` → `podar.py` → `evaluar.py`.

> **Guión oral (9:15–10:00):** Cerrar con los factores globales de compresión (`10.5×` menos Flash, `45.7×` menos MACs, `2.4×` menos SRAM), el impacto físico de entrar entero en SRAM interna del ESP32-S3 y quedar abiertos a preguntas y a la corrida en vivo de `evaluar.py`.
