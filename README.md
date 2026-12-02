# IAE_GRUPO3 — TP final: competencia de compresión (CIFAR-100 → ESP32-S3)

Trabajo práctico final de **Inteligencia Artificial Embebida** (CEIA / CESE, edición a25).

El objetivo es comprimir una ResNet-56 que clasifica CIFAR-100 hasta que entre en un **ESP32-S3
sin PSRAM**, cumpliendo los niveles Bronce, Plata y Oro del enunciado. Las métricas son las de
`evaluar.py` (int8 simulado con esp-ppq). El enunciado completo está en
[`ENUNCIADO.md`](ENUNCIADO.md).

> Este README es también el **informe** de la entrega y se completa a medida que avanzamos.

## Requisitos por nivel

| Nivel  | Pesos (`.espdl`) | Pico de activaciones | MACs   | Accuracy int8 |
|--------|-----------------:|---------------------:|-------:|--------------:|
| Bronce | ≤ 160 KB         | ≤ 32 KB              | ≤ 30 M | ≥ 63 %        |
| Plata  | ≤ 128 KB         | ≤ 24 KB              | ≤ 8 M  | ≥ 62 %        |
| Oro    | ≤ 64 KB          | ≤ 16 KB              | ≤ 2 M  | ≥ 52 %        |

`score = ½ · pesos / pesos_baseline + ½ · MACs / MACs_baseline`. Menor es mejor y el baseline
vale 1.

## Punto de partida: baseline ResNet-56

Lo corrimos con `evaluar.py` (CPU) y reproduce los valores del enunciado: 859 492 parámetros,
949.0 KB de `.espdl`, 125.75 M MACs, pico de 48 KB (en el primer stage a 32×32, donde un bloque
residual mantiene vivos entrada, intermedio y salida de 32×32×16), 72.06 % float y 71.83 % int8.
No cumple ningún nivel: le sobran ~6× pesos, ~4× MACs y 1.5× pico respecto de Bronce.

## Resultados

Todas las métricas salen de `evaluar.py` en CPU. "Val" es la accuracy float sobre el split de
validación (5 000 imágenes), la única que usamos para elegir modelos. "Test int8" es la oficial.

| ID | Modelo / técnica | Params | Val float | Test float | Test int8 | Pesos | MACs | Pico | Niveles | Score |
|----|------------------|-------:|----------:|-----------:|----------:|------:|-----:|-----:|---------|------:|
| 0 | Baseline ResNet-56 | 859 492 | — | 72.06 % | 71.83 % | 949.0 KB | 125.75 M | 48.0 KB | ninguno | 1.0000 |
| 1 | `bronce_dws_e200`: stem 32×32 + 8 DWS, sin KD | 109 476 | 66.60 % | 65.81 % | 64.56 % | 132.4 KB | 4.34 M | 24.0 KB | Bronce | 0.0870 |
| 2 | `bronce_ir_e200`: stem 32×32 + inverted residuals, sin KD | 113 684 | 65.46 % | 64.95 % | 63.58 % | 141.2 KB | 4.36 M | 24.0 KB | Bronce | 0.0917 |
| 3 | `bronce_dws_kd_a09_t4_e200`: id. 1 + KD (α 0.9, T 4) | 109 476 | 68.42 % | 67.16 % | 65.01 % | 132.4 KB | 4.34 M | 24.0 KB | Bronce | 0.0870 |
| 4 | `plata_dws_e200`: DWS más angosto (160 canales al final), sin KD | 91 556 | 65.84 % | 64.65 % | 62.83 % | 114.7 KB | 4.10 M | 24.0 KB | Plata | 0.0767 |
| 5 | **`plata_dws_kd_a09_t4_e200`**: id. 4 + KD (α 0.9, T 4) | 91 556 | 67.78 % | 67.24 % | **65.43 %** | 114.7 KB | 4.10 M | 24.0 KB | **Bronce, Plata** | **0.0767** |
| 6 | `oro_dws_e200`: stem stride 2 + 4 DWS, sin KD | 34 516 | 53.12 % | 53.46 % | 52.46 % | 47.8 KB | 0.94 M | 12.0 KB | Oro | 0.0289 |
| 7 | **`oro_dws_kd_a05_t2_e200`**: id. 6 + KD suave (α 0.5, T 2) | 34 516 | 54.60 % | 54.52 % | **53.46 %** | 47.8 KB | 0.94 M | 12.0 KB | **Oro** | 0.0289 |

Todas las corridas: 200 épocas, seed 0, SGD nesterov + OneCycle coseno, wd 5e-4, bs 128,
crop+flip, checkpoint de la mejor época por val. "Params" es lo que cuenta `evaluar.py` tras
simplificar (BN plegada en la conv). El score sólo vale para la competencia si se cumple la fila
completa de Bronce (ids 1, 2, 3 y 5).

_Gráfico accuracy int8 vs score (frontera de Pareto): pendiente._

## Camino recorrido

_Borrador; se completa a medida que avanzamos._

1. **Medir el baseline y ver dónde está el problema.** El pico y la mayoría de los MACs están en el
   primer stage a 32×32. Los pesos (949 KB) son el límite más lejano.
2. **Diseño de arquitectura (NAS manual) con convoluciones separables.** En vez de podar la
   ResNet-56, diseñamos redes chicas con `modelos.construir` y medimos pesos, MACs y pico **antes
   de entrenar**: exportamos cada cfg sin entrenar y la pasamos por `evaluar.py` (el tamaño del
   `.espdl` no depende del valor de los pesos). Ideas clave:
   - stem de 16 canales a 32×32 y bajar enseguida a 16×16 (a 32×32 no entran más de ~16 canales
     con 32 KB de pico);
   - bloques depthwise separable (MobileNetV1) sin atajo: el pico queda en ~2 tensores;
   - canales anchos sólo a 8×8 y 4×4, donde los tensores son chicos;
   - sin `head` 1×1. El `.espdl` agrega ~1.5 KB por capa además de 1 B por peso.
   - Para Oro, stem con stride 2 (todo a 16×16 o menos).
3. **Familias.** DWS le ganó a inverted residual (MobileNetV2) con parámetros parecidos: 64.56 %
   vs 63.58 % int8, y la IR pesa más en el `.espdl` (más capas).
4. **Knowledge distillation** desde el baseline. Mejoró a todos los modelos: +0.5 a +2.6 puntos
   int8. Para el modelo de Oro usamos KD suave (α 0.5, T 2) por el *capacity gap* y también ayudó
   (+1.0). Gracias a KD, el modelo de Plata pasa también la accuracy de Bronce y compite.
5. **Cuantización.** Con PTQ (la de `evaluar.py`) perdemos 1–2 puntos de float a int8.
   Pendiente: QAT para recuperar parte.

## Cómo reproducir

### Entorno

```bash
uv sync    # Python 3.10–3.11, dependencias fijadas en uv.lock (incluye esp-ppq)
```

### Entrenamiento (Google Colab con GPU)

Entrenamos en Colab porque `entrenar.py` usa CUDA + AMP. El notebook
[`TP_colab.ipynb`](TP_colab.ipynb) hace todo el flujo: setup, chequeo del baseline, chequeo
estático de las cfgs, entrenamiento, evaluación oficial y tabla de experimentos. Las salidas van a
Google Drive (`MyDrive/IAE_GRUPO3/salidas/`). A mano:

```bash
!pip install uv
!git clone <url-del-repo> && cd IAE_GRUPO3
!uv sync
!uv run python entrenar.py configs/<modelo>.json --epocas 200 --nombre <nombre>
# con knowledge distillation desde el baseline:
!uv run python entrenar.py configs/<modelo>.json --epocas 200 --teacher baseline_resnet56.pth --alpha 0.9 --T 4 --nombre <nombre>
```

Las salidas (`.pth`, `.onnx` y `.log.json`) quedan en `salidas/`, que está versionada en git.

Comandos exactos de los modelos entregados (en Colab, GPU):

```bash
# Bronce + Plata (y competencia)
uv run python entrenar.py configs/plata_dws.json --epocas 200 --seed 0 --teacher baseline_resnet56.pth --alpha 0.9 --T 4 --nombre plata_dws_kd_a09_t4_e200
# Oro
uv run python entrenar.py configs/oro_dws.json --epocas 200 --seed 0 --teacher baseline_resnet56.pth --alpha 0.5 --T 2 --nombre oro_dws_kd_a05_t2_e200
```

En una GPU de Colab, 200 épocas tardan ~13 min sin KD y ~24 min con KD.

Para explorar cfgs localmente (sin GPU ni onnxsim):
`uv run python barrer_cfgs.py configs/*.json` estima pesos, MACs y pico con las mismas funciones
de `evaluar.py`. Es sólo una guía; los números válidos son los de `evaluar.py`.

### Evaluación (oficial, en CPU, en Colab)

`evaluar.py` depende de `onnxsim==0.4.36`, que no tiene wheel para macOS arm64 (en Mac compila pero da *segfault*). Por eso todas las evaluaciones se corren en Colab (Linux x86_64), en CPU.

```bash
uv run python evaluar.py salidas/<nombre>.onnx --rapido                          # MACs, pico, ops (segundos)
uv run python evaluar.py salidas/<nombre>.onnx --json salidas/<nombre>.eval.json # evaluación completa
```

### Cambios a los scripts provistos

- `entrenar.py` acepta como modelo un nombre de `modelos.CONFIGS` **o** la ruta a un `.json` con la
  configuración de `modelos.construir` (ver `configs/`).
- `entrenar.py` evalúa en val cada `--eval-cada` épocas (por defecto 1) y guarda y exporta el
  checkpoint de la **mejor época según val**, no el de la última. El log registra `val_mejor`,
  `epoca_mejor` y `val_final`. El test nunca se usa para elegir.
- `salidas/` dejó de estar en `.gitignore` para versionar los resultados (salvo los `.espdl` y
  los `.json` auxiliares que genera esp-ppq, que `evaluar.py` regenera).
- Agregamos `barrer_cfgs.py` (exploración local de cfgs) y `TP_colab.ipynb` (flujo en Colab).
- `datos.py`, `evaluar.py` y `reglas.json` **no se modificaron**.

## Entregables

Los tres `.onnx` de la raíz son copias exactas de corridas en `salidas/` (mismo checksum). Un
mismo modelo cubre Bronce y Plata.

| Archivo | Corrida (`salidas/`) | Cfg y entrenamiento | Test int8 | Pesos | MACs | Pico | Niveles | Score |
|---------|----------------------|---------------------|----------:|------:|-----:|-----:|---------|------:|
| `bronce.onnx`, `plata.onnx` | `plata_dws_kd_a09_t4_e200` | `configs/plata_dws.json`, 200 épocas, KD α 0.9 T 4, seed 0 | 65.43 % | 114.7 KB | 4.10 M | 24.0 KB | Bronce, Plata | 0.0767 |
| `oro.onnx` | `oro_dws_kd_a05_t2_e200` | `configs/oro_dws.json`, 200 épocas, KD α 0.5 T 2, seed 0 | 53.46 % | 47.8 KB | 0.94 M | 12.0 KB | Oro | 0.0289 |

- **Modelo que compite:** `plata_dws_kd_a09_t4_e200` (`bronce.onnx`), score 0.0767. Es el de menor
  score entre los que cumplen la fila completa de Bronce.
- Los resultados oficiales de cada uno están en `salidas/<corrida>.eval.json`, el checkpoint en
  `salidas/<corrida>.pth` y los comandos para reentrenarlos en la sección anterior.
- Márgenes: el pico de `plata.onnx` está justo en el límite de Plata (24 KB) y `oro.onnx` supera
  el 52 % por 1.5 puntos.
- Gráfico de Pareto: _pendiente_.
