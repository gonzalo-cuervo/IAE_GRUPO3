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

_Resultado de `evaluar.py` (CPU) sobre `baseline_resnet56.onnx`: ver la tabla de resultados más
abajo._

## Resultados

Todas las métricas salen de `evaluar.py` en CPU. "Val" es la accuracy float sobre el split de
validación (5 000 imágenes), la única que usamos para elegir modelos. "Test int8" es la oficial.

| ID | Modelo / técnica | Params | Val float | Test float | Test int8 | Pesos | MACs | Pico | Niveles | Score |
|----|------------------|-------:|----------:|-----------:|----------:|------:|-----:|-----:|---------|------:|
| 0 | Baseline ResNet-56 (valores del enunciado, a confirmar con nuestra corrida) | 859 492 | — | 72.06 % | 71.83 % | 949.0 KB | 125.75 M | 48.0 KB | ninguno | 1.0000 |

_Gráfico accuracy int8 vs score (frontera de Pareto): pendiente._

## Camino recorrido

_Pendiente: qué técnicas probamos, en qué orden, qué funcionó, qué no y por qué._

## Cómo reproducir

### Entorno

```bash
uv sync    # Python 3.10–3.11, dependencias fijadas en uv.lock (incluye esp-ppq)
```

### Entrenamiento (Google Colab con GPU)

Entrenamos en Colab porque `entrenar.py` usa CUDA + AMP:

```bash
!pip install uv
!git clone <url-del-repo> && cd IAE_GRUPO3
!uv sync
!uv run python entrenar.py configs/<modelo>.json --epocas 200 --nombre <nombre>
# con knowledge distillation desde el baseline:
!uv run python entrenar.py configs/<modelo>.json --epocas 200 --teacher baseline_resnet56.pth --alpha 0.9 --T 4 --nombre <nombre>
```

Las salidas (`.pth`, `.onnx` y `.log.json`) quedan en `salidas/`, que está versionada en git.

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
- `salidas/` dejó de estar en `.gitignore` para versionar los resultados.
- `datos.py`, `evaluar.py` y `reglas.json` **no se modificaron**.

## Entregables

- `bronce.onnx`, `plata.onnx`, `oro.onnx`: _pendientes_.
- Modelo que compite: _pendiente_.
