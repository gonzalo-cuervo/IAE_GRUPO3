# Plan de trabajo: TP final de IA Embebida

Este documento traduce el enunciado en una secuencia práctica de trabajo. Especificaciones oficiales:

- CIFAR-100, 100 clases.
- Entrada fija: float `[1, 3, 32, 32]`, RGB normalizado según `datos.py`.
- Salida: 100 logits.
- Modelo oficial: ONNX float exportado con interfaz compatible.
- Cuantización int8 realizada por `evaluar.py` con esp-ppq.
- Objetivo: reducir pesos, MACs y activaciones sin perder la accuracy mínima.
- El test de 10 000 imágenes solo se usa al evaluar el candidato final, nunca para entrenar ni elegir arquitecturas.

## 1. Entorno y datos

Desde la raíz del repositorio:

```powershell
uv sync
```

Luego verificar el baseline antes de modificarlo:

```powershell
uv run python evaluar.py baseline_resnet56.onnx --rapido
uv run python evaluar.py baseline_resnet56.onnx
```

La evaluación rápida permite conocer MACs y el pico de activaciones. La evaluación completa cuantiza el modelo, genera el archivo `.espdl` y mide la accuracy int8.

La primera descarga de CIFAR-100 puede requerir conexión a internet. El caché se guarda en `datasets/cifar100.npz`.

No modificar:

- el split de 45 000/5 000 definido por `datos.py`;
- la normalización RGB de `datos.py`;
- el test como criterio de selección;
- la configuración de cuantización de `evaluar.py`;
- la lista de operaciones permitidas.

## 2. Objetivos por nivel

| Nivel | `.espdl` máximo | Pico máximo | MACs máximos | Accuracy int8 mínima |
|---|---:|---:|---:|---:|
| Bronce | 160 KB | 32 KB | 30 M | 63 % |
| Plata | 128 KB | 24 KB | 8 M | 62 % |
| Oro | 64 KB | 16 KB | 2 M | 52 % |

Los niveles son independientes. No hace falta cumplir Bronce para acreditar Plata u Oro, y se puede entregar un modelo distinto por nivel.

El baseline tiene aproximadamente 949 KB de pesos int8, 125,8 M MACs, 48 KB de activaciones pico y 71,8 % de accuracy int8.

## 3. Fase inicial: obtener una línea base propia

1. Ejecutar y registrar el resultado del baseline.
2. Entrenar el modelo `resnet20` sin knowledge distillation:

```powershell
uv run python entrenar.py resnet20 --epocas 200 --nombre bronce_iter1
```

3. Evaluar el ONNX generado:

```powershell
uv run python evaluar.py salidas/bronce_iter1.onnx --rapido
uv run python evaluar.py salidas/bronce_iter1.onnx
```

4. Anotar accuracy float, accuracy int8, pesos, MACs y pico en una tabla de experimentos.
5. Usar este resultado como punto de partida para alcanzar primero algún nivel.

Prioridad inicial: obtener una arquitectura que cumpla las cuatro columnas de una misma fila antes de optimizar únicamente el score.

## 4. Diagnóstico de métricas

En cada candidato usar `--rapido` para localizar rápidamente el cuello de botella:

```powershell
uv run python evaluar.py mi_modelo.onnx --rapido
```

Interpretar la salida:

- **Pesos excesivos**: reducir canales, capas, bloques o el tamaño del clasificador final.
- **MACs excesivos**: atacar las primeras convoluciones y las resoluciones 32x32; usar depthwise separable o reducir strides.
- **Pico de activaciones excesivo**: reducir canales y evitar ramales residuales que mantienen varios tensores vivos al mismo tiempo.
- **Accuracy baja**: agregar entrenamiento consciente de cuantización, knowledge distillation, regularización y rangos acotados.
- **Caída grande float/int8**: probar QAT, ReLU6 o Clip y recalibrar el pipeline.

Para la cuantización completa se utiliza la consola normal:

```powershell
uv run python evaluar.py mi_modelo.onnx
```

Si hace falta ver el detalle de esp-ppq:

```powershell
uv run python evaluar.py mi_modelo.onnx --verbose
```

## 5. Estrategias recomendadas

No todas las técnicas son necesarias. Aplicarlas en iteraciones pequeñas y medir después de cada cambio.

### Reducción estructurada

- Cambiar `stem` de 16 canales por una configuración menor.
- Reducir canales de las etapas.
- Disminuir la cantidad de bloques básicos.
- Usar bloques `dws` o `ir` disponibles en `modelos.py`.
- Reducir o eliminar el `head`.
- Mantener estructura regular para que pruning estructurado reduzca realmente los tamaños medidos.

Evitar confiar en pruning no estructurado: el evaluador guarda los ceros y no los considera una reducción útil.

### Knowledge distillation

El baseline puede utilizarse como teacher:

```powershell
uv run python entrenar.py resnet20 --epocas 200 --teacher baseline_resnet56.pth --alpha 0.9 --T 4.0 --nombre kd_iter1
```

Experimentar con varias combinaciones de `--alpha` y `--T`, por ejemplo:

- temperatura `2`, `4` y `8`;
- alpha `0.5`, `0.7` y `0.9`;
- seed fija para cada comparación o varias semillas.

Registrar siempre qué arquitectura usó el candidate y qué configuración se evaluó.

### Cuantización robusta

En el repositorio la cuantización final es PTQ fija por `evaluar.py`. Por eso conviene preparar el modelo float antes de exportarlo:

- QAT si el framework y el tiempo lo permiten.
- activaciones acotadas con `ReLU6` o `Clip`;
- evitar rangos muy amplios en activaciones;
- mantener operaciones dentro de `OPS_PERMITIDOS`;
- conservar batch y forma de entrada fijos.

Si la caída float/int8 supera aproximadamente 1-2 puntos, investigar primero rangos y activaciones antes de aumentar el tamaño del modelo.

### Diseño de arquitecturas

Usar `construir(cfg)` en `modelos.py` permite describir modelos sin definir una clase por cada variante.

Ejemplo de candidato compact:

```python
cfg = {
    "stem": (8, 1),
    "stages": [
        ("dws", 16, 2, 1, 1),
        ("dws", 32, 2, 2, 1),
        ("dws", 64, 2, 2, 1),
    ],
    "head": None,
}
```

Este ejemplo no es garantía de calidad ni de cumplimiento: sirve como punto de partida y debe evaluarse.

Probar combinaciones de:

- tipos `basic`, `dws` e `ir`;
- canales pequeños;
- más o menos bloques;
- resolución intermedia;
- `head` opcional;
- una única arquitectura por variante reproducible.

## 6. Técnicas de entrenamiento

Mantener como base:

- SGD con momentum y Nesterov;
- cosine learning rate;
- weight decay;
- batch de 128;
- random crop con padding y flip horizontal;
- 200 épocas como punto de partida;
- semilla reproducible.

Si solo existe CPU o el entrenamiento es muy lento:

1. reducir primero el tamaño del modelo;
2. probar de 100 a 150 épocas;
3. medir curvas de validación;
4. conservar el mejor checkpoint por accuracy de val;
5. no usar accuracy de test para detener o elegir el entrenamiento.

Cada ejecución debe guardar un nombre distinto y su log JSON. Si se usa una variante de `entrenar.py`, documentar los cambios en el código y en el informe.

## 7. Exportación y evaluación

Exportar desde PyTorch con:

```python
from modelos import exportar_onnx

exportar_onnx(mi_modelo, "mi_modelo.onnx")
```

Antes de evaluar, verificar:

- entrada `[1, 3, 32, 32]`;
- salida `[1, 100]`;
- opset 13;
- modelo limpio y simplificado;
- todas las operaciones entre las permitidas por `evaluar.py`;
- archivo ONNX guardado junto a su código y configuración.

Comandos oficiales:

```powershell
uv run python evaluar.py mi_modelo.onnx --rapido
uv run python evaluar.py mi_modelo.onnx --device cpu
uv run python evaluar.py mi_modelo.onnx --json resultados.json
```

Usar CPU para el resultado oficial. CUDA puede acelerar y sirve para iterar, pero puede producir diferencias en redondeo int8.

## 8. Competencia

Solo compiten los modelos que cumplen **todo** Bronce, incluida accuracy int8 mayor o igual a 63 %.

Se guarda un solo modelo por grupo: el de menor score entre sus candidatos competitivos.

```text
score = 0.5 * pesos_del_modelo / 971760
      + 0.5 * MACs_del_modelo / 125753600
```

En caso de empate se ordena por mayor accuracy int8 y luego por fecha de entrega.

Por esto conviene mantener varios candidatos distintos: uno puede ganar Plata, otro Oro y otro maximizar el score de competencia.

## 9. Registro de experimentos

Crear una tabla y completar una fila por cada candidato:

| ID | Arquitectura | Entrenamiento | Params | Val float | Val int8 | Test int8 oficial | Pesos | MACs | Pico | Nivel | Score |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|

No registrar test hasta la evaluación final. Para comparar candidatos, usar principalmente:

- accuracy de validación;
- pesos;
- MACs;
- pico de activaciones;
- caída float/int8;
- número de epochs;
- semillas;
- logs JSON.

Guardar el camino completo:

- scripts modificados;
- configuración de cada arquitectura;
- checkpoints `.pth`;
- ONNX finales;
- archivos `.espdl`;
- logs de entrenamiento;
- resultados JSON de `evaluar.py`;
- gráfico accuracy vs score.

## 10. Entrega intermedia

Fechas opcionales:

- jueves 3/12;
- jueves 10/12.

Para cada entrega intermedia:

1. subir al menos un ONNX válido;
2. publicar métricas oficiales obtenidas con `evaluar.py`;
3. conservar un candidato que ya alcance al menos un nivel;
4. documentar qué técnica cambió respecto del candidato anterior;
5. no usar entregas intermedias para revelar o optimizar contra el test.

Una entrega válida temprana sirve más que una arquitectura perfecta que llegue tarde y no funcione.

## 11. Entrega final

Fecha límite: miércoles 16/12 a las 23:59.

La entrega debe incluir:

- [ ] `bronce.onnx`, `plata.onnx` y `oro.onnx`, si se acredita cada nivel por separado;
- [ ] un único ONNX si el mismo modelo cumple varios niveles;
- [ ] el código completo de entrenamiento, compresión y exportación;
- [ ] configuraciones o nombres de arquitectura;
- [ ] semillas y comandos de ejecución;
- [ ] checkpoints necesarios para reproducir;
- [ ] archivos `.espdl` opcionales o generados por el evaluador;
- [ ] informe breve en `README.md`;
- [ ] gráfico de accuracy frente a score;
- [ ] tabla de resultados oficiales generados por `evaluar.py`;
- [ ] explicación de qué técnicas probaron, qué funcionó y qué no.

## 12. Informe obligatorio

El informe debe responder al menos:

1. ¿Cuál fue el punto de partida?
2. ¿Qué arquitecturas probaron?
3. ¿Qué técnica redujo MACs?
4. ¿Qué técnica redujo pesos?
5. ¿Qué técnica redujo el pico de activaciones?
6. ¿Dónde aparece el pico y por qué?
7. ¿Qué cambios protegieron la accuracy durante la cuantización?
8. ¿Qué candidatos alcanzaron cada nivel?
9. ¿Qué modelo compite y cuál es su score?
10. ¿Qué se intentó y no funcionó?
11. ¿Cómo se reproduce la entrega paso a paso?

El informe debe separar claramente resultados de val, float y int8. No presentar solo los mejores números sin explicar el proceso.

## 13. Preparación de la presentación

Presentación aproximada: 10 minutos.

Preparar:

1. problema y restricción de hardware;
2. arquitectura baseline y sus métricas;
3. camino de compresión seguido;
4. resultados por nivel;
5. técnica con mayor impacto;
6. trade-off de accuracy, tamaño y MACs;
7. modelo elegido para competir;
8. demostración de `evaluar.py`;
9. explicación de cómo reproducir el entrenamiento;
10. límites y trabajos que no dieron resultado.

El ganador de la competencia debe poder correr `evaluar.py` sobre su entrega sin reentrenar en vivo y explicar el proceso completo.

## 14. Checklist antes de entregar

- [ ] El modelo tiene una entrada `[1, 3, 32, 32]`.
- [ ] El modelo devuelve `[1, 100]`.
- [ ] El ONNX usa opset 13.
- [ ] Todas las ops están permitidas por `evaluar.py`.
- [ ] Los resultados finales se obtienen con CPU.
- [ ] El archivo se evaluó sin usar el test para elegirlo.
- [ ] Se comprobaron pesos, MACs, activaciones y accuracy int8.
- [ ] Cada nivel reclamado cumple las cuatro columnas completas.
- [ ] El modelo competidor cumple Bronce completo.
- [ ] El score fue calculado a partir de los valores oficiales.
- [ ] El repositorio contiene instrucciones para reentrenar.
- [ ] Las semillas están fijadas o documentadas.
- [ ] Los checkpoints permiten recuperar el modelo entregado.
- [ ] Los resultados son reproducibles dentro de un margen razonable.
