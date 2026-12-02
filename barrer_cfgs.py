"""
barrer_cfgs.py — estimación local y rápida de pesos, MACs y pico de cfgs de `modelos.construir`.

Sirve para explorar arquitecturas sin GPU y sin onnxsim (que no corre en macOS arm64). Reusa
`contar_macs` y `pico_activaciones` de `evaluar.py` sobre el ONNX exportado SIN simplificar, así que:
  - MACs: iguales a los oficiales.
  - Pico: ~1-2 KB por encima del oficial (estimación conservadora).
  - Pesos: estimados como params + ~1.4 KB por capa Conv/Gemm (calibrado contra `.espdl` reales;
    error de ~0.5 KB). El tamaño real sólo sale de `evaluar.py`.
Los números oficiales son siempre los de `evaluar.py` (en Colab).

Uso:
    uv run python barrer_cfgs.py configs/*.json
    uv run python barrer_cfgs.py resnet20 configs/oro_dws.json
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import onnx

import evaluar
from modelos import CONFIGS, construir, exportar_onnx

BYTES_POR_CAPA = 1400  # overhead aproximado del .espdl por capa (bias + metadatos)
REGLAS = json.loads((Path(__file__).resolve().parent / "reglas.json").read_text())


def medir(cfg: dict) -> dict:
    modelo = construir(cfg)
    params = sum(p.numel() for p in modelo.parameters())
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "m.onnx"
        exportar_onnx(modelo, ruta)
        m = onnx.load(str(ruta))
    shapes = evaluar._shapes(m)
    capas = sum(n.op_type in ("Conv", "Gemm") for n in m.graph.node)
    pico, donde = evaluar.pico_activaciones(m, shapes)
    pesos = params + BYTES_POR_CAPA * capas
    macs = evaluar.contar_macs(m, shapes)
    niveles = [n["nombre"] for n in REGLAS["niveles"]
               if pesos <= n["pesos_max"] and pico <= n["activ_max"] and macs <= n["macs_max"]]
    score = 0.5 * pesos / REGLAS["base_bytes"] + 0.5 * macs / REGLAS["base_macs"]
    return {"params": params, "capas": capas, "pesos": pesos, "macs": macs, "pico": pico,
            "pico_en": donde, "niveles": niveles, "score": score}


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        cfg = CONFIGS[arg] if arg in CONFIGS else json.loads(Path(arg).read_text())
        r = medir(cfg)
        print(f"{Path(arg).stem:24s} params {r['params'] / 1e3:6.1f}k  capas {r['capas']:2d}  "
              f"~pesos {r['pesos'] / 1024:6.1f} KB  MACs {r['macs'] / 1e6:6.2f} M  "
              f"~pico {r['pico'] / 1024:5.1f} KB  ~score {r['score']:.3f}  "
              f"niveles(sin acc): {', '.join(r['niveles']) or '-'}")


if __name__ == "__main__":
    main()
