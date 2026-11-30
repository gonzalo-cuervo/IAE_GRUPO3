"""
entrenar.py — entrena un modelo sobre CIFAR-100, con KD opcional.

El modelo puede ser un nombre de modelos.CONFIGS o la ruta a un .json con una cfg de
`modelos.construir` (ver configs/).

Uso:
    uv run python entrenar.py resnet56 --epocas 200                       # baseline
    uv run python entrenar.py resnet20 --epocas 200 --teacher baseline_resnet56.pth  # con KD
    uv run python entrenar.py configs/mi_modelo.json --epocas 200 --nombre mi_modelo

Guarda en salidas/ (o en --salidas): <nombre>.pth (state_dict + cfg), <nombre>.onnx (entrada
[1,3,32,32]) y <nombre>.log.json con la historia de val. El checkpoint guardado es el de la
MEJOR época según la accuracy de val (nunca test), evaluada cada --eval-cada épocas.

Receta: SGD (momentum 0.9, nesterov), lr 0.1 con cosine, weight decay 5e-4,
batch 128, crop+flip, AMP. Con --teacher: pérdida de Hinton,
alpha·T²·KL(softmax(s/T) || softmax(t/T)) + (1−alpha)·CE.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from datos import augment, batches, cargar_splits, normalizar
from modelos import CONFIGS, construir, exportar_onnx


def resolver_cfg(modelo: str) -> dict:
    """Nombre de CONFIGS o ruta a un .json con la cfg."""
    if modelo in CONFIGS:
        return CONFIGS[modelo]
    ruta = Path(modelo)
    if ruta.suffix == ".json" and ruta.exists():
        return json.loads(ruta.read_text())
    raise SystemExit(f"modelo desconocido: {modelo} (opciones: {sorted(CONFIGS)} o un .json)")

SALIDAS = Path(__file__).resolve().parent / "salidas"  # default de --salidas


@torch.no_grad()
def evaluar(modelo, x, y, bs=1000):
    modelo.eval()
    ok = 0
    for xb, yb in batches(x, y, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb.is_cuda):
            ok += (modelo(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", help=f"uno de {sorted(CONFIGS)} o ruta a un .json con la cfg")
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nombre", default=None, help="nombre de salida (default: el del modelo)")
    ap.add_argument("--salidas", type=Path, default=SALIDAS, help="carpeta de salida")
    ap.add_argument("--eval-cada", type=int, default=1, help="evaluar val cada N épocas (default: 1)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.salidas.mkdir(parents=True, exist_ok=True)
    cfg = resolver_cfg(args.modelo)
    nombre = args.nombre or Path(args.modelo).stem

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    modelo = construir(cfg).to(dev).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"[{nombre}] parámetros: {n_params:,}")

    teacher = None
    if args.teacher:
        ck = torch.load(args.teacher, map_location=dev)
        teacher = construir(ck["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        print(f"[{nombre}] KD desde {args.teacher.name} (val {evaluar(teacher, xva, yva):.4f})")

    opt = torch.optim.SGD(modelo.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.wd)
    pasos = args.epocas * ((len(xtr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=pasos,
                                                pct_start=0.05, anneal_strategy="cos",
                                                div_factor=10, final_div_factor=1000)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    hist, mejor, mejor_ep, mejor_estado, t0 = [], -1.0, 0, None, time.time()
    for ep in range(1, args.epocas + 1):
        modelo.train()
        for xb, yb in batches(xtr, ytr, args.bs, shuffle=True):
            xb = augment(xb).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                s = modelo(xb)
                loss = F.cross_entropy(s, yb)
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(F.log_softmax(s.float() / args.T, 1), F.softmax(t.float() / args.T, 1),
                                  reduction="batchmean") * args.T ** 2
                    loss = args.alpha * kd + (1 - args.alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        if ep % args.eval_cada == 0 or ep == args.epocas:
            acc = evaluar(modelo, xva, yva)
            if acc > mejor:
                mejor, mejor_ep = acc, ep
                mejor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
            hist.append({"epoca": ep, "val": acc, "seg": round(time.time() - t0)})
            print(f"[{nombre}] ep {ep:3d}  val {acc:.4f}  (mejor {mejor:.4f} @ {mejor_ep})  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    val_final = hist[-1]["val"]
    modelo.load_state_dict(mejor_estado)  # checkpoint de la mejor época por val
    modelo = modelo.float().to(memory_format=torch.contiguous_format)
    torch.save({"cfg": cfg, "state_dict": modelo.state_dict()}, args.salidas / f"{nombre}.pth")
    exportar_onnx(modelo, args.salidas / f"{nombre}.onnx")
    (args.salidas / f"{nombre}.log.json").write_text(json.dumps(
        {"modelo": args.modelo, "cfg": cfg, "args": {k: str(v) for k, v in vars(args).items()},
         "parametros": n_params, "val_mejor": mejor, "epoca_mejor": mejor_ep,
         "val_final": val_final, "historia": hist}, indent=2))
    print(f"[{nombre}] listo: val mejor {mejor:.4f} (ép. {mejor_ep}), val final {val_final:.4f}, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
