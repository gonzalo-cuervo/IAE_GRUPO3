"""
podar.py — poda estructurada de canales + fine-tuning (con KD opcional) para redes DWS.

Toma un checkpoint entrenado (.pth generado por entrenar.py), elimina físicamente canales
de salida/entrada en los bloques DWS (reduciendo de verdad parámetros, archivo .espdl, MACs
y pico de activaciones medidos por evaluar.py) y recupera accuracy con fine-tuning corto.

Soporta tanto poda directa en un paso (--rondas 1, one-shot) como poda iterativa progresiva
(--rondas N, podando gradualmente hasta alcanzar --ratio acumulado y haciendo fine-tuning en
cada escalón). Cada ronda exporta .pth, .onnx y .log.json compatibles con evaluar.py y con la
tabla de experimentos de TP_colab.ipynb.

Uso:
    # Poda iterativa (3 rondas hasta -30 % de canales, 40 épocas de fine-tuning con KD por ronda)
    uv run python podar.py salidas/plata_dws_kd_a09_t4_e200.pth \\
        --ratio 0.30 --rondas 3 --epocas 40 --lr 0.02 \\
        --teacher baseline_resnet56.pth --alpha 0.9 --T 4.0 \\
        --nombre plata_dws_poda_iter

    # Poda one-shot (-25 % de canales en un paso + 60 épocas de fine-tuning con KD)
    uv run python podar.py salidas/plata_dws_kd_a09_t4_e200.pth \\
        --ratio 0.25 --rondas 1 --epocas 60 --lr 0.02 \\
        --teacher baseline_resnet56.pth --alpha 0.9 --T 4.0 \\
        --nombre plata_dws_poda_oneshot

    # Poda desde modelo más grande (ej. bronce_dws_kd -> tamaño Plata/chico)
    uv run python podar.py salidas/bronce_dws_kd_a09_t4_e200.pth \\
        --ratio 0.35 --rondas 3 --epocas 40 --lr 0.02 \\
        --teacher baseline_resnet56.pth --alpha 0.9 --T 4.0 \\
        --nombre bronce_a_plata_poda
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import barrer_cfgs
from datos import augment, batches, cargar_splits, normalizar
from entrenar import SALIDAS, evaluar
from modelos import DWS, Red, construir, exportar_onnx


# ---------------------------------------------------------------------------
# Inspección y recorte físico de canales en redes DWS
# ---------------------------------------------------------------------------

def validar_red_dws(cfg: dict) -> None:
    tipos = {etapa[0] for etapa in cfg.get("stages", [])}
    no_dws = tipos - {"dws"}
    if no_dws:
        raise SystemExit(
            f"podar.py soporta redes con bloques 'dws'; el checkpoint contiene {sorted(no_dws)}."
        )


def canales_frontera(modelo: Red, tiene_head: bool) -> list[int]:
    """Devuelve la lista de canales [C_stem, C_dws1, ..., C_dwsM, (C_head)]."""
    n_dws = len(modelo.features) - 1 - (1 if tiene_head else 0)
    cs = [modelo.features[0][0].out_channels]
    for b in range(1, n_dws + 1):
        blk: DWS = modelo.features[b]  # type: ignore[assignment]
        cs.append(blk.f[1][0].out_channels)
    if tiene_head:
        cs.append(modelo.features[n_dws + 1][0].out_channels)
    return cs


def _escala_bn_plegada(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> torch.Tensor:
    """Peso efectivo de conv tras plegar BatchNorm: w * gamma / sqrt(var + eps)."""
    escala = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    return conv.weight.detach() * escala.view(-1, 1, 1, 1)


@torch.no_grad()
def importancia_l1_bn(modelo: Red, tiene_head: bool) -> list[torch.Tensor]:
    """Importancia estructural sin datos por canal en cada frontera.

    Combina la norma L1 del filtro productor (con su BatchNorm plegada),
    la ganancia L1 del filtro depthwise siguiente (si existe) y el impacto L1
    medio sobre la capa consumidora (pointwise 1x1 o clasificador Linear).
    """
    n_dws = len(modelo.features) - 1 - (1 if tiene_head else 0)
    imps: list[torch.Tensor] = []

    # Productores de cada frontera: (conv, bn)
    productores: list[tuple[nn.Conv2d, nn.BatchNorm2d]] = [
        (modelo.features[0][0], modelo.features[0][1])
    ]
    for b in range(1, n_dws + 1):
        blk: DWS = modelo.features[b]  # type: ignore[assignment]
        productores.append((blk.f[1][0], blk.f[1][1]))
    if tiene_head:
        h = modelo.features[n_dws + 1]
        productores.append((h[0], h[1]))

    for idx, (p_conv, p_bn) in enumerate(productores):
        w_prod = _escala_bn_plegada(p_conv, p_bn)
        s_prod = w_prod.abs().mean(dim=(1, 2, 3))  # [C]

        if idx < n_dws:
            # La frontera alimenta al bloque DWS (idx + 1): pasa por dw y entra a pw
            sig: DWS = modelo.features[idx + 1]  # type: ignore[assignment]
            w_dw = _escala_bn_plegada(sig.f[0][0], sig.f[0][1])
            s_dw = w_dw.abs().mean(dim=(1, 2, 3))  # [C]
            w_pw = _escala_bn_plegada(sig.f[1][0], sig.f[1][1])
            s_cons = w_pw.abs().mean(dim=(0, 2, 3))  # [C]
            imp = s_prod * s_dw * s_cons
        elif idx == n_dws and tiene_head:
            h = modelo.features[n_dws + 1]
            w_h = _escala_bn_plegada(h[0], h[1])
            s_cons = w_h.abs().mean(dim=(0, 2, 3))
            imp = s_prod * s_cons
        else:
            # Última frontera antes de Linear(C, num_clases)
            s_cons = modelo.fc.weight.detach().abs().mean(dim=0)
            imp = s_prod * s_cons

        imps.append(imp.float().cpu())
    return imps


def importancia_taylor(
    modelo: Red,
    tiene_head: bool,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    bs: int = 128,
    n_batches: int = 16,
    teacher: nn.Module | None = None,
    alpha: float = 0.9,
    T: float = 4.0,
) -> list[torch.Tensor]:
    """Importancia de Taylor de 1.er orden |dL/da * a| medida sobre batches de train.

    Se engancha exactamente a la entrada de cada capa que mezcla canales (pointwise 1x1,
    head 1x1 o Linear final), donde anular el canal j equivale exactamente a podar la
    frontera j (productor + depthwise). Usa sólo train, nunca val ni test.
    """
    was_training = modelo.training
    modelo.eval()  # no alterar running_mean/running_var mientras medimos sensibilidad

    n_dws = len(modelo.features) - 1 - (1 if tiene_head else 0)
    cs = canales_frontera(modelo, tiene_head)
    acum = [torch.zeros(c, dtype=torch.float64) for c in cs]
    capturas: dict[int, torch.Tensor] = {}
    handles = []

    def registrar_entrada(idx_frontera: int):
        def _hook(_mod, inp):
            t = inp[0]
            if t.requires_grad:
                t.retain_grad()
                capturas[idx_frontera] = t
        return _hook

    for idx in range(n_dws):
        blk_sig: DWS = modelo.features[idx + 1]  # type: ignore[assignment]
        handles.append(blk_sig.f[1][0].register_forward_pre_hook(registrar_entrada(idx)))

    if tiene_head:
        handles.append(modelo.features[n_dws + 1][0].register_forward_pre_hook(registrar_entrada(n_dws)))
        handles.append(modelo.fc.register_forward_pre_hook(registrar_entrada(n_dws + 1)))
    else:
        handles.append(modelo.fc.register_forward_pre_hook(registrar_entrada(n_dws)))

    vistos = 0
    try:
        for xb, yb in batches(xtr, ytr, bs, shuffle=True):
            capturas.clear()
            modelo.zero_grad(set_to_none=True)
            xb_aug = augment(xb).detach().requires_grad_(True)
            s = modelo(xb_aug)
            loss = F.cross_entropy(s, yb)
            if teacher is not None:
                with torch.no_grad():
                    t = teacher(xb_aug)
                kd = F.kl_div(
                    F.log_softmax(s.float() / T, 1),
                    F.softmax(t.float() / T, 1),
                    reduction="batchmean",
                ) * (T ** 2)
                loss = alpha * kd + (1.0 - alpha) * loss
            loss.backward()

            for idx, act in capturas.items():
                if act.grad is None:
                    continue
                prod = act.detach().float() * act.grad.detach().float()
                if prod.ndim == 4:
                    # Suma espacial por muestra, promedio de magnitud sobre el batch
                    imp_b = prod.sum(dim=(2, 3)).abs().mean(dim=0)
                else:
                    imp_b = prod.abs().mean(dim=0)
                acum[idx] += imp_b.double().cpu()

            vistos += 1
            if vistos >= n_batches:
                break
    finally:
        for h in handles:
            h.remove()
        modelo.zero_grad(set_to_none=True)
        modelo.train(was_training)

    denom = max(vistos, 1)
    return [(a / denom).float() for a in acum]


def _redondear_objetivo(objetivo: float, actual: int, min_canales: int, multiplo: int) -> int:
    piso = min(actual, max(1, min_canales))
    if multiplo > 1 and actual >= multiplo:
        piso = max(piso, multiplo)
        k = int(round(objetivo / multiplo)) * multiplo
    else:
        k = int(round(objetivo))
    return max(piso, min(actual, k))


def seleccionar_canales(
    importancias: list[torch.Tensor],
    canales_iniciales: list[int],
    ratio_acumulado: float,
    modo: str = "uniforme",
    multiplo: int = 4,
    min_canales: int = 8,
    podar_stem: bool = False,
) -> list[torch.Tensor]:
    """Elige los índices de canales a conservar en cada frontera para alcanzar ratio_acumulado."""
    actuales = [len(imp) for imp in importancias]
    podables = [podar_stem or (i > 0) for i in range(len(importancias))]

    if modo == "uniforme":
        elegidos: list[torch.Tensor] = []
        for i, imp in enumerate(importancias):
            if not podables[i]:
                elegidos.append(torch.arange(actuales[i], dtype=torch.long))
                continue
            obj = canales_iniciales[i] * (1.0 - ratio_acumulado)
            k = _redondear_objetivo(obj, actuales[i], min_canales, multiplo)
            top = torch.topk(imp, k=k, largest=True).indices
            elegidos.append(torch.sort(top).values.long())
        return elegidos

    if modo == "global":
        # Normalización L2 por capa (Molchanov et al.) + selección por bloques de tamaño `multiplo`
        objetivo_total = int(round(
            sum(c0 for c0, p in zip(canales_iniciales, podables) if p) * (1.0 - ratio_acumulado)
        ))
        retenidos: list[list[int]] = [[] for _ in importancias]
        candidatos: list[tuple[float, int, list[int]]] = []
        actual_podable = 0

        for i, imp in enumerate(importancias):
            if not podables[i]:
                retenidos[i] = list(range(actuales[i]))
                continue
            norma = torch.linalg.vector_norm(imp, ord=2).item()
            imp_norm = imp / (norma + 1e-12)
            orden = torch.argsort(imp_norm, descending=True).tolist()
            piso = _redondear_objetivo(0.0, actuales[i], min_canales, multiplo)
            retenidos[i].extend(orden[:piso])
            actual_podable += piso

            resto = orden[piso:]
            paso = max(1, multiplo)
            for j in range(0, len(resto), paso):
                grupo = resto[j:j + paso]
                score_grupo = float(imp_norm[grupo].mean().item())
                candidatos.append((score_grupo, i, grupo))

        candidatos.sort(key=lambda t: t[0], reverse=True)
        for _score, idx_capa, grupo in candidatos:
            if actual_podable >= objetivo_total:
                break
            retenidos[idx_capa].extend(grupo)
            actual_podable += len(grupo)

        return [torch.tensor(sorted(r), dtype=torch.long) for r in retenidos]

    raise ValueError(f"modo desconocido: {modo}")


def _copiar_bn(dst: nn.BatchNorm2d, src: nn.BatchNorm2d, idx: torch.Tensor) -> None:
    dst.weight.copy_(src.weight[idx])
    dst.bias.copy_(src.bias[idx])
    dst.running_mean.copy_(src.running_mean[idx])
    dst.running_var.copy_(src.running_var[idx])
    dst.num_batches_tracked.copy_(src.num_batches_tracked)


def _compactar_stages_dws(bloques: list[tuple[int, int]]) -> list[list]:
    """Compacta bloques consecutivos (cout, stride) cuando comparten cout y el siguiente tiene stride 1."""
    stages: list[list] = []
    for cout, stride in bloques:
        if stages and stages[-1][1] == cout and stride == 1:
            stages[-1][2] += 1
        else:
            stages.append(["dws", int(cout), 1, int(stride), 1])
    return stages


@torch.no_grad()
def recortar_red_dws(modelo: Red, cfg_actual: dict, indices: list[torch.Tensor]) -> tuple[Red, dict]:
    """Construye una nueva Red(cfg_podada) con tensores físicamente más chicos y copia los pesos."""
    dev = next(modelo.parameters()).device
    tiene_head = bool(cfg_actual.get("head"))
    n_dws = len(modelo.features) - 1 - (1 if tiene_head else 0)

    bloques_nuevos: list[tuple[int, int]] = []
    for b in range(1, n_dws + 1):
        blk: DWS = modelo.features[b]  # type: ignore[assignment]
        stride = int(blk.f[0][0].stride[0])
        bloques_nuevos.append((len(indices[b]), stride))

    cfg_nueva = {
        "stem": [len(indices[0]), int(cfg_actual["stem"][1])],
        "stages": _compactar_stages_dws(bloques_nuevos),
        "head": len(indices[n_dws + 1]) if tiene_head else None,
    }

    nuevo = construir(cfg_nueva, num_clases=modelo.fc.out_features).to(dev)

    # 1. Stem
    idx0 = indices[0].to(dev)
    nuevo.features[0][0].weight.copy_(modelo.features[0][0].weight[idx0])
    _copiar_bn(nuevo.features[0][1], modelo.features[0][1], idx0)

    # 2. Bloques DWS
    for b in range(1, n_dws + 1):
        idx_in = indices[b - 1].to(dev)
        idx_out = indices[b].to(dev)
        src_blk: DWS = modelo.features[b]  # type: ignore[assignment]
        dst_blk: DWS = nuevo.features[b]   # type: ignore[assignment]

        # Depthwise 3x3 (groups = cin)
        dst_blk.f[0][0].weight.copy_(src_blk.f[0][0].weight[idx_in])
        _copiar_bn(dst_blk.f[0][1], src_blk.f[0][1], idx_in)

        # Pointwise 1x1 (cout x cin)
        dst_blk.f[1][0].weight.copy_(src_blk.f[1][0].weight[idx_out][:, idx_in])
        _copiar_bn(dst_blk.f[1][1], src_blk.f[1][1], idx_out)

    # 3. Head opcional + clasificador final
    if tiene_head:
        idx_in = indices[n_dws].to(dev)
        idx_out = indices[n_dws + 1].to(dev)
        src_h = modelo.features[n_dws + 1]
        dst_h = nuevo.features[n_dws + 1]
        dst_h[0].weight.copy_(src_h[0].weight[idx_out][:, idx_in])
        _copiar_bn(dst_h[1], src_h[1], idx_out)
        idx_fc = idx_out
    else:
        idx_fc = indices[n_dws].to(dev)

    nuevo.fc.weight.copy_(modelo.fc.weight[:, idx_fc])
    nuevo.fc.bias.copy_(modelo.fc.bias)
    return nuevo, cfg_nueva


@torch.no_grad()
def recalibrar_bn(modelo: nn.Module, xtr: torch.Tensor, ytr: torch.Tensor, bs: int = 256, max_batches: int = 80) -> None:
    """Recalibra running_mean y running_var de BatchNorm usando sólo imágenes de train."""
    for m in modelo.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
    modelo.train()
    for i, (xb, _yb) in enumerate(batches(xtr, ytr, bs, shuffle=True)):
        if i >= max_batches:
            break
        xb_aug = augment(xb)
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb_aug.is_cuda):
            modelo(xb_aug)
    modelo.eval()


# ---------------------------------------------------------------------------
# Fine-tuning tras cada paso de poda
# ---------------------------------------------------------------------------

def fine_tune(
    modelo: Red,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva: torch.Tensor,
    yva: torch.Tensor,
    epocas: int,
    lr: float,
    wd: float,
    bs: int,
    eval_cada: int = 1,
    teacher: nn.Module | None = None,
    alpha: float = 0.9,
    T: float = 4.0,
    etiqueta: str = "ft",
) -> tuple[float, int, float, list[dict]]:
    """Reentrena el modelo podado y carga en `modelo` el estado de la mejor época en val."""
    dev = xtr.device
    val_inicial = evaluar(modelo, xva, yva)
    mejor = val_inicial
    mejor_ep = 0
    mejor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
    hist: list[dict] = []

    if epocas <= 0:
        hist.append({"epoca": 0, "val": val_inicial, "seg": 0})
        return mejor, mejor_ep, val_inicial, hist

    # Sin weight decay sobre BatchNorm y bias para no aplastar las escalas sobrevivientes
    con_wd, sin_wd = [], []
    for p in modelo.parameters():
        if not p.requires_grad:
            continue
        (sin_wd if p.ndim <= 1 else con_wd).append(p)

    opt = torch.optim.SGD(
        [{"params": con_wd, "weight_decay": wd}, {"params": sin_wd, "weight_decay": 0.0}],
        lr=lr,
        momentum=0.9,
        nesterov=True,
    )
    pasos = epocas * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=lr,
        total_steps=pasos,
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=5.0,
        final_div_factor=500.0,
    )
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    t0 = time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        for xb, yb in batches(xtr, ytr, bs, shuffle=True):
            xb = augment(xb).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                s = modelo(xb)
                loss = F.cross_entropy(s, yb)
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(
                        F.log_softmax(s.float() / T, 1),
                        F.softmax(t.float() / T, 1),
                        reduction="batchmean",
                    ) * (T ** 2)
                    loss = alpha * kd + (1.0 - alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        if ep % eval_cada == 0 or ep == epocas:
            acc = evaluar(modelo, xva, yva)
            if acc > mejor:
                mejor, mejor_ep = acc, ep
                mejor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
            hist.append({"epoca": ep, "val": acc, "seg": round(time.time() - t0)})
            print(
                f"[{etiqueta}] ep {ep:3d}/{epocas}  val {acc:.4f}  "
                f"(mejor {mejor:.4f} @ {mejor_ep})  ({time.time() - t0:.0f}s)",
                flush=True,
            )

    val_final = hist[-1]["val"]
    modelo.load_state_dict(mejor_estado)
    return mejor, mejor_ep, val_final, hist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="ruta al .pth entrenado a podar (ej. salidas/plata_dws_kd_a09_t4_e200.pth)")
    ap.add_argument("--ratio", type=float, default=0.25, help="fracción total de canales podables a eliminar (0 < ratio < 1, default: 0.25)")
    ap.add_argument("--rondas", type=int, default=3, help="pasos de poda + fine-tuning (1 = one-shot, >1 = iterativa, default: 3)")
    ap.add_argument("--epocas", type=int, default=40, help="épocas de fine-tuning por ronda (default: 40)")
    ap.add_argument("--lr", type=float, default=0.02, help="learning rate máximo del fine-tuning (default: 0.02)")
    ap.add_argument("--wd", type=float, default=5e-4, help="weight decay en pesos Conv/Linear (default: 5e-4)")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--criterio", choices=("taylor", "l1_bn"), default="taylor", help="criterio de importancia de canales (default: taylor)")
    ap.add_argument("--modo", choices=("uniforme", "global"), default="uniforme", help="distribución de poda por capa o global (default: uniforme)")
    ap.add_argument("--multiplo", type=int, default=4, help="redondear canales a múltiplos de N (default: 4)")
    ap.add_argument("--min-canales", type=int, default=8, help="mínimo de canales por capa (default: 8)")
    ap.add_argument("--podar-stem", action="store_true", help="incluir también el stem inicial en la poda (por defecto se protege)")
    ap.add_argument("--batches-taylor", type=int, default=16, help="batches de train para estimar Taylor (default: 16)")
    ap.add_argument("--sin-recalibrar-bn", action="store_true", help="no recalibrar estadísticas de BatchNorm tras recortar canales")
    ap.add_argument("--teacher", type=Path, default=None, help="checkpoint teacher para KD durante el fine-tuning (ej. baseline_resnet56.pth)")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nombre", default=None, help="prefijo de salida (default: <checkpoint>_poda)")
    ap.add_argument("--salidas", type=Path, default=SALIDAS, help="carpeta de salida (default: salidas/)")
    ap.add_argument("--guardar-cfg", type=Path, default=None, help="carpeta opcional donde exportar también el .json de cada cfg podada")
    ap.add_argument("--eval-cada", type=int, default=1)
    args = ap.parse_args()

    if not (0.0 < args.ratio < 0.95):
        raise SystemExit(f"--ratio debe estar entre 0 y 0.95 (recibido: {args.ratio})")
    if args.rondas < 1:
        raise SystemExit(f"--rondas debe ser >= 1 (recibido: {args.rondas})")

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.salidas.mkdir(parents=True, exist_ok=True)
    if args.guardar_cfg:
        args.guardar_cfg.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location=dev)
    cfg_actual: dict = ck["cfg"]
    validar_red_dws(cfg_actual)
    tiene_head = bool(cfg_actual.get("head"))

    modelo = construir(cfg_actual).to(dev).to(memory_format=torch.channels_last)
    modelo.load_state_dict(ck["state_dict"])
    modelo.eval()

    canales_0 = canales_frontera(modelo, tiene_head)
    params_0 = sum(p.numel() for p in modelo.parameters())
    est_0 = barrer_cfgs.medir(cfg_actual)

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    val_origen = evaluar(modelo, xva, yva)
    print(
        f"[origen: {args.checkpoint.stem}] params {params_0:,} | canales {canales_0} | "
        f"val {val_origen:.4f} | ~pesos {est_0['pesos'] / 1024:.1f} KB | "
        f"MACs {est_0['macs'] / 1e6:.2f} M | ~pico {est_0['pico'] / 1024:.1f} KB | "
        f"~score {est_0['score']:.4f}",
        flush=True,
    )

    teacher = None
    if args.teacher:
        ck_t = torch.load(args.teacher, map_location=dev)
        teacher = construir(ck_t["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(ck_t["state_dict"])
        teacher.eval()
        print(f"[KD] teacher {args.teacher.name} (val {evaluar(teacher, xva, yva):.4f})", flush=True)

    prefijo = args.nombre or f"{args.checkpoint.stem}_poda"

    for r in range(1, args.rondas + 1):
        # Progresión geométrica suave para que la ronda final alcance exactamente args.ratio
        ratio_r = 1.0 - (1.0 - args.ratio) ** (r / args.rondas)
        nombre_r = prefijo if args.rondas == 1 else f"{prefijo}_r{r}"
        val_antes = evaluar(modelo, xva, yva)

        if args.criterio == "taylor":
            imps = importancia_taylor(
                modelo, tiene_head, xtr, ytr,
                bs=args.bs, n_batches=args.batches_taylor,
                teacher=teacher, alpha=args.alpha, T=args.T,
            )
        else:
            imps = importancia_l1_bn(modelo, tiene_head)

        indices = seleccionar_canales(
            imps,
            canales_iniciales=canales_0,
            ratio_acumulado=ratio_r,
            modo=args.modo,
            multiplo=args.multiplo,
            min_canales=args.min_canales,
            podar_stem=args.podar_stem,
        )

        modelo, cfg_actual = recortar_red_dws(modelo, cfg_actual, indices)
        modelo = modelo.to(dev).to(memory_format=torch.channels_last)
        canales_r = canales_frontera(modelo, tiene_head)
        params_r = sum(p.numel() for p in modelo.parameters())

        val_cruda = evaluar(modelo, xva, yva)
        if not args.sin_recalibrar_bn:
            recalibrar_bn(modelo, xtr, ytr)
        val_post_poda = evaluar(modelo, xva, yva)

        est_r = barrer_cfgs.medir(cfg_actual)
        print(
            f"\n=== Ronda {r}/{args.rondas} ({nombre_r}, objetivo -{100 * ratio_r:.1f}% canales) ===\n"
            f"Canales: {canales_0} -> {canales_r}\n"
            f"Params:  {params_0:,} -> {params_r:,} ({100 * (params_r / params_0 - 1):+.1f}%) | "
            f"~pesos {est_r['pesos'] / 1024:.1f} KB | MACs {est_r['macs'] / 1e6:.2f} M | "
            f"~pico {est_r['pico'] / 1024:.1f} KB | ~score {est_r['score']:.4f}\n"
            f"Val:     antes {val_antes:.4f} -> cruda {val_cruda:.4f} -> post-BN {val_post_poda:.4f}",
            flush=True,
        )

        mejor, mejor_ep, val_final, hist = fine_tune(
            modelo, xtr, ytr, xva, yva,
            epocas=args.epocas, lr=args.lr, wd=args.wd, bs=args.bs,
            eval_cada=args.eval_cada, teacher=teacher, alpha=args.alpha, T=args.T,
            etiqueta=nombre_r,
        )

        # Guardar checkpoint, ONNX y log compatible con entrenar.py / TP_colab.ipynb
        modelo_export = construir(cfg_actual, num_clases=modelo.fc.out_features)
        modelo_export.load_state_dict({k: v.detach().cpu() for k, v in modelo.state_dict().items()})
        modelo_export = modelo_export.float().to(memory_format=torch.contiguous_format)

        torch.save({"cfg": cfg_actual, "state_dict": modelo_export.state_dict()}, args.salidas / f"{nombre_r}.pth")
        exportar_onnx(modelo_export, args.salidas / f"{nombre_r}.onnx")

        if args.guardar_cfg:
            (args.guardar_cfg / f"{nombre_r}.json").write_text(json.dumps(cfg_actual))

        args_dict = {k: str(v) for k, v in vars(args).items()}
        pct = int(round(100 * ratio_r))
        cfg_etiqueta = f"{args.checkpoint.stem}_p{pct}"
        log_data = {
            "modelo": cfg_etiqueta,
            "cfg": cfg_actual,
            "args": args_dict,
            "parametros": params_r,
            "val_mejor": mejor,
            "epoca_mejor": mejor_ep,
            "val_final": val_final,
            "poda": {
                "origen": str(args.checkpoint),
                "val_origen": val_origen,
                "ronda": r,
                "rondas": args.rondas,
                "ratio_objetivo": args.ratio,
                "ratio_acumulado": round(ratio_r, 4),
                "criterio": args.criterio,
                "modo": args.modo,
                "multiplo": args.multiplo,
                "canales_origen": canales_0,
                "canales_podados": canales_r,
                "params_origen": params_0,
                "val_antes_ronda": val_antes,
                "val_cruda_sin_bn": val_cruda,
                "val_post_recal_bn": val_post_poda,
                "estimacion_estatica": {
                    "pesos_kb_aprox": round(est_r["pesos"] / 1024, 1),
                    "macs_m": round(est_r["macs"] / 1e6, 3),
                    "pico_kb_aprox": round(est_r["pico"] / 1024, 1),
                    "score_aprox": round(est_r["score"], 4),
                    "niveles_sin_acc": est_r["niveles"],
                },
            },
            "historia": hist,
        }
        (args.salidas / f"{nombre_r}.log.json").write_text(json.dumps(log_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[{nombre_r}] guardado: val mejor {mejor:.4f} (ép. {mejor_ep}), val final {val_final:.4f} "
            f"-> {args.salidas / (nombre_r + '.onnx')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
