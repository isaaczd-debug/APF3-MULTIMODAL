"""
p5_modelos.py  -  Modelos PyTorch del Proyecto 5 (requiere: torch, torchvision, transformers).
Contiene: clasificador de texto (DistilBERT), clasificador de imagen (ResNet-50 / CNN desde cero),
modulos de fusion (concatenacion, atencion cruzada), entrenadores y la clase SistemaMultimodal
que usa la aplicacion (app.py).
"""
import os
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from p5_utils import limpiar_texto, calcular_prioridad, asignar_area, reconciliar

TEXT_MODEL = os.environ.get("P5_TEXT_MODEL", "distilbert-base-multilingual-cased")   # admite espanol e ingles
MAX_LEN = 64
IMG_SIZE = 224
N_PATCH = 49                                        # 7 x 7 mapa de caracteristicas de ResNet-50
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s=42):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def metricas(y_true, y_pred, nombres=None):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_ponderado": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "reporte": classification_report(y_true, y_pred, target_names=nombres, zero_division=0),
        "matriz": confusion_matrix(y_true, y_pred),
    }


def _autocast(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda"))


def _scaler(device):
    try:
        return torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))


# =============================================================================
# 1. TEXTO: DistilBERT multilingue + cabeza de clasificacion
# =============================================================================
class ClasificadorTexto(nn.Module):
    def __init__(self, n_clases, nombre=TEXT_MODEL, dropout=0.2):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(nombre)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.enc.config.hidden_size, n_clases)

    def tokens(self, input_ids, attention_mask):
        return self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def forward(self, input_ids, attention_mask):
        h = self.tokens(input_ids, attention_mask)
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(pooled))


def _tokenizar(tok, textos, device):
    b = tok(list(textos), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return b["input_ids"].to(device), b["attention_mask"].to(device)


@torch.no_grad()
def predecir_texto(modelo, tok, textos, bs=128, device=None):
    device = device or get_device()
    modelo.eval().to(device)
    out = []
    for k in range(0, len(textos), bs):
        ids, am = _tokenizar(tok, textos[k:k + bs], device)
        with _autocast(device):
            lg = modelo(ids, am)
        out.append(F.softmax(lg.float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def entrenar_texto(modelo, tok, X_tr, y_tr, X_va, y_va, epochs=3, bs=32, lr=2e-5, wd=0.01,
                   patience=2, device=None, verbose=True):
    """Fine-tuning completo. Perdida: entropia cruzada. Optimizador: AdamW + calentamiento lineal."""
    from transformers import get_linear_schedule_with_warmup
    device = device or get_device()
    modelo.to(device)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = epochs * int(np.ceil(len(X_tr) / bs))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)
    scaler = _scaler(device)
    y_tr = np.asarray(y_tr)
    mejor, mejor_estado, sin_mejora, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        modelo.train()
        perm = np.random.permutation(len(X_tr))
        perdida_ep = 0.0
        for k in range(0, len(perm), bs):
            idx = perm[k:k + bs]
            ids, am = _tokenizar(tok, [X_tr[i] for i in idx], device)
            y = torch.tensor(y_tr[idx], device=device)
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                loss = F.cross_entropy(modelo(ids, am).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            perdida_ep += loss.item() * len(idx)
        p = predecir_texto(modelo, tok, X_va, device=device)
        f1 = f1_score(y_va, p.argmax(1), average="macro")
        hist.append({"epoca": ep + 1, "loss_train": perdida_ep / len(perm), "f1_macro_val": f1})
        if verbose:
            print(f"epoca {ep + 1}/{epochs}  loss={perdida_ep / len(perm):.4f}  F1-macro val={f1:.4f}")
        if f1 > mejor:
            mejor, sin_mejora = f1, 0
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= patience:
                if verbose:
                    print("early stopping")
                break
    modelo.load_state_dict(mejor_estado)
    return hist, time.time() - t0


# =============================================================================
# 2. IMAGEN: CNN desde cero vs ResNet-50 (transfer learning / fine-tuning)
# =============================================================================
def transformaciones(entrenamiento):
    from torchvision import transforms as T
    if entrenamiento:
        return T.Compose([T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return T.Compose([T.Resize(256), T.CenterCrop(IMG_SIZE), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class ImagenDS(torch.utils.data.Dataset):
    def __init__(self, rutas, y, entrenamiento):
        self.rutas, self.y, self.tfm = list(rutas), np.asarray(y), transformaciones(entrenamiento)

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        from PIL import Image
        im = Image.open(self.rutas[i]).convert("RGB")
        return self.tfm(im), int(self.y[i])


class CNNdesdeCero(nn.Module):
    """CNN pequena entrenada con pesos aleatorios (referencia para demostrar el valor del transfer learning)."""
    def __init__(self, n_clases):
        super().__init__()
        def bloque(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(bloque(3, 32), bloque(32, 64), bloque(64, 128), bloque(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_clases))

    def forward(self, x):
        return self.head(self.f(x))


class ClasificadorImagen(nn.Module):
    """ResNet-50. 'n_congelados' = cuantos modulos iniciales del tronco se mantienen congelados (8 = todo el tronco)."""
    def __init__(self, n_clases, preentrenado=os.environ.get("P5_SIN_PRETRAIN") != "1", n_congelados=8):
        super().__init__()
        from torchvision import models
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if preentrenado else None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, n_clases))
        self.fijar(n_congelados)

    def fijar(self, n_congelados):
        self.n_congelados = n_congelados
        for i, mod in enumerate(self.stem):
            for p in mod.parameters():
                p.requires_grad = i >= n_congelados

    def train(self, mode=True):
        super().train(mode)
        if mode:                                     # BatchNorm de las capas congeladas en modo evaluacion
            for i, mod in enumerate(self.stem):
                if i < self.n_congelados:
                    mod.eval()
        return self

    def mapa(self, x):                               # (B, 2048, 7, 7)
        return self.stem(x)

    def forward(self, x):
        return self.head(self.pool(self.mapa(x)).flatten(1))


@torch.no_grad()
def predecir_imagen(modelo, dl, device=None):
    device = device or get_device()
    modelo.eval().to(device)
    out = []
    for x, _ in dl:
        with _autocast(device):
            lg = modelo(x.to(device))
        out.append(F.softmax(lg.float(), -1).cpu().numpy())
    return np.concatenate(out)


def entrenar_imagen(modelo, dl_tr, dl_va, y_va, epochs=10, lr=1e-3, wd=1e-4, patience=4, device=None, verbose=True):
    device = device or get_device()
    modelo.to(device)
    params = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = _scaler(device)
    mejor, mejor_estado, sin_mejora, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        modelo.train()
        tot, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                loss = F.cross_entropy(modelo(x).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        sch.step()
        p = predecir_imagen(modelo, dl_va, device)
        f1 = f1_score(y_va, p.argmax(1), average="macro")
        hist.append({"epoca": ep + 1, "loss_train": tot / n, "f1_macro_val": f1})
        if verbose:
            print(f"epoca {ep + 1}/{epochs}  loss={tot / n:.4f}  F1-macro val={f1:.4f}")
        if f1 > mejor:
            mejor, sin_mejora = f1, 0
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= patience:
                if verbose:
                    print("early stopping")
                break
    modelo.load_state_dict(mejor_estado)
    return hist, time.time() - t0


# =============================================================================
# 3. CARACTERISTICAS EN CACHE (encoders congelados) PARA ENTRENAR LA FUSION
# =============================================================================
@torch.no_grad()
def extraer_caracteristicas(txt_model, img_model, tok, textos, rutas, device=None, bs=32):
    """Devuelve T (N,MAX_LEN,768) fp16, M (N,MAX_LEN) bool, I (N,49,2048) fp16."""
    from PIL import Image
    device = device or get_device()
    txt_model.eval().to(device); img_model.eval().to(device)
    tfm = transformaciones(False)
    T_, M_, I_ = [], [], []
    for k in range(0, len(textos), bs):
        b = tok(list(textos[k:k + bs]), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
        ids, am = b["input_ids"].to(device), b["attention_mask"].to(device)
        with _autocast(device):
            h = txt_model.tokens(ids, am)
        T_.append(h.half().cpu()); M_.append(am.bool().cpu())
        x = torch.stack([tfm(Image.open(r).convert("RGB")) for r in rutas[k:k + bs]]).to(device)
        with _autocast(device):
            f = img_model.mapa(x)                                  # (B,2048,7,7)
        I_.append(f.flatten(2).transpose(1, 2).half().cpu())       # (B,49,2048)
    return torch.cat(T_), torch.cat(M_), torch.cat(I_)


@torch.no_grad()
def extraer_texto(txt_model, tok, textos, device=None, bs=64):
    """Solo la rama de texto (para tickets sin foto). Devuelve T (N,MAX_LEN,768) fp16 y M (N,MAX_LEN) bool."""
    device = device or get_device()
    txt_model.eval().to(device)
    T_, M_ = [], []
    for k in range(0, len(textos), bs):
        b = tok(list(textos[k:k + bs]), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
        ids, am = b["input_ids"].to(device), b["attention_mask"].to(device)
        with _autocast(device):
            h = txt_model.tokens(ids, am)
        T_.append(h.half().cpu()); M_.append(am.bool().cpu())
    return torch.cat(T_), torch.cat(M_)


# =============================================================================
# 4. MODULOS DE FUSION
# =============================================================================
def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


class CabezaLineal(nn.Module):
    """Referencia unimodal: solo texto o solo imagen (encoders congelados)."""
    def __init__(self, modo, n_clases, d_txt=768, d_img=2048, p=0.3):
        super().__init__()
        self.modo = modo
        d = d_txt if modo == "texto" else d_img
        self.clf = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, n_clases))

    def forward(self, T, M, I, usar_txt=None, usar_img=None):
        x = masked_mean(T.float(), M) if self.modo == "texto" else I.float().mean(1)
        return {"logits": self.clf(x)}


class Concatenacion(nn.Module):
    """Fusion TEMPRANA a nivel de vector: [texto_global ; imagen_global] -> MLP. No hay interaccion token-parche."""
    def __init__(self, n_clases, d_txt=768, d_img=2048, d=256, p=0.3):
        super().__init__()
        self.pt = nn.Sequential(nn.LayerNorm(d_txt), nn.Linear(d_txt, d), nn.GELU())
        self.pi = nn.Sequential(nn.LayerNorm(d_img), nn.Linear(d_img, d), nn.GELU())
        self.clf = nn.Sequential(nn.Dropout(p), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, n_clases))

    def forward(self, T, M, I, usar_txt=None, usar_img=None):
        t = masked_mean(T.float(), M)
        i = I.float().mean(1)
        t, i = self.pt(t), self.pi(i)
        if usar_txt is not None:
            t = t * usar_txt.view(-1, 1).float()
        if usar_img is not None:
            i = i * usar_img.view(-1, 1).float()
        return {"logits": self.clf(torch.cat([t, i], -1))}


class CrossAtencion(nn.Module):
    """
    Fusion por ATENCION CRUZADA bidireccional.
      texto -> imagen : cada token de texto consulta los 49 parches de la imagen (Q=texto, K=V=imagen)
      imagen -> texto : cada parche consulta los tokens del texto            (Q=imagen, K=V=texto)
    Un 'token nulo' aprendido por modalidad permite operar si falta una de ellas.
    Una compuerta (gate) aprende cuanto pesa cada modalidad en la decision final.
    Salidas auxiliares unimodales (aux_texto, aux_imagen) alimentan el verificador de consistencia.
    """
    def __init__(self, n_clases, d_txt=768, d_img=2048, d=256, heads=4, p=0.2):
        super().__init__()
        self.pt = nn.Sequential(nn.LayerNorm(d_txt), nn.Linear(d_txt, d))
        self.pi = nn.Sequential(nn.LayerNorm(d_img), nn.Linear(d_img, d))
        self.pos_img = nn.Parameter(torch.randn(1, N_PATCH, d) * 0.02)
        self.null_t = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.null_i = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.t2i = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.i2t = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ln_t1, self.ln_t2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ln_i1, self.ln_i2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff_t = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.ff_i = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.clf = nn.Sequential(nn.Dropout(p), nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, n_clases))
        self.aux_t = nn.Linear(d, n_clases)
        self.aux_i = nn.Linear(d, n_clases)

    def forward(self, T, M, I, usar_txt=None, usar_img=None, return_att=False):
        B = T.size(0)
        dev = T.device
        t0 = self.pt(T.float())                                   # (B,L,d)
        i0 = self.pi(I.float()) + self.pos_img                    # (B,49,d)
        mt = M.bool()
        mi = torch.ones(B, I.size(1), dtype=torch.bool, device=dev)
        if usar_txt is not None:
            u = usar_txt.view(B, 1).bool()
            t0 = torch.where(u.unsqueeze(-1), t0, self.null_t.expand_as(t0))
            mt = mt & u
        if usar_img is not None:
            u = usar_img.view(B, 1).bool()
            i0 = torch.where(u.unsqueeze(-1), i0, self.null_i.expand_as(i0))
            mi = mi & u
        one = torch.ones(B, 1, dtype=torch.bool, device=dev)       # el token nulo siempre es valido
        t = torch.cat([t0, self.null_t.expand(B, 1, -1)], 1)
        i = torch.cat([i0, self.null_i.expand(B, 1, -1)], 1)
        mt = torch.cat([mt, one], 1)
        mi = torch.cat([mi, one], 1)
        # evidencia unimodal (antes de cruzar)
        pt_raw, pi_raw = masked_mean(t, mt), masked_mean(i, mi)
        # atencion cruzada
        a_t, w = self.t2i(t, i, i, key_padding_mask=~mi, need_weights=True, average_attn_weights=True)
        t2 = self.ln_t1(t + a_t)
        t2 = self.ln_t2(t2 + self.ff_t(t2))
        a_i, _ = self.i2t(i, t, t, key_padding_mask=~mt, need_weights=False)
        i2 = self.ln_i1(i + a_i)
        i2 = self.ln_i2(i2 + self.ff_i(i2))
        pt, pi = masked_mean(t2, mt), masked_mean(i2, mi)
        g = torch.sigmoid(self.gate(torch.cat([pt, pi], -1)))      # peso de la modalidad TEXTO
        z = g * pt + (1 - g) * pi
        out = {"logits": self.clf(z), "aux_texto": self.aux_t(pt_raw), "aux_imagen": self.aux_i(pi_raw),
               "gate": g.squeeze(-1)}
        if return_att:                                            # mapa 7x7: donde mira el texto en la imagen
            w_img = w[:, :t.size(1) - 1, :I.size(1)]               # tokens de texto reales x parches
            mtt = mt[:, :-1].unsqueeze(-1).float()
            att = (w_img * mtt).sum(1) / mtt.sum(1).clamp(min=1)
            out["att_img"] = att
        return out


def entrenar_fusion(modelo, Ftr, Fva, epochs=40, bs=64, lr=3e-4, wd=1e-2, patience=8, p_drop_txt=0.10,
                    p_drop_img=0.15, aux_w=0.3, device=None, verbose=True):
    """Entrena sobre caracteristicas en cache. Aplica 'modality dropout' para robustez ante modalidad ausente."""
    device = device or get_device()
    modelo.to(device)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    n = len(Ftr["y"])
    mejor, mejor_estado, sin_mejora, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        modelo.train()
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            T, M, I = Ftr["T"][idx].to(device), Ftr["M"][idx].to(device), Ftr["I"][idx].to(device)
            y = Ftr["y"][idx].to(device)
            r = torch.rand(len(idx), device=device)
            ut = (r >= p_drop_txt).float()                          # 0 = texto ausente
            ui = ((r < p_drop_txt) | (r >= p_drop_txt + p_drop_img)).float()   # 0 = imagen ausente
            if "ui" in Ftr:                                         # tickets que NO traen foto: imagen siempre ausente
                ui = ui * Ftr["ui"][idx].to(device).float()
            out = modelo(T, M, I, ut, ui)
            loss = F.cross_entropy(out["logits"], y, label_smoothing=0.05)
            if "aux_texto" in out:
                loss = loss + aux_w * (F.cross_entropy(out["aux_texto"], y) + F.cross_entropy(out["aux_imagen"], y))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        pv = predecir_fusion(modelo, Fva, device)["probs"]
        f1 = f1_score(Fva["y"].numpy(), pv.argmax(1), average="macro")
        hist.append({"epoca": ep + 1, "loss_train": tot / n, "f1_macro_val": f1})
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"epoca {ep + 1}/{epochs}  loss={tot / n:.4f}  F1-macro val={f1:.4f}")
        if f1 > mejor:
            mejor, sin_mejora = f1, 0
            mejor_estado = copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1
            if sin_mejora >= patience:
                if verbose:
                    print("early stopping")
                break
    modelo.load_state_dict(mejor_estado)
    return hist, time.time() - t0


@torch.no_grad()
def predecir_fusion(modelo, Fd, device=None, sin_imagen=False, sin_texto=False, bs=256):
    device = device or get_device()
    modelo.eval().to(device)
    P, A_t, A_i, G = [], [], [], []
    n = len(Fd["T"])
    for k in range(0, n, bs):
        T, M, I = Fd["T"][k:k + bs].to(device), Fd["M"][k:k + bs].to(device), Fd["I"][k:k + bs].to(device)
        B = T.size(0)
        ut = torch.zeros(B, device=device) if sin_texto else torch.ones(B, device=device)
        ui = torch.zeros(B, device=device) if sin_imagen else torch.ones(B, device=device)
        if "ui" in Fd:
            ui = ui * Fd["ui"][k:k + bs].to(device).float()
        out = modelo(T, M, I, ut, ui)
        P.append(F.softmax(out["logits"], -1).cpu().numpy())
        if "aux_texto" in out:
            A_t.append(F.softmax(out["aux_texto"], -1).cpu().numpy())
            A_i.append(F.softmax(out["aux_imagen"], -1).cpu().numpy())
            G.append(out["gate"].cpu().numpy())
    res = {"probs": np.concatenate(P)}
    if A_t:
        res.update({"aux_texto": np.concatenate(A_t), "aux_imagen": np.concatenate(A_i), "gate": np.concatenate(G)})
    return res


# =============================================================================
# 5. SISTEMA COMPLETO (lo usa la aplicacion)
# =============================================================================
def guardar_artefactos(carpeta, txt_model, tok, img_model, fusion, baseline_pipe, prio_model, config):
    import joblib
    os.makedirs(carpeta, exist_ok=True)
    txt_model.enc.save_pretrained(os.path.join(carpeta, "texto_enc"))
    tok.save_pretrained(os.path.join(carpeta, "tokenizer"))
    torch.save(txt_model.head.state_dict(), os.path.join(carpeta, "texto_head.pt"))
    torch.save(img_model.state_dict(), os.path.join(carpeta, "imagen_resnet50.pt"))
    torch.save(fusion.state_dict(), os.path.join(carpeta, "fusion_cross.pt"))
    joblib.dump(baseline_pipe, os.path.join(carpeta, "baseline_tfidf.joblib"))
    joblib.dump(prio_model, os.path.join(carpeta, "prioridad_modelo.joblib"))
    with open(os.path.join(carpeta, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def features_prioridad(prio_model, textos, probs_cat):
    """Matriz de entrada del modelo de prioridad: TF-IDF del texto + probabilidades de categoria (x escala)."""
    from scipy.sparse import hstack, csr_matrix
    X = prio_model["vec"].transform([limpiar_texto(t) for t in textos])
    return hstack([X, csr_matrix(np.asarray(probs_cat, dtype=np.float32) * prio_model["escala"])]).tocsr()


class SistemaMultimodal:
    """Clasifica un ticket (texto + foto opcional) en 11 categorias y estima prioridad, area y confianza."""
    def __init__(self, carpeta, device=None):
        import joblib
        from transformers import AutoTokenizer
        self.device = device or get_device()
        with open(os.path.join(carpeta, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.c1 = self.cfg["clases_tipo"]
        self.prios = self.cfg["clases_prioridad"]
        self.tok = AutoTokenizer.from_pretrained(os.path.join(carpeta, "tokenizer"))
        self.txt = ClasificadorTexto(len(self.c1), nombre=os.path.join(carpeta, "texto_enc"))
        self.txt.head.load_state_dict(torch.load(os.path.join(carpeta, "texto_head.pt"), map_location="cpu"))
        self.img = ClasificadorImagen(len(self.c1), preentrenado=False)
        self.img.load_state_dict(torch.load(os.path.join(carpeta, "imagen_resnet50.pt"), map_location="cpu"))
        self.fus = CrossAtencion(len(self.c1))
        self.fus.load_state_dict(torch.load(os.path.join(carpeta, "fusion_cross.pt"), map_location="cpu"))
        self.base = joblib.load(os.path.join(carpeta, "baseline_tfidf.joblib"))
        self.prio = joblib.load(os.path.join(carpeta, "prioridad_modelo.joblib"))
        for m in (self.txt, self.img, self.fus):
            m.eval().to(self.device)
        self.tfm = transformaciones(False)

    @torch.no_grad()
    def predecir(self, texto, imagen=None, tau_texto=None, tau_imagen=None, tau_auto=None):
        tau_texto = tau_texto if tau_texto is not None else self.cfg.get("tau_texto", 0.60)
        tau_imagen = tau_imagen if tau_imagen is not None else self.cfg.get("tau_imagen", 0.60)
        tau_auto = tau_auto if tau_auto is not None else self.cfg.get("tau_auto", 0.80)
        t0 = time.time()
        limpio = limpiar_texto(texto)
        r = {"texto_limpio": limpio}
        # --- rama de texto ---
        ids, am = _tokenizar(self.tok, [limpio if limpio else " "], self.device)
        h = self.txt.tokens(ids, am)
        m = am.unsqueeze(-1).to(h.dtype)
        p1 = F.softmax(self.txt.head((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), -1)[0].cpu().numpy()
        r["n1_probs"] = {c: float(p) for c, p in zip(self.c1, p1)}
        r["n1_top"], r["n1_conf"] = self.c1[int(p1.argmax())], float(p1.max())
        pb = self.base.predict_proba([limpio])[0]
        r["baseline_top"], r["baseline_conf"] = self.base.classes_[int(pb.argmax())], float(pb.max())
        # --- rama de imagen ---
        hay_img = imagen is not None
        if hay_img:
            x = self.tfm(imagen.convert("RGB")).unsqueeze(0).to(self.device)
            f = self.img.mapa(x)
            pi = F.softmax(self.img.head(self.img.pool(f).flatten(1)).float(), -1)[0].cpu().numpy()
            r["img_probs"] = {c: float(p) for c, p in zip(self.c1, pi)}
            r["img_top"], r["img_conf"] = self.c1[int(pi.argmax())], float(pi.max())
        conf_img = r.get("img_conf", 0.0)
        # --- verificador de consistencia ---
        estado, expl = reconciliar(r["n1_top"], r["n1_conf"], hay_img, r.get("img_top"), conf_img, tau_texto, tau_imagen)
        r["estado"], r["explicacion"] = estado, expl
        # --- fusion (si falta la imagen o no es confiable, se usa el token nulo) ---
        T = h.float()
        if T.size(1) < MAX_LEN:
            T = F.pad(T, (0, 0, 0, MAX_LEN - T.size(1)))
        M = F.pad(am.float(), (0, MAX_LEN - am.size(1))).bool()
        I = f.flatten(2).transpose(1, 2).float() if hay_img else torch.zeros(1, N_PATCH, 2048, device=self.device)
        ui = torch.tensor([1.0 if (hay_img and conf_img >= tau_imagen) else 0.0], device=self.device)
        o = self.fus(T, M, I, torch.ones(1, device=self.device), ui, return_att=True)
        pf = F.softmax(o["logits"], -1)[0].cpu().numpy()
        r["fusion_probs"] = {c: float(p) for c, p in zip(self.c1, pf)}
        r["gate_texto"] = float(o["gate"][0])
        r["att_img"] = o["att_img"][0].cpu().numpy().reshape(7, 7) if hay_img else None
        tipo, conf = self.c1[int(pf.argmax())], float(pf.max())
        r["tipo"], r["componente"], r["conf_tipo"] = tipo, None, conf
        r["conf_global"] = conf
        # --- prioridad (modelo aprendido) y area (regla por categoria) ---
        pp = self.prio["clf"].predict_proba(features_prioridad(self.prio, [texto], pf[None, :]))[0]
        r["prioridad"] = self.prio["clf"].classes_[int(pp.argmax())]
        r["prio_probs"] = {c: float(p) for c, p in zip(self.prio["clf"].classes_, pp)}
        _, r["motivos_prioridad"] = calcular_prioridad(tipo, texto)
        r["area"] = asignar_area(tipo)
        if estado == "conflicto":
            r["ruta"] = "Revision humana (conflicto texto vs imagen)"
        elif conf >= tau_auto:
            r["ruta"] = "Enrutamiento automatico"
        else:
            r["ruta"] = "Revision humana (baja confianza)"
        r["latencia_ms"] = round((time.time() - t0) * 1000, 1)
        return r
