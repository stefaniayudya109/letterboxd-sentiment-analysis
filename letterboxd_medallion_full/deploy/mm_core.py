# ==============================================================================
# 1. mm_core.py
# ==============================================================================
import html, json, re
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageOps
from transformers import AutoConfig, AutoModel, AutoTokenizer
import torchvision.models as tvm

LABELS = ["Negatif", "Netral", "Positif"]
_URL, _TAG, _WS = (
    re.compile(r"https?://\S+|www\.\S+"),
    re.compile(r"<[^>]+>"),
    re.compile(r"\s+"),
)


def clean_text(t):
  if t is None or (isinstance(t, float) and np.isnan(t)):
    return ""
  s = _URL.sub(" ", _TAG.sub(" ", html.unescape(str(t))))
  return _WS.sub(" ", s).strip()


def load_poster_uint8(src):  # path atau file-like -> tensor uint8 3x224x224
  with Image.open(src) as im:
    im = (
        ImageOps.exif_transpose(im)
        .convert("RGB")
        .resize((224, 224), Image.BILINEAR)
    )
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).contiguous()


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize_images(x, device):
  return ((x.to(device).float() / 255.0) - _MEAN.to(device)) / _STD.to(device)


VIS_DIM = {"resnet50": 2048, "convnext_tiny": 768, "vit_b_16": 768}


def build_vis(name, pretrained=True):
  if name == "resnet50":
    m = tvm.resnet50(
        weights=tvm.ResNet50_Weights.DEFAULT if pretrained else None
    )
    m.fc = nn.Identity()
  elif name == "convnext_tiny":
    m = tvm.convnext_tiny(
        weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    )
    m.classifier[-1] = nn.Identity()
  elif name == "vit_b_16":
    m = tvm.vit_b_16(
        weights=tvm.ViT_B_16_Weights.DEFAULT if pretrained else None
    )
    m.heads = nn.Identity()
  else:
    raise ValueError(name)
  return m, VIS_DIM[name]


class FusionNet(nn.Module):
  """mode: 'text' (teks saja) | 'poster' (poster saja) | 'early' (concat fitur teks + poster)"""

  def __init__(
      self,
      mode,
      text_name=None,
      vis_name=None,
      n_cls=3,
      dropout=0.3,
      pretrained=True,
      text_cfg=None,
  ):
    super().__init__()
    self.mode = mode
    d = 0
    if mode in ("text", "early"):
      self.text = (
          AutoModel.from_pretrained(text_name)
          if pretrained
          else AutoModel.from_config(AutoConfig.from_pretrained(text_cfg))
      )
      d += self.text.config.hidden_size
    if mode in ("poster", "early"):
      self.vis, dv = build_vis(vis_name, pretrained)
      d += dv
    self.head = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(d, 256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, n_cls),
    )

  def forward(self, input_ids=None, attention_mask=None, image=None):
    z = []
    if self.mode in ("text", "early"):
      h = self.text(
          input_ids=input_ids, attention_mask=attention_mask
      ).last_hidden_state.float()
      m = attention_mask.unsqueeze(-1).float()
      z.append((h * m).sum(1) / m.sum(1).clamp(min=1e-6))  # mean pooling
    if self.mode in ("poster", "early"):
      z.append(self.vis(image).float())
    return self.head(torch.cat(z, 1) if len(z) > 1 else z[0])


class Predictor:  # dipakai aplikasi Streamlit
  def __init__(self, bundle, device=None):
    b = Path(bundle)
    self.cfg = c = json.loads((b / "config.json").read_text(encoding="utf-8"))
    self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    self.mode = c["mode"]
    self.tok = (
        AutoTokenizer.from_pretrained(b / "tokenizer")
        if self.mode != "poster"
        else None
    )
    self.model = FusionNet(
        self.mode,
        vis_name=c.get("vis_name"),
        pretrained=False,
        text_cfg=(b / "text_config") if self.mode != "poster" else None,
    )
    sd = torch.load(b / "model.pt", map_location="cpu")
    self.model.load_state_dict({
        k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()
    })
    self.model.to(self.dev).eval()

  @torch.no_grad()
  def predict(self, text, poster=None):
    kw = {}
    if self.mode in ("text", "early"):
      enc = self.tok(
          clean_text(text),
          truncation=True,
          max_length=self.cfg["max_len"],
          return_tensors="pt",
      )
      kw["input_ids"], kw["attention_mask"] = (
          enc["input_ids"].to(self.dev),
          enc["attention_mask"].to(self.dev),
      )
    if self.mode in ("poster", "early"):
      img = (
          load_poster_uint8(poster)
          if poster is not None
          else torch.full((3, 224, 224), 128, dtype=torch.uint8)
      )
      kw["image"] = normalize_images(img.unsqueeze(0), self.dev)
    p = torch.softmax(self.model(**kw).float(), dim=-1)[0].cpu().numpy()
    return {l: float(x) for l, x in zip(LABELS, p)}
