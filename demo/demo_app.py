"""Bulanık damıtım — etkileşimli demo (Streamlit).

Kurulum ve çalıştırma (PROJE KÖKÜNDEN çalıştırın; demo_politika.py bu dosyayla aynı klasörde olmalı):
    pip install streamlit plotly "gymnasium[box2d]" pillow imageio-ffmpeg
    streamlit run demo/demo_app.py      (dosyalar demo/ klasöründeyse)
Tarayıcıda http://localhost:8501 açılır. Video için ffmpeg, imageio-ffmpeg paketiyle birlikte gelir.
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))   # demo_politika.py aynı klasörde
import demo_politika as D  # noqa: E402
from it2distill.config.loader import load_config
from it2distill.core.types import ActionSpec
from it2distill.data.repository import data_dir, load_splits
from it2distill.distill.artifacts import load_student, student_dir
from it2distill.envs.wrappers import GaussianObservationNoise
from it2distill.evaluation.policy_adapters import TorchPolicy
from it2distill.evaluation.rollout import evaluate_returns
from it2distill.experiments.tree_baseline import fit_tree
from it2distill.explain.faithfulness import (has_additive_decomposition, rule_contributions,
                                             rule_contributions_continuous)
from it2distill.explain.names import BINARY
from it2distill.fuzzy.membership import MembershipOutput
from it2distill.explain.rule_extractor import RuleExtractor
from it2distill.teacher.adapter import SB3TeacherPolicy
from it2distill.teacher.paths import best_model_path, teacher_dir

st.set_page_config(page_title="Bulanık damıtım demosu", layout="wide")
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
WIDE = dict(width="stretch") if _V >= (1, 51) else dict(use_container_width=True)   # eski/yeni Streamlit uyumu
POL = ["Öğretmen (PPO)", "Bulanık öğrenci", "Karar ağacı"]
PCOL = {"Öğretmen (PPO)": "#3465a4", "Bulanık öğrenci": "#c85a1e", "Karar ağacı": "#5a5a5a"}
ENV_LABEL = {"lunarlander": "LunarLander (ayrık)", "lunarlander_cont": "LunarLander (sürekli)", "cartpole": "CartPole",
             "bipedalwalker": "BipedalWalker (24 girdi)"}


# =============================================================================================
# Yükleme
# =============================================================================================
@st.cache_resource(show_spinner=False)
def load_cfg(env_key):
    return load_config(D.ENVS[env_key]["cfg"])


def env_root(env_key) -> Path:
    cfg = load_cfg(env_key)
    return teacher_dir(cfg.out_dir, cfg.name, 0).parent


def list_teachers(env_key):
    return sorted(int(p.name.split("_s")[1]) for p in env_root(env_key).glob("teacher_s*") if p.is_dir())


def list_runs(env_key, t):
    d = env_root(env_key) / f"teacher_s{t}" / "students"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


RUN_LABEL = {
    "abl-tnorm-min": "Ablasyon · min t-normu",
    "abl-init-random": "Ablasyon · rastgele başlatma",
    "abl-order1": "Ablasyon · 1. derece sonuç",
    "abl-nogate": "Ablasyon · ikili girdi kapısı yok",
    "abl-cov0": "Ablasyon · kapsama terimi yok",
    "abl-it2s-nietan": "Ablasyon · IT2 (belirsiz σ) + Nie–Tan",
    "abl-it2s-km": "Ablasyon · IT2 (belirsiz σ) + Karnik–Mendel",
    "abl-it2s-bounds": "Ablasyon · IT2 (belirsiz σ) + sınır karışımı",
    "abl-it2m-nietan": "Ablasyon · IT2 (belirsiz merkez) + Nie–Tan",
}


def run_label(run, default_run=None):
    if run == default_run:
        return f"Ana model (raporda) · {run}"
    if run in RUN_LABEL:
        return RUN_LABEL[run]
    if "dagger" in run.lower():
        return f"DAgger · {run}"
    return run


def list_seeds(env_key, t, run):
    d = env_root(env_key) / f"teacher_s{t}" / "students" / run
    return sorted(int(p.name[4:]) for p in d.glob("seed*") if (p / "model.pt").exists())


@st.cache_resource(show_spinner="Modeller yükleniyor…", max_entries=4)   # bulutta bellek sınırı için
def load_bundle(env_key, t, run, s):
    E = D.ENVS[env_key]
    cfg = load_cfg(env_key)
    t_dir = teacher_dir(cfg.out_dir, cfg.name, t)
    splits, meta = load_splits(data_dir(t_dir))
    teacher = SB3TeacherPolicy(best_model_path(t_dir))
    model, _ = load_student(student_dir(t_dir, run, s))
    model.eval()
    fuzzy = TorchPolicy(model, ActionSpec.from_meta(meta))
    n_rules = int(model.fuzzify.mf.center_and_width()[0].shape[0])
    tree = fit_tree(splits.train, n_rules, E["discrete"])
    names = E["names"]
    labeler = D.ling.LinguisticLabeler(names, splits.train.obs, 5)
    rules = RuleExtractor().extract(model, labeler, splits.train.obs, names)
    texts = D.rule_texts(model, splits.train.obs, E)
    obs_std = np.asarray(meta["obs_std"], dtype=np.float32)
    noise_dims = list(meta["noise_dims"]) if meta.get("noise_dims") is not None else None
    s_meta_p = student_dir(t_dir, run, s)
    return dict(E=E, teacher=teacher, model=model, fuzzy=fuzzy, tree=tree, n_rules=n_rules, rules=rules,
                texts=texts, splits=splits, meta=meta, obs_std=obs_std, noise_dims=noise_dims,
                s_dir=s_meta_p, additive=has_additive_decomposition(model))


# =============================================================================================
# Bölüm koşturma
# =============================================================================================
@torch.no_grad()
def rule_scores(B, x, model=None):
    """(R,) her kuralın bu karardaki payı: toplamsal katkı (ayrık: destekleyici kısım, sürekli: |katkı|)."""
    x = x[None].astype(np.float32)
    m = model if model is not None else B["model"]
    if not B["additive"]:
        return m.rule_weights(torch.as_tensor(x)).detach().numpy()[0]
    if B["E"]["discrete"]:
        return np.clip(rule_contributions(m, x)[0][0].numpy(), 0, None)
    return np.abs(rule_contributions_continuous(m, x)[0][0].numpy()).sum(-1)


def make_env(B, sigma, render=True):
    env = gym.make(B["E"]["env_id"], render_mode="rgb_array" if render else None)
    if sigma > 0:
        env = GaussianObservationNoise(env, sigma, B["obs_std"], None, B["noise_dims"])
    return env


@torch.no_grad()
def run_one(B, which, seed, sigma, render=True, policy=None, model=None):
    """which: 0 öğretmen, 1 bulanık, 2 ağaç. policy/model verilirse (düzenlenmiş kural tabanı) onlar kullanılır;
    model verilen politikada kural payları da kaydedilir."""
    pol = policy if policy is not None else [B["teacher"], B["fuzzy"], B["tree"]][which]
    track = model if model is not None else (B["model"] if which == 1 else None)
    env = make_env(B, sigma, render)
    obs, _ = env.reset(seed=seed)
    frames = [env.render()] if render else []
    acts, rets, contribs, seen, teacher_acts = [], [0.0], [], [], []
    total, done, last_r, trunc = 0.0, False, 0.0, False
    while not done:
        a = pol.act(obs)
        seen.append(np.array(obs))
        teacher_acts.append(B["teacher"].act(obs) if which else a)
        if track is not None:
            contribs.append(rule_scores(B, obs, track))
        obs, r, term, trunc, _ = env.step(a)
        total, last_r, done = total + r, r, term or trunc
        if render:
            frames.append(env.render())
        acts.append(a)
        rets.append(total)
    landed = D.legs_down(env)
    env.close()
    acts.append(acts[-1])
    if contribs:
        contribs.append(contribs[-1])
    return dict(frames=frames, acts=acts, rets=rets, total=total, seen=np.array(seen),
                teacher_acts=teacher_acts, contribs=np.array(contribs) if contribs else None,
                end=D.outcome(st.session_state.env_key, last_r, trunc, landed))


def agreement(B, e):
    a, t = np.array(e["acts"][:-1]), np.array(e["teacher_acts"])
    if B["E"]["discrete"]:
        return float((a == t).mean())
    return float(np.sqrt(((np.asarray(a, float) - np.asarray(t, float)) ** 2).mean()))


# =============================================================================================
# Kural düzenleme (kural tabanını elle değiştirip sonucunu görmek)
# =============================================================================================
def empty_edits():
    return {"rules": {}, "conds": {}}


def binary_dims_of(model):
    return tuple(getattr(model.fuzzify.mf, "binary_dims", ()))


def apply_edits(B, edits):
    """Orijinal modelin KOPYASINA düzenlemeleri uygular (orijinal hiç değişmez).
    - kapatma / ağırlık: kuralın log-ateşlemesine log(ağırlık) eklenir (kapalı: -1e4 -> payı tam 0),
    - sonuç (ayrık): kuralın eylem skorlarında eski en yüksek eylemle seçilen eylem yer değiştirir (güven aynı kalır),
    - sonuç (sürekli): kuralın sabit çıktısı doğrudan verilen değere ayarlanır (sınır fonksiyonunun tersiyle),
    - koşul: Gauss merkezi/genişliği değişir; 'fark etmez' seçilirse o girdinin üyeliği 1'e sabitlenir."""
    m = copy.deepcopy(B["model"])
    m.eval()
    R, discrete = B["n_rules"], B["E"]["discrete"]
    with torch.no_grad():
        logw = m.firing.log_mask.clone() if m.firing.log_mask.numel() else torch.zeros(R)
        for rs, ed in edits["rules"].items():
            r = int(rs)
            if not ed.get("active", True):
                logw[r] = -1e4
            else:
                logw[r] = logw[r] + math.log(max(float(ed.get("weight", 1.0)), 1e-6))
            act = ed.get("action")
            if act is None:
                continue
            if discrete:
                b = m.consequent.bias[r]
                cur = int(m.consequent.rule_bias()[r].argmax())
                a = int(act)
                if a != cur:
                    tmp = b[cur].clone()
                    b[cur] = b[a]
                    b[a] = tmp
            else:
                v = torch.as_tensor(act, dtype=torch.float32)
                bound = m.consequent.bound
                if bound > 0:
                    v = bound * torch.atanh((v / bound).clamp(-0.999, 0.999))
                m.consequent.bias[r] = v
        m.firing.log_mask = logw

        mf = m.fuzzify.mf
        base = getattr(mf, "base", mf)
        bdims = binary_dims_of(m)
        drop = torch.zeros(R, m.x_mean.numel(), dtype=torch.bool)
        for key, ce in edits["conds"].items():
            r, d = (int(v) for v in key.split(":"))
            if d in bdims:
                k = bdims.index(d)
                g = ce.get("gate", "keep")
                if g == "on":
                    mf.gate_a[r, k] = abs(float(mf.gate_a[r, k])) or 4.0
                elif g == "off":
                    mf.gate_a[r, k] = -(abs(float(mf.gate_a[r, k])) or 4.0)
                elif g == "any":
                    drop[r, d] = True
                continue
            if ce.get("drop"):
                drop[r, d] = True
                continue
            if hasattr(base, "centers") and "center" in ce:
                base.centers[r, d] = (float(ce["center"]) - m.x_mean[d]) / m.x_std[d]
            if hasattr(base, "log_sigma") and ce.get("scale", 1.0) != 1.0:
                s_new = float(base._sigma()[r, d]) * float(ce["scale"])
                if base.max_sigma > 0:
                    s_new = base.max_sigma * math.atanh(min(s_new / base.max_sigma, 0.999))
                base.log_sigma[r, d] = math.log(max(s_new, 1e-4))
        if drop.any():
            mask = drop.clone()

            def _hook(_mod, _inp, out, mask=mask):
                return MembershipOutput(out.log_lower.masked_fill(mask[None], 0.0),
                                        out.log_upper.masked_fill(mask[None], 0.0))
            m.fuzzify.register_forward_hook(_hook)
    return m


@torch.no_grad()
def offline_check(B, model):
    """Test verisinde öğretmenle uyum (ayrık: doğruluk, sürekli: R²) ve kararın değiştiği durum oranı."""
    X = torch.as_tensor(B["splits"].test.obs, dtype=torch.float32)
    y = np.asarray(B["splits"].test.actions)
    o0, o1 = B["model"](X).numpy(), model(X).numpy()
    if B["E"]["discrete"]:
        a0, a1 = o0.argmax(-1), o1.argmax(-1)
        return dict(orig=float((a0 == y).mean()), new=float((a1 == y).mean()), changed=float((a0 != a1).mean()))
    lo, hi = np.asarray(B["meta"]["action_low"]), np.asarray(B["meta"]["action_high"])
    o0, o1 = np.clip(o0, lo, hi), np.clip(o1, lo, hi)
    yy = y.reshape(o0.shape)
    sst = ((yy - yy.mean(0)) ** 2).sum()
    r2 = lambda o: float(1 - ((o - yy) ** 2).sum() / sst)  # noqa: E731
    return dict(orig=r2(o0), new=r2(o1), changed=float((np.abs(o0 - o1).max(-1) > 0.1).mean()))


def describe_edits(B, edits):
    out, names = [], B["E"]["names"]
    for rs, ed in sorted(edits["rules"].items(), key=lambda kv: int(kv[0])):
        r = int(rs)
        if not ed.get("active", True):
            out.append(f"Kural {r + 1} **kapatıldı**")
            continue
        if float(ed.get("weight", 1.0)) != 1.0:
            out.append(f"Kural {r + 1} ağırlığı **×{float(ed['weight']):.2f}**")
        if ed.get("action") is not None:
            txt = (names.action_names[int(ed["action"])] if B["E"]["discrete"]
                   else D.action_text(ed["action"], B["E"]))
            out.append(f"Kural {r + 1} sonucu → **{txt}**")
    for key, ce in edits["conds"].items():
        r, d = (int(v) for v in key.split(":"))
        f = names.features[d]
        if ce.get("drop") or ce.get("gate") == "any":
            out.append(f"Kural {r + 1}: '{f}' koşulu **kaldırıldı** (fark etmez)")
        elif ce.get("gate") in ("on", "off"):
            out.append(f"Kural {r + 1}: {f} **{'yere değmeli' if ce['gate'] == 'on' else 'yere değmemeli'}**")
        else:
            out.append(f"Kural {r + 1}: '{f}' merkezi **{float(ce['center']):.3f}**, genişlik **×{float(ce['scale']):.2f}**")
    return out


def footer_text(seed, sigma):
    noise = "gürültüsüz" if sigma == 0 else f"gözlem gürültüsü σ = {sigma:.2f} (×boyut std)"
    return f"Başlangıç tohumu {seed} · {noise} — üç politika aynı başlangıç durumundan başlar"


def make_video(B, eps, seed, sigma):
    titles = ["Öğretmen (PPO sinir ağı)", f"Bulanık öğrenci ({B['n_rules']} kural)", f"Karar ağacı ({B['n_rules']} yaprak)"]
    T = max(len(e["frames"]) for e in eps) + int(1.5 * B["E"]["fps"])
    path = Path(tempfile.gettempdir()) / f"demo_{st.session_state.env_key}_{seed}_{sigma}.mp4"
    proc = subprocess.Popen([D.ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{D.W}x{D.H}", "-r", str(B["E"]["fps"]), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", str(path)],
                            stdin=subprocess.PIPE)
    bar = st.progress(0.0, "Video kareleri çiziliyor…")
    for t in range(T):
        img = D.compose(eps, t, seed, 1, 1, B["texts"], B["E"], titles, footer_text(seed, sigma))
        proc.stdin.write(np.asarray(img.convert("RGB")).tobytes())
        if t % 20 == 0:
            bar.progress(t / T, "Video kareleri çiziliyor…")
    proc.stdin.close()
    proc.wait()
    bar.empty()
    return path


# =============================================================================================
# Kenar çubuğu
# =============================================================================================
st.sidebar.title("⚙️ Seçimler")
env_key = st.sidebar.selectbox("Ortam", list(D.ENVS), format_func=lambda k: ENV_LABEL[k])
st.session_state.env_key = env_key
try:
    teachers = list_teachers(env_key)
except Exception as ex:  # noqa: BLE001
    st.error(f"results/ klasörü okunamadı: {ex}. Uygulamayı proje kökünden çalıştırın.")
    st.stop()
t_sel = st.sidebar.selectbox("Öğretmen", teachers, format_func=lambda t: f"Öğretmen {t}")
runs = list_runs(env_key, t_sel)
default_run = D.ENVS[env_key]["run"]
run = st.sidebar.selectbox("Öğrenci koşusu", runs, index=runs.index(default_run) if default_run in runs else 0,
                           format_func=lambda r: run_label(r, default_run),
                           help="Varsayılan: rapordaki ana öğrenci. 'Ablasyon' ile başlayanlar tasarım ablasyonunda "
                                "tek bir kararı değiştirilmiş öğrencilerdir.")
seeds = list_seeds(env_key, t_sel, run)
if not seeds:
    st.sidebar.error("Bu koşuda eğitilmiş öğrenci yok.")
    st.stop()
s_sel = st.sidebar.selectbox("Öğrenci tohumu", seeds)
B = load_bundle(env_key, t_sel, run, s_sel)
sm = B["meta"]
st.sidebar.markdown("---")
st.sidebar.caption(f"**{B['n_rules']} kural**, karşılaştırma ağacı **{B['n_rules']} yaprak**. "
                   f"Ağaç, aynı damıtım verisiyle (CART) uygulama açılırken eğitilir.")
if not B["additive"]:
    st.sidebar.warning("Bu indirgeyicide toplamsal katkı yok; kural payı olarak normalize ateşleme kullanılıyor.")

st.title("Derin RL politikalarının okunabilir bulanık kurallara damıtılması")
st.caption(f"{ENV_LABEL[env_key]} · öğretmen {t_sel} · {run_label(run, default_run)} (`{run}`) · öğrenci tohumu {s_sel}")

tab_demo, tab_rules, tab_edit, tab_state, tab_noise, tab_res = st.tabs(
    ["🎬 Canlı demo", "📜 Kural tabanı", "✏️ Kuralları düzenle", "🔍 Tek durumu açıkla", "🌪️ Gürültü testi",
     "📊 Kayıtlı sonuçlar"])

# =============================================================================================
# 1) Canlı demo
# =============================================================================================
with tab_demo:
    c1, c2, c3, c4 = st.columns([1.2, 1, 1.4, 1])
    if "ep_seed" not in st.session_state:
        st.session_state.ep_seed = 85185
    if c2.button("🎲 Rastgele tohum"):
        st.session_state.ep_seed = int(np.random.default_rng().integers(0, 100_000))
    seed = c1.number_input("Başlangıç tohumu", 0, 10_000_000, key="ep_seed")
    sigma = c3.select_slider("Gözlem gürültüsü σ", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0], 0.0,
                             help="Her boyutun std'si ile ölçeklenen Gauss gürültüsü (projedeki tanım). "
                                  "Üç politika da aynı gürültülü gözlemi alır.")
    go_btn = c4.button("▶️ Çalıştır", type="primary", **WIDE)
    key = (env_key, t_sel, run, s_sel, int(seed), float(sigma))
    if go_btn:
        with st.spinner("Üç politika koşuyor…"):
            st.session_state.eps = [run_one(B, k, int(seed), float(sigma)) for k in range(3)]
            st.session_state.eps_key = key
            st.session_state.pop("video", None)
    if st.session_state.get("eps_key") != key:
        st.info("Tohum ve gürültüyü seçip **Çalıştır**'a basın.")
    else:
        eps = st.session_state.eps
        cols = st.columns(3)
        for k, e in enumerate(eps):
            lab, _ = e["end"]
            ag = agreement(B, e)
            agt = (f"öğretmenle uyum %{100 * ag:.0f}" if B["E"]["discrete"] else f"öğretmenden RMSE {ag:.2f}")
            cols[k].metric(POL[k], f"{e['total']:.1f}")
            color = "green" if "✓" in lab else ("red" if "✗" in lab else "orange")
            cols[k].markdown(f"**:{color}[{lab}]**")
            if k:
                cols[k].caption(f"Kendi yörüngesinde {agt}")

        titles = ["Öğretmen (PPO sinir ağı)", f"Bulanık öğrenci ({B['n_rules']} kural)",
                  f"Karar ağacı ({B['n_rules']} yaprak)"]
        T = max(len(e["frames"]) for e in eps)
        t = st.slider("Kare", 0, T - 1, min(100, T - 1), key="kare")
        st.image(D.compose(eps, t, seed, 1, 1, B["texts"], B["E"], titles, footer_text(seed, sigma)),
                 **WIDE)

        vc1, vc2 = st.columns([1, 3])
        if vc1.button("🎞️ Video oluştur (MP4)"):
            if D.ffmpeg_exe() is None:
                st.error("ffmpeg bulunamadı. Terminalde: pip install imageio-ffmpeg")
            else:
                st.session_state.video = str(make_video(B, eps, int(seed), float(sigma)))
        if st.session_state.get("video"):
            st.video(st.session_state.video)
            with open(st.session_state.video, "rb") as fh:
                vc2.download_button("⬇️ MP4 indir", fh, file_name=Path(st.session_state.video).name)

        st.subheader("Bölüm grafikleri")
        g1, g2 = st.columns(2)
        fig = go.Figure()
        for k, e in enumerate(eps):
            fig.add_scatter(y=e["rets"], name=POL[k], line=dict(color=PCOL[POL[k]]))
        fig.update_layout(title="Biriken ödül", xaxis_title="adım", yaxis_title="toplam ödül", height=340)
        g1.plotly_chart(fig, **WIDE)

        fig = go.Figure()
        if env_key.startswith("lunar"):
            for k, e in enumerate(eps):
                xy = e["seen"]
                fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", name=POL[k], line=dict(color=PCOL[POL[k]]))
            fig.add_shape(type="rect", x0=-0.2, x1=0.2, y0=-0.02, y1=0.0, fillcolor="gold", line_width=0)
            fig.update_layout(title="Yörünge (x konumu – yükseklik, gözlenen)", xaxis_title="x konumu",
                              yaxis_title="yükseklik", height=340)
        elif env_key == "bipedalwalker":
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=["gövde açısı", "yatay hız"])
            for k, e in enumerate(eps):
                for j, d in enumerate([0, 2]):
                    fig.add_scatter(y=e["seen"][:, d], name=POL[k], showlegend=j == 0,
                                    line=dict(color=PCOL[POL[k]]), row=j + 1, col=1)
            fig.update_layout(title="Gövde açısı ve yatay hız (gözlenen)", height=340)
        else:
            for k, e in enumerate(eps):
                fig.add_scatter(y=e["seen"][:, 2], name=POL[k], line=dict(color=PCOL[POL[k]]))
            fig.add_hline(y=0.2095, line_dash="dot")
            fig.add_hline(y=-0.2095, line_dash="dot")
            fig.update_layout(title="Çubuk açısı (± sınır 12°)", xaxis_title="adım", yaxis_title="rad", height=340)
        g2.plotly_chart(fig, **WIDE)

        g3, g4 = st.columns(2)
        if B["E"]["discrete"]:
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=POL, vertical_spacing=0.08)
            for k, e in enumerate(eps):
                fig.add_scatter(y=[B["E"]["short"][int(a)] for a in e["acts"][:-1]], mode="markers",
                                marker=dict(size=3, color=PCOL[POL[k]]), showlegend=False, row=k + 1, col=1)
            fig.update_layout(title="Seçilen eylem (her adım)", height=420)
        else:
            onames = list(B["E"]["names"].output_names)
            fig = make_subplots(rows=len(onames), cols=1, shared_xaxes=True, subplot_titles=onames)
            for k, e in enumerate(eps):
                a = np.asarray(e["acts"][:-1], float)
                for j in range(len(onames)):
                    fig.add_scatter(y=a[:, j], name=POL[k], showlegend=j == 0, line=dict(color=PCOL[POL[k]]),
                                    row=j + 1, col=1)
            fig.update_layout(title="Eylem bileşenleri", height=420)
        g3.plotly_chart(fig, **WIDE)

        C = eps[1]["contribs"]
        share = C / np.maximum(C.sum(1, keepdims=True), 1e-9)
        fig = px.imshow(share.T, aspect="auto", color_continuous_scale="Oranges", origin="lower",
                        labels=dict(x="adım", y="kural", color="pay"),
                        y=[f"K{r + 1}" for r in range(share.shape[1])])
        fig.update_layout(title="Bulanık öğrenci: her adımda kuralların karardaki payı", height=420)
        g4.plotly_chart(fig, **WIDE)

        tot = share.mean(0)
        order = np.argsort(-tot)
        fig = go.Figure(go.Bar(x=[f"Kural {r + 1}" for r in order], y=tot[order], marker_color="#c85a1e",
                               hovertext=[B["texts"][r] for r in order]))
        fig.update_layout(title="Bu bölümde kuralların ortalama payı (fareyle üzerine gelince kural metni)",
                          yaxis_tickformat=".0%", height=320)
        st.plotly_chart(fig, **WIDE)
        st.caption("Pay: ayrık eylemde kararı destekleyen toplamsal katkılar, sürekli eylemde katkı büyüklüğü; "
                   "her adımda toplamı 1'dir.")

# =============================================================================================
# 2) Kural tabanı
# =============================================================================================
with tab_rules:
    st.markdown(f"**{B['n_rules']} kural.** Kurallar destek (eğitim verisinde ortalama normalize ateşleme) "
                "sırasıyla listelenir. Koşul metinleri yalnızca sunum içindir: etkisi küçük koşullar metinden "
                "çıkarılır, model değişmez.")
    df = pd.DataFrame([dict(Kural=r.index + 1, **{"EĞER … İSE …": B["texts"][r.index]},
                            Destek=r.support, Baskınlık=r.dominant_rate, Koşul=r.n_conditions)
                       for r in B["rules"]])
    st.dataframe(df, hide_index=True, **WIDE,
                 column_config={"Destek": st.column_config.ProgressColumn(format="%.2f", min_value=0,
                                                                          max_value=float(df.Destek.max())),
                                "Baskınlık": st.column_config.NumberColumn(format="%.2f", help="Kuralın en yüksek ateşlenen kural olduğu durumların oranı"),
                                "EĞER … İSE …": st.column_config.TextColumn(width="large")})

    st.subheader("Üyelik fonksiyonları")
    names = B["E"]["names"]
    dims = list(range(len(names.features)))
    bd_m = binary_dims_of(B["model"])
    j = st.selectbox("Girdi", dims, format_func=lambda j: names.features[j] + ("  (ikili · sigmoid kapı)" if j in bd_m else ""))
    c, sgm = (v.detach().numpy() for v in B["model"].fuzzify.mf.center_and_width())
    xs, xm = B["model"].x_std.detach().numpy(), B["model"].x_mean.detach().numpy()
    cr, sr = c[:, j] * xs[j] + xm[j], sgm[:, j] * xs[j]
    data = B["splits"].train.obs[:, j]
    lo, hi = np.quantile(data, [0.005, 0.995])
    grid = np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 400)
    top = [r.index for r in B["rules"]][:st.slider("Gösterilecek kural sayısı (desteğe göre)", 1, B["n_rules"],
                                                   min(8, B["n_rules"]))]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_histogram(x=data, nbinsx=80, marker_color="lightgray", name="eğitim verisi", opacity=0.6,
                      secondary_y=True)
    if j in bd_m:                                            # ikili girdi: μ = sigmoid(a·(x_std − t))
        mf = B["model"].fuzzify.mf
        k = bd_m.index(j)
        ga, gt = mf.gate_a.detach().numpy()[:, k], mf.gate_t.detach().numpy()[:, k]
        grid = np.linspace(-0.25, 1.25, 300)
        gstd = (grid - xm[j]) / xs[j]
        for r in top:
            yy = 1.0 / (1.0 + np.exp(-ga[r] * (gstd - gt[r])))
            yön = "yere değiyor" if ga[r] > 0 else "yere değmiyor"
            fig.add_scatter(x=grid, y=yy, name=f"Kural {r + 1} ({yön})", secondary_y=False)
        fig.update_xaxes(tickvals=[0, 1], ticktext=["0 (temas yok)", "1 (temas var)"])
        baslik = (f"{names.features[j]}: kural bazında sigmoid kapılar "
                  f"(eğim > 0 → 'yere değiyor', eğim < 0 → 'yere değmiyor')")
    else:
        for r in top:
            fig.add_scatter(x=grid, y=np.exp(-0.5 * ((grid - cr[r]) / sr[r]) ** 2), name=f"Kural {r + 1}",
                            secondary_y=False)
        edges = B["splits"].train.obs[:, j]
        for q in np.quantile(edges, [0.2, 0.4, 0.6, 0.8]):
            fig.add_vline(x=q, line_dash="dot", line_color="gray")
        baslik = f"{names.features[j]}: kural bazında Gauss üyelikleri (noktalı çizgiler = dilsel terim sınırları)"
    fig.update_yaxes(title_text="üyelik derecesi μ", range=[0, 1.05], secondary_y=False)
    fig.update_yaxes(showticklabels=False, secondary_y=True)
    fig.update_layout(title=baslik, height=420, xaxis_title=names.features[j])
    st.plotly_chart(fig, **WIDE)

# =============================================================================================
# 2b) Kuralları düzenle
# =============================================================================================
with tab_edit:
    bkey = f"{env_key}|{t_sel}|{run}|{s_sel}"
    store = st.session_state.setdefault("edits", {})
    edits = store.setdefault(bkey, empty_edits())
    ver = st.session_state.setdefault("edit_ver", 0)
    names = B["E"]["names"]
    discrete = B["E"]["discrete"]
    sup = {r.index: r.support for r in B["rules"]}
    order = [r.index for r in B["rules"]]                       # desteğe göre sıralı

    st.markdown("Kural tabanını **elle** değiştirip politikanın nasıl değiştiğini görün: bir kuralı kapatın, "
                "ağırlığını değiştirin, sonucunu başka bir eyleme çevirin ya da bir koşulunu düzenleyin. "
                "Orijinal model hiç değişmez; düzenlemeler onun bir kopyasına uygulanır.")

    p1, p2, p3, p4 = st.columns([1, 1.4, 0.6, 1.2])
    if p1.button("↩️ Tümünü sıfırla"):
        store[bkey] = edits = empty_edits()
        st.session_state.edit_ver += 1
    k_keep = p3.number_input("k", 1, B["n_rules"], min(4, B["n_rules"]), label_visibility="collapsed")
    if p2.button(f"Yalnız en destekli k kuralı bırak →"):
        store[bkey] = edits = empty_edits()
        for r in order[int(k_keep):]:
            edits["rules"][str(r)] = {"active": False}
        st.session_state.edit_ver += 1
    if p4.button("En destekli kuralı kapat"):
        edits["rules"].setdefault(str(order[0]), {})["active"] = False
        st.session_state.edit_ver += 1

    # ---- kural tablosu ----
    act_opts = list(names.action_names) if discrete else None
    rows = []
    for r in order:
        ed = edits["rules"].get(str(r), {})
        row = {"Kural": r + 1, "Aktif": ed.get("active", True), "Ağırlık": float(ed.get("weight", 1.0))}
        if discrete:
            cur = int(B["model"].consequent.rule_bias()[r].argmax())
            row["Sonuç"] = act_opts[int(ed["action"])] if ed.get("action") is not None else act_opts[cur]
        row["Destek"] = sup[r]
        row["EĞER … İSE … (orijinal)"] = B["texts"][r]
        rows.append(row)
    cfgc = {"Kural": st.column_config.NumberColumn(disabled=True, width="small"),
            "Aktif": st.column_config.CheckboxColumn(width="small"),
            "Ağırlık": st.column_config.NumberColumn(min_value=0.0, max_value=5.0, step=0.1, format="%.1f",
                                                     width="small", help="Kuralın ateşlenmesi bu sayıyla çarpılır"),
            "Destek": st.column_config.NumberColumn(disabled=True, format="%.2f", width="small"),
            "EĞER … İSE … (orijinal)": st.column_config.TextColumn(disabled=True, width="large")}
    if discrete:
        cfgc["Sonuç"] = st.column_config.SelectboxColumn(options=act_opts, required=True, width="medium")
    ed_df = st.data_editor(pd.DataFrame(rows), column_config=cfgc, hide_index=True, key=f"rule_tab_{bkey}_{ver}",
                           **WIDE)
    for _, row in ed_df.iterrows():
        r = int(row["Kural"]) - 1
        cur = edits["rules"].get(str(r), {})
        new = {}
        if not bool(row["Aktif"]):
            new["active"] = False
        if float(row["Ağırlık"]) != 1.0:
            new["weight"] = float(row["Ağırlık"])
        if discrete:
            a = act_opts.index(row["Sonuç"])
            if a != int(B["model"].consequent.rule_bias()[r].argmax()):
                new["action"] = a
        elif cur.get("action") is not None:
            new["action"] = cur["action"]
        if new:
            edits["rules"][str(r)] = new
        else:
            edits["rules"].pop(str(r), None)

    # ---- sürekli eylem: kural sonucu ----
    if not discrete:
        with st.expander("Bir kuralın sonucunu değiştir (sürekli eylem)"):
            r = st.selectbox("Kural", order, format_func=lambda r: f"Kural {r + 1}", key="cons_r")
            curv = B["model"].consequent.rule_bias()[r].detach().numpy()
            onames = list(names.output_names)
            hint = (" Ana motor ≤ 0 kapalı; yan motor < −0,5 sol, > +0,5 sağ." if env_key == "lunarlander_cont"
                    else " Ortam her bileşeni −1..+1 aralığında keser.")
            st.caption(f"Şu an: {D.action_text(curv, B['E'])}.{hint}")
            ccols = st.columns(len(onames))
            vals = [ccols[j].slider(onames[j], -1.0, 1.0, float(np.clip(curv[j], -1, 1)), 0.05, key=f"cv_{r}_{j}")
                    for j in range(len(onames))]
            if st.button("Sonucu uygula"):
                edits["rules"].setdefault(str(r), {})["action"] = vals
                st.session_state.edit_ver += 1
                st.rerun()

    # ---- koşul düzenleme ----
    with st.expander("Bir koşulu düzenle (üyelik fonksiyonu)"):
        bd = binary_dims_of(B["model"])
        cc1, cc2 = st.columns(2)
        r = cc1.selectbox("Kural", order, format_func=lambda r: f"Kural {r + 1}", key="cond_r")
        d = cc2.selectbox("Girdi", list(range(len(names.features))), format_func=lambda j: names.features[j],
                          key="cond_d")
        st.caption(f"Orijinal kural: {B['texts'][r]}")
        key = f"{r}:{d}"
        prev = edits["conds"].get(key, {})
        if d in bd:
            on = bool(B["model"].fuzzify.mf.gate_direction()[r, bd.index(d)])
            opts = {"on": "yere değmeli", "off": "yere değmemeli", "any": "fark etmez"}
            cur = prev.get("gate", "on" if on else "off")
            g = st.radio(f"{names.features[d]}", list(opts), index=list(opts).index(cur),
                         format_func=opts.get, horizontal=True, key=f"g_{key}")
            if st.button("Koşulu uygula", key="ap_gate"):
                if g == ("on" if on else "off"):
                    edits["conds"].pop(key, None)
                else:
                    edits["conds"][key] = {"gate": g}
                st.session_state.edit_ver += 1
                st.rerun()
        else:
            c_, s_ = (v.detach().numpy() for v in B["model"].fuzzify.mf.center_and_width())
            xs, xm = B["model"].x_std.numpy(), B["model"].x_mean.numpy()
            c0, s0 = float(c_[r, d] * xs[d] + xm[d]), float(s_[r, d] * xs[d])
            data = B["splits"].train.obs[:, d]
            lo, hi = (float(v) for v in np.quantile(data, [0.005, 0.995]))
            lo, hi = min(lo, c0), max(hi, c0)
            dropc = st.checkbox("Bu koşulu kaldır (fark etmez)", value=bool(prev.get("drop")), key=f"dr_{key}")
            k1, k2 = st.columns(2)
            cnew = k1.slider("Merkez", lo, hi, float(prev.get("center", c0)), (hi - lo) / 200, disabled=dropc,
                             key=f"ce_{key}")
            snew = k2.select_slider("Genişlik çarpanı", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],
                                    float(prev.get("scale", 1.0)), disabled=dropc, key=f"sc_{key}")
            grid = np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 300)
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_histogram(x=data, nbinsx=60, marker_color="lightgray", opacity=0.6, name="eğitim verisi",
                              secondary_y=True)
            fig.add_scatter(x=grid, y=np.exp(-0.5 * ((grid - c0) / s0) ** 2), name="orijinal",
                            line=dict(color="#3465a4"))
            ynew = np.ones_like(grid) if dropc else np.exp(-0.5 * ((grid - cnew) / (s0 * snew)) ** 2)
            fig.add_scatter(x=grid, y=ynew, name="düzenlenmiş", line=dict(color="#c85a1e", dash="dash"))
            fig.update_yaxes(range=[0, 1.05], title_text="μ", secondary_y=False)
            fig.update_yaxes(showticklabels=False, secondary_y=True)
            fig.update_layout(height=300, margin=dict(t=20), xaxis_title=names.features[d])
            st.plotly_chart(fig, **WIDE)
            if st.button("Koşulu uygula", key="ap_cond"):
                if dropc:
                    edits["conds"][key] = {"drop": True}
                elif abs(cnew - c0) < 1e-9 and snew == 1.0:
                    edits["conds"].pop(key, None)
                else:
                    edits["conds"][key] = {"center": cnew, "scale": snew}
                st.session_state.edit_ver += 1
                st.rerun()

    # ---- özet ----
    lines = describe_edits(B, edits)
    if not lines:
        st.info("Henüz düzenleme yok: model orijinaliyle aynı.")
    else:
        st.markdown("**Yapılan düzenlemeler:** " + " · ".join(lines))

    if lines:
        em = apply_edits(B, edits)
        etexts = D.rule_texts(em, B["splits"].train.obs, B["E"])
        changed_rules = sorted({int(k.split(":")[0]) for k in edits["conds"]} |
                               {int(k) for k, v in edits["rules"].items() if v.get("action") is not None})
        if changed_rules:
            with st.expander("Düzenlenen kuralların yeni metni", expanded=True):
                for r in changed_rules:
                    st.markdown(f"**Kural {r + 1}**  \n~~{B['texts'][r]}~~  \n→ {etexts[r]}")

        st.subheader("Düzenlemeyi dene")
        ek = json.dumps(edits, sort_keys=True) + bkey
        off = offline_check(B, em)
        q1, q2, q3 = st.columns(3)
        lab = "öğretmenle uyum (test verisi)" if discrete else "öğretmene R² (test verisi)"
        q1.metric(f"Orijinal {lab}", f"{off['orig']:.3f}")
        q2.metric(f"Düzenlenmiş {lab}", f"{off['new']:.3f}", f"{off['new'] - off['orig']:+.3f}")
        q3.metric("Kararı değişen test durumu", f"%{100 * off['changed']:.1f}")

        e1, e2, e3 = st.columns([1, 1, 1])
        n_ep = e1.slider("Bölüm sayısı", 3, 20, 5, key="ed_nep")
        sg = e2.select_slider("Gürültü σ", [0.0, 0.25, 0.5], 0.0, key="ed_sig")
        if e3.button("▶️ Ortamda karşılaştır", type="primary"):
            ep_pol = TorchPolicy(em, ActionSpec.from_meta(B["meta"]))
            bar = st.progress(0.0, "Orijinal bulanık koşuyor…")
            r0 = evaluate_returns(B["fuzzy"], B["E"]["env_id"], sg, B["obs_std"], n_ep, 0, B["noise_dims"])
            bar.progress(0.5, "Düzenlenmiş bulanık koşuyor…")
            r1 = evaluate_returns(ep_pol, B["E"]["env_id"], sg, B["obs_std"], n_ep, 0, B["noise_dims"])
            bar.empty()
            st.session_state.ed_res = dict(key=ek, r0=r0, r1=r1, sg=sg)
        res = st.session_state.get("ed_res")
        if res and res["key"] == ek:
            m1, m2 = st.columns(2)
            m1.metric("Orijinal: ortalama getiri", f"{res['r0'].mean():.1f}", f"± {res['r0'].std():.1f}",
                      delta_color="off")
            m2.metric("Düzenlenmiş: ortalama getiri", f"{res['r1'].mean():.1f}",
                      f"{res['r1'].mean() - res['r0'].mean():+.1f}")
            fig = go.Figure()
            fig.add_bar(x=[f"b{k + 1}" for k in range(len(res["r0"]))], y=res["r0"], name="orijinal",
                        marker_color="#3465a4")
            fig.add_bar(x=[f"b{k + 1}" for k in range(len(res["r1"]))], y=res["r1"], name="düzenlenmiş",
                        marker_color="#c85a1e")
            fig.update_layout(barmode="group", height=300, yaxis_title="getiri",
                              title=f"Aynı başlangıçlarla bölüm bölüm getiri (σ = {res['sg']})")
            st.plotly_chart(fig, **WIDE)
        elif res:
            st.caption("Düzenleme değişti; karşılaştırmayı yeniden çalıştırın.")

        st.markdown("**Tek bölümü izle:** öğretmen | düzenlenmiş bulanık | orijinal bulanık")
        w1, w2 = st.columns([1, 1])
        wseed = w1.number_input("Başlangıç tohumu", 0, 10_000_000, int(st.session_state.get("ep_seed", 85185)),
                                key="ed_seed")
        if w2.button("▶️ Bölümü çalıştır"):
            ep_pol = TorchPolicy(em, ActionSpec.from_meta(B["meta"]))
            with st.spinner("Koşuyor…"):
                eps = [run_one(B, 0, int(wseed), 0.0),
                       run_one(B, 1, int(wseed), 0.0, policy=ep_pol, model=em),
                       run_one(B, 1, int(wseed), 0.0)]
            st.session_state.ed_eps = dict(key=ek + str(wseed), eps=eps, texts=etexts)
        we = st.session_state.get("ed_eps")
        if we and we["key"] == ek + str(wseed):
            eps = we["eps"]
            cols = st.columns(3)
            for col, lab, e in zip(cols, ["Öğretmen", "Düzenlenmiş bulanık", "Orijinal bulanık"], eps):
                col.metric(lab, f"{e['total']:.1f}")
                lb = e["end"][0]
                col.markdown(f"**:{'green' if '✓' in lb else ('red' if '✗' in lb else 'orange')}[{lb}]**")
            T = max(len(e["frames"]) for e in eps)
            tt = st.slider("Kare", 0, T - 1, min(100, T - 1), key="ed_kare")
            titles = ["Öğretmen (PPO sinir ağı)", "Bulanık — DÜZENLENMİŞ", "Bulanık — orijinal"]
            st.image(D.compose(eps, tt, int(wseed), 1, 1, we["texts"], B["E"], titles,
                               f"Başlangıç tohumu {int(wseed)} · alt şerit düzenlenmiş kural tabanını gösterir"),
                     **WIDE)


# =============================================================================================
# 3) Tek durumu açıkla
# =============================================================================================
with tab_state:
    names = B["E"]["names"]
    X = B["splits"].test.obs if hasattr(B["splits"], "test") else B["splits"].train.obs
    D_ = X.shape[1]
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("🎲 Test verisinden rastgele durum") or "state" not in st.session_state \
            or len(st.session_state.state) != D_:
        st.session_state.state = X[np.random.default_rng().integers(len(X))].astype(float)
        for d in range(D_):
            st.session_state[f"sl_{d}"] = float(st.session_state.state[d])
    if b2.button("🎬 Canlı demodaki kareyi al", disabled="eps" not in st.session_state
                 or st.session_state.get("eps_key", (None,))[0] != env_key):
        e = st.session_state.eps[1]
        tt = min(st.session_state.get("kare", 0), len(e["seen"]) - 1)
        for d in range(D_):
            st.session_state[f"sl_{d}"] = float(e["seen"][tt][d])
    cols = st.columns(4)
    x = np.zeros(D_, dtype=np.float32)
    for d in range(D_):
        lo, hi = np.quantile(B["splits"].train.obs[:, d], [0.005, 0.995])
        if names.styles[d] == BINARY:
            x[d] = float(cols[d % 4].toggle(names.features[d] + " yere değiyor",
                                            value=st.session_state.get(f"sl_{d}", 0.0) > 0.5))
        else:
            v = float(np.clip(st.session_state.get(f"sl_{d}", (lo + hi) / 2), lo, hi))
            st.session_state[f"sl_{d}"] = v
            x[d] = cols[d % 4].slider(names.features[d], float(lo), float(hi), step=float((hi - lo) / 200),
                                      key=f"sl_{d}")

    ta, fa, tr = B["teacher"].act(x), B["fuzzy"].act(x), B["tree"].act(x)
    m1, m2, m3 = st.columns(3)
    for col, lab, a in [(m1, POL[0], ta), (m2, POL[1], fa), (m3, POL[2], tr)]:
        col.metric(lab, D.action_text(a, B["E"]))

    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("**Bulanık öğrenci: kuralların bu karara katkısı**")
        if B["additive"] and B["E"]["discrete"]:
            cvec, margin, dec, a2 = rule_contributions(B["model"], x[None])
            cvec = cvec[0].numpy()
            sub = (f"Pozitif = '{B['E']['short'][int(dec[0])]}' kararını destekler, negatif = ikinci aday "
                   f"'{B['E']['short'][int(a2[0])]}' lehine. Toplam = skor farkı {float(margin[0]):.2f} (tam ayrışım).")
        elif B["additive"]:
            cc = rule_contributions_continuous(B["model"], x[None])[0][0].numpy()
            comp = st.radio("Eylem bileşeni", list(range(len(names.output_names))),
                            format_func=lambda i: names.output_label(i), horizontal=True)
            cvec = cc[:, comp]
            sub = "Katkı = kuralın bu bileşeni ortalamadan ne kadar yukarı/aşağı ittiği (toplamı tam çıktıyı verir)."
        else:
            cvec = B["model"].rule_weights(torch.as_tensor(x[None])).detach().numpy()[0]
            sub = "Normalize ateşleme derecesi."
        order = np.argsort(-np.abs(cvec))[:10]
        fig = go.Figure(go.Bar(y=[f"Kural {r + 1}" for r in order][::-1], x=cvec[order][::-1], orientation="h",
                               marker_color=["#c85a1e" if v > 0 else "#3465a4" for v in cvec[order][::-1]],
                               hovertext=[B["texts"][r] for r in order][::-1]))
        fig.update_layout(height=380, xaxis_title="katkı", margin=dict(t=10))
        st.plotly_chart(fig, **WIDE)
        st.caption(sub)
        w = B["model"].rule_weights(torch.as_tensor(x[None])).detach().numpy()[0]
        for r in order[:3]:
            st.markdown(f"**Kural {r + 1}** (katkı {cvec[r]:+.2f}, ateşleme payı %{100 * w[r]:.0f}): {B['texts'][r]}")
    with right:
        st.markdown("**Karar ağacının izlediği yol**")
        tr_ = B["tree"].tree.tree_
        node, steps = 0, []
        while tr_.children_left[node] != tr_.children_right[node]:
            f, th = tr_.feature[node], tr_.threshold[node]
            go_left = x[f] <= th
            steps.append(f"{names.features[f]} {'≤' if go_left else '>'} {th:.3f}  (değer {x[f]:.3f})")
            node = tr_.children_left[node] if go_left else tr_.children_right[node]
        st.markdown("\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)) + f"\n\n→ **{D.action_text(tr, B['E'])}**")
        st.caption("Ağaç her adımda tek bir eşik kontrol eder; bulanık model tüm kuralları birlikte tartar.")

# =============================================================================================
# 4) Canlı gürültü testi
# =============================================================================================
with tab_noise:
    st.markdown("Üç politikayı gözlem gürültüsü altında **görselleştirmeden** birçok bölüm koşturur. "
                "Bölüm k'nın ortam tohumu `tohum×10000+k`'dır (projedeki eşli tasarım).")
    n1, n2, n3 = st.columns(3)
    sig = n1.multiselect("σ değerleri", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5], [0.0, 0.25, 0.5, 1.0])
    n_ep = n2.slider("σ başına bölüm", 3, 30, 5)
    nseed = n3.number_input("Değerlendirme tohumu", 0, 10_000, 0)
    if st.button("▶️ Gürültü testini başlat", type="primary"):
        rows, bar = [], st.progress(0.0)
        jobs = [(s, k) for s in sorted(sig) for k in range(3)]
        for i, (s, k) in enumerate(jobs):
            bar.progress(i / len(jobs), f"σ={s}, {POL[k]}…")
            pol = [B["teacher"], B["fuzzy"], B["tree"]][k]
            r = evaluate_returns(pol, B["E"]["env_id"], s, B["obs_std"], n_ep, int(nseed), B["noise_dims"])
            rows += [dict(sigma=s, politika=POL[k], getiri=v) for v in r]
        bar.empty()
        st.session_state.noise_df = pd.DataFrame(rows)
        st.session_state.noise_key = (env_key, t_sel, run, s_sel)
    if st.session_state.get("noise_key") == (env_key, t_sel, run, s_sel):
        ndf = st.session_state.noise_df
        agg = ndf.groupby(["sigma", "politika"]).getiri.agg(["mean", "std", "count"]).reset_index()
        agg["se"] = agg["std"] / np.sqrt(agg["count"])
        fig = px.line(agg, x="sigma", y="mean", color="politika", error_y="se", markers=True,
                      color_discrete_map=PCOL, labels=dict(sigma="gürültü σ", mean="ortalama getiri"))
        fig.update_layout(title="Getiri – gürültü (hata çubuğu: standart hata)", height=420)
        st.plotly_chart(fig, **WIDE)
        st.dataframe(agg.pivot(index="sigma", columns="politika", values="mean").round(1), **WIDE)
        st.caption("Az bölümle sonuçlar oynaktır; rapordaki sayılar 3 öğretmen × 10 öğrenci üzerinden alınmıştır.")

# =============================================================================================
# 5) Kayıtlı sonuçlar (results/ klasöründeki CSV'ler)
# =============================================================================================
with tab_res:
    root = env_root(env_key)
    st.markdown(f"`{root}` klasöründeki kayıtlı deney çıktıları.")

    def csv(name):
        p = root / name
        return pd.read_csv(p) if p.exists() else None

    r1, r2 = st.columns(2)
    p = csv("pareto.csv")
    if p is not None:
        p = p.assign(yöntem=p["method"].map(lambda m: "karar ağacı" if m == "tree" else f"bulanık ({m})"))
        fig = px.line(p, x="n_rules", y="fidelity", color="yöntem", markers=True,
                      labels=dict(n_rules="kural / yaprak sayısı", fidelity="sadakat"))
        fig.update_layout(title="Sadakat – kural sayısı (pareto.csv)", height=380)
        r1.plotly_chart(fig, **WIDE)
        fig = px.line(p, x="n_rules", y="ret", color="yöntem", markers=True,
                      labels=dict(n_rules="kural / yaprak sayısı", ret="ortamda getiri"))
        fig.update_layout(title="Getiri – kural sayısı (pareto.csv)", height=380)
        r2.plotly_chart(fig, **WIDE)

    r3, r4 = st.columns(2)
    ab = B["s_dir"] / "rule_ablation.csv"
    if ab.exists():
        a = pd.read_csv(ab)
        fig = go.Figure()
        fig.add_scatter(x=a.k, y=a.keep_return, name="yalnız en ağır k kural", mode="lines+markers",
                        error_y=dict(array=a.keep_std, visible=True))
        fig.add_scatter(x=a.k, y=a.drop_return, name="en ağır k kural çıkarılınca", mode="lines+markers",
                        error_y=dict(array=a.drop_std, visible=True))
        fig.update_layout(title="Kural ablasyonu (seçili öğrenci)", xaxis_title="k", yaxis_title="getiri", height=380)
        r3.plotly_chart(fig, **WIDE)
    rt = csv("robust_test.csv")
    if rt is not None:
        g = rt.groupby(["model", "sigma"]).fid.agg(["mean", "std"]).reset_index()
        g["model"] = g["model"].map({"bulanik": "bulanık (temiz)", "ince_ayarli": "bulanık (gürültüye duyarlı ince ayar)",
                                     "agac": "karar ağacı", "tree": "karar ağacı"}).fillna(g["model"])
        fig = px.line(g, x="sigma", y="mean", color="model", error_y="std", markers=True,
                      labels=dict(sigma="gürültü σ", mean="sadakat"))
        fig.update_layout(title="Gürültüye duyarlı ince ayar (robust_test.csv)", height=380)
        r4.plotly_chart(fig, **WIDE)

    r5, r6 = st.columns(2)
    nl = csv("noise_light.csv")
    if nl is not None:
        g = nl.groupby(["group", "sigma"]).normalized_return.mean().reset_index()
        fig = px.line(g, x="sigma", y="normalized_return", color="group", markers=True,
                      labels=dict(sigma="gürültü σ", normalized_return="normalize getiri", group=""))
        fig.update_layout(title="Gürültü altında getiri (noise_light.csv)", height=380)
        r5.plotly_chart(fig, **WIDE)
    hist = B["s_dir"] / "history.csv"
    if hist.exists():
        h = pd.read_csv(hist)
        fig = px.line(h, x="epoch", y=["train_loss", "val_loss"], labels=dict(value="kayıp", variable=""))
        fig.update_layout(title="Eğitim eğrisi (seçili öğrenci)", height=380)
        r6.plotly_chart(fig, **WIDE)

    dg = csv("dagger_test.csv")
    if dg is not None:
        st.markdown("---")
        st.subheader("DAgger: öğrencinin kendi sürdüğü durumlardan veri toplama")
        st.caption("Öğrenci ortamı kendisi sürer, öğretmen bu durumları etiketler, veri büyür ve öğrenci yeniden "
                   "eğitilir (4 tur). Gürültülü DAgger'da öğrenci gürültülü sensörle sürer, öğretmen gerçek durumu "
                   "etiketler. Karar ağacına aynı protokol uygulanır.")
        MLAB = {"orijinal": "Bulanık (özgün)", "dagger": "Bulanık + DAgger", "dagger_gurultu": "Bulanık + gürültülü DAgger",
                "agac": "Karar ağacı", "agac_dagger": "Karar ağacı + DAgger"}
        MCOL = {"Bulanık (özgün)": "#c85a1e", "Bulanık + DAgger": "#e8a33d", "Bulanık + gürültülü DAgger": "#2e8b57",
                "Karar ağacı": "#5a5a5a", "Karar ağacı + DAgger": "#9a9a9a"}
        per = dg.groupby(["teacher", "seed", "model", "sigma"])[["getiri", "uyum"]].mean().reset_index()
        g = per.groupby(["model", "sigma"]).getiri.agg(["mean", "std", "count"]).reset_index()
        g["se"] = g["std"] / np.sqrt(g["count"])
        g["model"] = g["model"].map(MLAB)
        d1, d2 = st.columns(2)
        fig = px.line(g, x="sigma", y="mean", color="model", error_y="se", markers=True, color_discrete_map=MCOL,
                      labels=dict(sigma="gözlem gürültüsü σ", mean="ortalama getiri", model=""))
        n_st = per[["teacher", "seed"]].drop_duplicates().shape[0]
        fig.update_layout(title=f"Getiri – gürültü ({n_st} öğrenci, hata çubuğu: standart hata)", height=420)
        d1.plotly_chart(fig, **WIDE)
        u = per.groupby(["model", "sigma"]).uyum.mean().reset_index()
        u["model"] = u["model"].map(MLAB)
        ylab = "öğretmenle uyum (kendi yörüngesinde)" if env_key != "lunarlander_cont" else "öğretmenden RMSE (düşük iyi)"
        fig = px.line(u, x="sigma", y="uyum", color="model", markers=True, color_discrete_map=MCOL,
                      labels=dict(sigma="gözlem gürültüsü σ", uyum=ylab, model=""))
        fig.update_layout(title="Öğrencinin kendi yörüngesinde öğretmene yakınlığı", height=420)
        d2.plotly_chart(fig, **WIDE)
        d3, _ = st.columns(2)
        tr_ = csv("dagger_tur.csv")
        if tr_ is not None:
            tt = tr_.groupby(["model", "tur"]).getiri.mean().reset_index()
            tt["model"] = tt["model"].map(MLAB)
            fig = px.line(tt, x="tur", y="getiri", color="model", markers=True, color_discrete_map=MCOL,
                          labels=dict(tur="DAgger turu (0 = özgün)", getiri="getiri (σ=0, 5 bölüm)", model=""))
            fig.update_layout(title="Tur tur gelişim", height=360)
            d3.plotly_chart(fig, **WIDE)
        fs = dg.groupby("model").sadakat_test.mean().rename(index=MLAB).round(3).rename("Temiz test sadakati")
        tab_ = g.pivot(index="model", columns="sigma", values="mean").round(1)
        tab_.columns = [f"getiri σ={c:g}" for c in tab_.columns]
        st.markdown("**Özet tablo**")
        st.dataframe(pd.concat([fs, tab_], axis=1).reindex([MLAB[k] for k in MLAB if MLAB[k] in fs.index]), **WIDE)

    bf = csv("behavior_fidelity.csv")
    if bf is not None:
        st.markdown("**Davranışsal sadakat (behavior_fidelity.csv)**")
        st.dataframe(bf, hide_index=True, **WIDE)

    # ---- Tasarım ve çıkarım ablasyonu (iki ortam) ----
    st.markdown("---")
    st.subheader("Tasarım ve çıkarım ablasyonu")
    abl = []
    for k in ("lunarlander", "bipedalwalker"):
        try:
            f = env_root(k) / "tasarim_ablasyonu_ozet.csv"
        except Exception:  # noqa: BLE001
            continue
        if f.exists():
            d = pd.read_csv(f)
            d.insert(0, "ortam", ENV_LABEL[k])
            abl.append(d)
    if not abl:
        st.info("tasarim_ablasyonu_ozet.csv bulunamadı (deneyler/tasarim_ozet.py ile üretilir).")
    else:
        A = pd.concat(abl, ignore_index=True)
        A["varyant"] = (A["varyant"].astype(str).str.replace(r"$\sigma$", "σ", regex=False)
                        .str.replace("--", "–", regex=False).str.replace("+ KM", "+ Karnik–Mendel", regex=False))
        env_order = list(dict.fromkeys(A["ortam"]))
        st.caption("Ana modelden her seferinde tek bir tasarım kararı değiştirildi; 3 öğretmen × 3 öğrenci ortalaması. "
                   "BipedalWalker'da sadakat R²'dir; getirisi iki tepelidir (parkuru bitir / düş), farkları temkinli okuyun.")

        def _ga(v):
            try:
                lo, hi = str(v).strip("[]").split(";")
                return float(lo), float(hi)
            except Exception:  # noqa: BLE001
                return np.nan, np.nan

        METR = {"Temiz sadakat": "sadakat_0", "Sadakat (σ = 0,5)": "sadakat_0.5", "Getiri": "getiri"}
        m_lab = st.radio("Ölçüt", list(METR), horizontal=True, key="abl_metric")
        m = METR[m_lab]
        D_ = A[A["varyant"] != "Ana model"].copy()
        D_["Δ"] = D_[f"Δ{m}"]
        lohi = D_[f"Δ{m}_GA"].map(_ga)
        D_["alt"] = D_["Δ"] - lohi.map(lambda t: t[0])
        D_["üst"] = lohi.map(lambda t: t[1]) - D_["Δ"]
        fig = px.bar(D_, y="varyant", x="Δ", color="ortam", barmode="group", orientation="h",
                     error_x="üst", error_x_minus="alt",
                     labels={"Δ": f"ana modele göre fark ({m_lab.lower()})", "varyant": ""})
        fig.add_vline(x=0, line_width=1, line_color="gray")
        fig.update_layout(title=f"Ana modele göre fark: {m_lab} (hata çubuğu: bootstrap %95 güven aralığı)",
                          height=480, yaxis=dict(autorange="reversed"), legend_title_text="")
        st.plotly_chart(fig, **WIDE)
        st.caption("Güven aralığı sıfırı içeriyorsa fark anlamlı sayılmaz. Dikkat: LunarLander'da IT2 + Karnik–Mendel "
                   "sadakati yüksek olduğu hâlde getirisi çöker; kenar çubuğundan bu öğrenciyi seçip Demo sekmesinde izleyebilirsiniz.")

        T = A.pivot_table(index="varyant", columns="ortam", sort=False,
                          values=["sadakat_0", "sadakat_0.5", "getiri", "kapsama", "toplam_koşul", "parametre"])
        T = T.rename(columns={"sadakat_0": "sadakat", "sadakat_0.5": "sadakat σ=0,5", "kapsama": "kapsama",
                              "toplam_koşul": "koşul", "parametre": "parametre"}, level=0)
        cols = ["sadakat", "sadakat σ=0,5", "getiri", "kapsama", "koşul", "parametre"]
        T = T.reindex(columns=pd.MultiIndex.from_product([cols, env_order]))
        T = T.swaplevel(0, 1, axis=1)[[(e, c) for e in env_order for c in cols]]
        T.columns = [f"{a} · {b}" for a, b in T.columns]
        st.dataframe(T.round(3), **WIDE)

    st.markdown("---")
    files = sorted(p.name for p in root.glob("*.csv"))
    if files:
        f = st.selectbox("Herhangi bir CSV'yi incele", files)
        st.dataframe(pd.read_csv(root / f), **WIDE)