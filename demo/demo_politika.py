"""Sunum demosu (3 ortam): Öğretmen PPO | Bulanık öğrenci | Karar ağacı (aynı kural/yaprak sayısı).

Üç politika AYNI başlangıç durumundan (aynı ortam tohumu) koşar. Bulanık panelin altında
  - büyük yazı: son 1 saniyede kararları en çok taşıyan kural (Türkçe EĞER-İSE),
  - küçük satır: bu karedeki en büyük katkılı kural.
Bölüm tohumları önceden sabit bir RNG ile çekilir (seçme yok) ve videoya yazılır.

Kullanım (proje kökünden, yani configs/ ve results/ klasörlerinin olduğu yerden):
    python demo_politika.py --env lunarlander                 # ayrık LunarLander, 16 kural
    python demo_politika.py --env lunarlander_cont            # sürekli LunarLander, 12 kural
    python demo_politika.py --env cartpole                    # CartPole, 6 kural
    python demo_politika.py --env cartpole --preview          # video yok, tek kare PNG (hızlı kontrol)
    python demo_politika.py --env bipedalwalker               # BipedalWalker, 16 kural
Seçenekler: --n-episodes 3  --teacher 0  --student-seed 0  --gif-episode 1  --run <koşu klasörü>  --out <klasör>
Gerekenler: pip install "gymnasium[box2d]" pillow imageio-ffmpeg
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import sys
from pathlib import Path as _P
for _p in _P(__file__).resolve().parents:            # proje kökündeki src/ (dosya alt klasörde olsa da)
    if (_p / "src" / "it2distill").exists():
        if str(_p / "src") not in sys.path:
            sys.path.insert(0, str(_p / "src"))
        import os as _os
        _os.chdir(_p)        # configs/ ve results/ göreli yollarla okunur; bulutta da proje kökünden çalış
        break

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import it2distill.explain.linguistic as ling
from it2distill.config.loader import load_config
from it2distill.core.types import ActionSpec
from it2distill.data.repository import data_dir, load_splits
from it2distill.distill.artifacts import load_student, student_dir
from it2distill.evaluation.policy_adapters import TorchPolicy
from it2distill.experiments.tree_baseline import fit_tree
from it2distill.explain.faithfulness import rule_contributions, rule_contributions_continuous
from it2distill.explain.names import BINARY, ORDINAL, SIGNED, ExplainNames
from it2distill.explain.rule_extractor import RuleExtractor
from it2distill.teacher.adapter import SB3TeacherPolicy
from it2distill.teacher.paths import best_model_path, teacher_dir

SELECTION_RNG_SEED = 2026          # önceden ilan edilen seçim tohumu

def ffmpeg_exe():
    """Sistem ffmpeg'i, yoksa pip ile gelen hazır ffmpeg (pip install imageio-ffmpeg)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


# ---- Türkçe adlar ---------------------------------------------------------------------------
ling._TERMS = {
    (SIGNED, 3): ["negatif", "sıfıra yakın", "pozitif"],
    (SIGNED, 5): ["çok negatif", "negatif", "sıfıra yakın", "pozitif", "çok pozitif"],
    (ORDINAL, 3): ["düşük", "orta", "yüksek"],
    (ORDINAL, 5): ["çok düşük", "düşük", "orta", "yüksek", "çok yüksek"],
}
ling._BINARY_TERMS = ["yere değmiyor", "yere değiyor"]

_LANDER_TR = ["x konumu", "yükseklik", "yatay hız", "dikey hız", "eğim açısı", "açısal hız", "sol bacak", "sağ bacak"]
_LANDER_STYLES = [SIGNED, ORDINAL, SIGNED, SIGNED, SIGNED, SIGNED, BINARY, BINARY]


def _lander_cont_tr(v, short=False) -> str:
    """LunarLanderContinuous: a[0] ana motor (<=0 kapalı, yoksa %50-100), a[1] yan motor (<-0,5 sol, >+0,5 sağ)."""
    v = np.asarray(v, dtype=float).ravel()
    main = "ana motor kapalı" if v[0] <= 0 else f"ana motor %{100 * (np.clip(v[0], 0, 1) + 1) / 2:.0f}"
    side = "yan motor kapalı" if abs(v[1]) <= 0.5 else ("sol motor" if v[1] < 0 else "sağ motor")
    if short:
        return f"{main.replace(' motor', '')} · {side.replace(' motor', '')}"
    return f"{tr_upper(main)}, {tr_upper(side)}"


_WALKER_TR = (["gövde açısı", "gövde açısal hızı", "yatay hız", "dikey hız",
               "kalça 1 açısı", "kalça 1 hızı", "diz 1 açısı", "diz 1 hızı", "bacak 1",
               "kalça 2 açısı", "kalça 2 hızı", "diz 2 açısı", "diz 2 hızı", "bacak 2"]
              + [f"lidar {i + 1}" for i in range(10)])
_WALKER_STYLES = [SIGNED] * 8 + [BINARY] + [SIGNED] * 4 + [BINARY] + [ORDINAL] * 10
_WALKER_OUT = ["kalça 1", "diz 1", "kalça 2", "diz 2"]


def _walker_tr(v, short=False) -> str:
    """BipedalWalker: 4 eklem torku (−1..+1; kural çıktısı ±2'ye kadar çıkabilir, ortam ±1'de keser)."""
    v = np.asarray(v, dtype=float).ravel()
    if short:
        return " ".join(f"{n}{x:+.2f}".replace(".", ",") for n, x in zip(["K1", "D1", "K2", "D2"], v))  # K kalça, D diz
    return tr_upper(", ".join(f"{n} torku {x:+.2f}".replace(".", ",") for n, x in zip(_WALKER_OUT, v)))


ENVS = {
    "lunarlander": dict(
        cfg="configs/env/lunarlander.yaml", env_id="LunarLander-v3", run="gaussian-nie_tan-r16-o0-bin-cov0.1",
        n_rules=16, discrete=True, fps=50,
        names=ExplainNames(_LANDER_TR, _LANDER_STYLES,
                           ["hiçbir şey yapma", "sol motoru ateşle", "ana motoru ateşle", "sağ motoru ateşle"]),
        short=["boşta", "sol motor", "ana motor", "sağ motor"]),
    "lunarlander_cont": dict(
        cfg="configs/env/lunarlander_cont.yaml", env_id="LunarLanderContinuous-v3",
        run="gaussian-nie_tan-r12-o0-bin-cb2-cov0.1", n_rules=12, discrete=False, fps=50,
        names=ExplainNames(_LANDER_TR, _LANDER_STYLES, None, ["ana motor", "yan motor"], _lander_cont_tr),
        short=None),
    "cartpole": dict(
        cfg="configs/env/cartpole.yaml", env_id="CartPole-v1", run="gaussian-nie_tan-r6-o0-cov0.1",
        n_rules=6, discrete=True, fps=50,
        names=ExplainNames(["araba konumu", "araba hızı", "çubuk açısı", "çubuk açısal hızı"], [SIGNED] * 4,
                           ["arabayı sola it", "arabayı sağa it"]),
        short=["sola it", "sağa it"]),
    "bipedalwalker": dict(
        cfg="configs/env/bipedalwalker.yaml", env_id="BipedalWalker-v3",
        run="gaussian-nie_tan-r16-o0-bin-cb2-cov0.1", n_rules=16, discrete=False, fps=50,
        names=ExplainNames(_WALKER_TR, _WALKER_STYLES, None, [f"{n} torku" for n in _WALKER_OUT], _walker_tr),
        short=None, fmt=_walker_tr),
}
ENVS["lunarlander_cont"]["fmt"] = _lander_cont_tr


def tr_upper(text: str) -> str:
    """Türkçe büyük harf: i -> İ (Python'un upper()'ı i'yi I yapar)."""
    return text.replace("i", "İ").upper()


def tr_condition(text: str) -> str:
    m = re.fullmatch(r"(.+?) is mostly (.+)", text)
    if m:
        return f"{m[1]} {m[2]}"
    m = re.fullmatch(r"(.+?) is (.+?) to (.+)", text)
    if m:
        return f"{m[1]} {m[2]}–{m[3]} arası"
    m = re.fullmatch(r"(.+?) is (.+)", text)
    return f"{m[1]} {m[2]}" if m else text


def rule_texts(model, x_train, E) -> dict[int, str]:
    names = E["names"]
    labeler = ling.LinguisticLabeler(names, x_train, 5)
    out = {}
    for r in RuleExtractor().extract(model, labeler, x_train, names):
        body = " VE ".join(tr_condition(c) for c in r.antecedent) or "her durumda"
        if E["discrete"]:
            cons = tr_upper(names.action_names[r.action])
        else:
            cons = re.sub(r"\s*\[.*\]$", "", r.consequent)        # sıra-1 uyarısı vb. eklerini at
        out[r.index] = f"EĞER {body} İSE {cons}"
    return out


def action_text(a, E) -> str:
    return E["short"][int(a)] if E["discrete"] else E.get("fmt", _lander_cont_tr)(a, short=True)


# ---- çizim ----------------------------------------------------------------------------------
def font(size, bold=False):
    for p in ["/usr/share/fonts/truetype/dejavu/" + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/Library/Fonts/Arial Unicode.ttf", "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE, F_INFO, F_RULE, F_RULE_B, F_FOOT, F_BIG = (font(26, True), font(20), font(21), font(22, True),
                                                     font(18), font(40, True))
W_P, H_P = 600, 400
HEAD, INFO, RULE_H, FOOT = 50, 40, 160, 34
W, H = 3 * W_P, HEAD + H_P + INFO + RULE_H + FOOT
COLORS = [(52, 101, 164), (200, 90, 30), (90, 90, 90)]


def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    for w in text.split(" "):
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def legs_down(env) -> bool:
    """LunarLander: iki bacak da yerde mi (gerçek durum, gürültüsüz)."""
    legs = getattr(env.unwrapped, "legs", None)
    return bool(legs) and all(getattr(leg, "ground_contact", False) for leg in legs)


def outcome(env_key, last_r, trunc, landed=False):
    """LunarLander bölümü, araç yerde hareketsiz kalınca (+100) biter. Gürültülü gözlemde politika motorları
    ara ara ateşlemeyi sürdürürse araç 'uyumaz' ve 1000 adımda süre dolar; araç yine de pistte durabilir."""
    if env_key == "cartpole":
        return ("500 ADIM DENGEDE ✓", (30, 140, 60)) if trunc else ("ÇUBUK DÜŞTÜ ✗", (190, 30, 30))
    if env_key == "bipedalwalker":       # düşünce son adım ödülü −100; parkur sonuna varınca bölüm biter
        if trunc:
            return "SÜRE DOLDU", (180, 140, 0)
        return ("DÜŞTÜ ✗", (190, 30, 30)) if last_r <= -99 else ("PARKURU BİTİRDİ ✓", (30, 140, 60))
    if trunc:
        return ("İNDİ, MOTOR SUSMADI", (180, 140, 0)) if landed else ("SÜRE DOLDU", (180, 140, 0))
    return ("İNDİ ✓", (30, 140, 60)) if last_r >= 99 else ("BAŞARISIZ ✗", (190, 30, 30))


@torch.no_grad()
def run_episode(policy, seed, E, env_key, fuzzy_model=None):
    env = gym.make(E["env_id"], render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames, acts, rets, contribs, total = [env.render()], [], [0.0], [], 0.0
    done, last_r, trunc = False, 0.0, False
    while not done:
        a = policy.act(obs)
        if fuzzy_model is not None:
            x = obs[None].astype(np.float32)
            if E["discrete"]:
                c = np.clip(rule_contributions(fuzzy_model, x)[0][0].numpy(), 0, None)   # destekleyici katkılar
            else:
                c = np.abs(rule_contributions_continuous(fuzzy_model, x)[0][0].numpy()).sum(-1)  # katkı büyüklüğü
            contribs.append(c)
        obs, rew, term, trunc, _ = env.step(a)
        total, last_r, done = total + rew, rew, term or trunc
        frames.append(env.render())
        acts.append(a)
        rets.append(total)
    landed = legs_down(env) if hasattr(env.unwrapped, "legs") else False
    env.close()
    acts.append(acts[-1])
    if fuzzy_model is not None:
        contribs.append(contribs[-1])
    return dict(frames=frames, acts=acts, rets=rets, contribs=np.array(contribs) if contribs else None,
                total=total, end=outcome(env_key, last_r, trunc, landed))


def compose(eps, t, seed, ep_no, n_eps, texts, E, titles, footer=None):
    window = E["fps"]                                   # 1 saniye
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for k, e in enumerate(eps):
        x0 = k * W_P
        d.rectangle([x0, 0, x0 + W_P, HEAD], fill=COLORS[k])
        d.text((x0 + W_P / 2, HEAD / 2), titles[k], font=F_TITLE, fill="white", anchor="mm")
        i = min(t, len(e["frames"]) - 1)
        fr = Image.fromarray(e["frames"][i])
        if fr.size != (W_P, H_P):
            fr = fr.resize((W_P, H_P))
        img.paste(fr, (x0, HEAD))
        if t >= len(e["frames"]) - 1:
            label, col = e["end"]
            label = label.replace(" ✓", "").replace(" ✗", "")      # bazı fontlarda bu simgeler kutu çıkıyor
            tw = d.textlength(label, font=F_BIG) + 60
            d.rounded_rectangle([x0 + (W_P - tw) / 2, HEAD + 40, x0 + (W_P + tw) / 2, HEAD + 110], 12,
                                fill="white", outline=col, width=4)
            d.text((x0 + W_P / 2, HEAD + 75), label, font=F_BIG, fill=col, anchor="mm")
        at = f"eylem: {action_text(e['acts'][i], E)}"
        d.text((x0 + 14, HEAD + H_P + INFO / 2), at, font=F_INFO if d.textlength(at, font=F_INFO) < W_P - 200 else F_FOOT,
               fill="black", anchor="lm")
        d.text((x0 + W_P - 14, HEAD + H_P + INFO / 2), f"toplam ödül: {e['rets'][i]:.0f}", font=F_INFO,
               fill="black", anchor="rm")
        if k < 2:
            d.line([x0 + W_P, 0, x0 + W_P, HEAD + H_P + INFO], fill="white", width=3)
    # kural şeridi
    y0 = HEAD + H_P + INFO
    d.rectangle([0, y0, W, y0 + RULE_H], fill=(253, 240, 228))
    d.rectangle([W_P, y0 - 3, 2 * W_P, y0], fill=COLORS[1])
    e = eps[1]
    C = e["contribs"]
    i = min(t, len(C) - 1)
    win = C[max(0, i - window + 1):i + 1].sum(0)
    r = int(win.argmax())
    what = "destekleyici katkıların" if E["discrete"] else "katkı büyüklüğünün"
    d.text((20, y0 + 10), f"Son 1 saniyede kararları en çok taşıyan kural — Kural {r + 1} "
           f"({what} %{100 * win[r] / max(win.sum(), 1e-9):.0f}'i):", font=F_RULE_B, fill=COLORS[1])
    for j, line in enumerate(wrap(d, texts[r], F_RULE, W - 40)[:3]):
        d.text((20, y0 + 42 + j * 27), line, font=F_RULE, fill="black")
    c = C[i]
    rk = int(c.argmax())
    d.text((20, y0 + RULE_H - 22), f"Bu karede: Kural {rk + 1} (%{100 * c[rk] / max(c.sum(), 1e-9):.0f}) → "
           f"{action_text(e['acts'][i], E)}   ·   eylem kare kare değiştiği için anlık kural da sık değişir",
           font=F_FOOT, fill=(110, 70, 40), anchor="lm")
    d.rectangle([0, H - FOOT, W, H], fill=(235, 235, 235))
    footer = footer or (f"Rastgele başlangıç, tohum {seed}  (bölüm {ep_no}/{n_eps}; tohumlar önceden sabit "
                        f"bir RNG ile çekildi, seçme yapılmadı) — üç politika aynı başlangıç durumundan başlar")
    d.text((20, H - FOOT / 2), footer, font=F_FOOT, fill=(60, 60, 60), anchor="lm")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=list(ENVS), default="lunarlander")
    ap.add_argument("--run", default=None, help="öğrenci koşu klasörü (varsayılan: rapordaki ana öğrenci)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-episodes", type=int, default=3)
    ap.add_argument("--teacher", type=int, default=0)
    ap.add_argument("--student-seed", type=int, default=0)
    ap.add_argument("--gif-episode", type=int, default=1, help="GIF'e girecek bölüm (1'den başlar)")
    ap.add_argument("--preview", action="store_true", help="video üretme; 1. bölümden tek kare PNG kaydet")
    args = ap.parse_args()
    E = ENVS[args.env]
    run = args.run or E["run"]
    out = Path(args.out or f"demo_{args.env}")
    out.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_exe()
    if not args.preview and ff is None:
        raise SystemExit("ffmpeg bulunamadı. En kolayı: pip install imageio-ffmpeg")

    cfg = load_config(E["cfg"])
    t_dir = teacher_dir(cfg.out_dir, cfg.name, args.teacher)
    s_dir = student_dir(t_dir, run, args.student_seed)
    if not s_dir.exists():
        raise SystemExit(f"Öğrenci bulunamadı: {s_dir}")
    splits, meta = load_splits(data_dir(t_dir))
    teacher = SB3TeacherPolicy(best_model_path(t_dir))
    model, _ = load_student(s_dir)
    model.eval()
    fuzzy = TorchPolicy(model, ActionSpec.from_meta(meta))
    n_rules = int(model.fuzzify.mf.center_and_width()[0].shape[0])
    tree = fit_tree(splits.train, n_rules, E["discrete"])
    texts = rule_texts(model, splits.train.obs, E)
    titles = ["Öğretmen (PPO sinir ağı)", f"Bulanık öğrenci ({n_rules} kural)", f"Karar ağacı ({n_rules} yaprak)"]

    seeds = np.random.default_rng(SELECTION_RNG_SEED).integers(0, 100_000, args.n_episodes).tolist()
    print("seçilen tohumlar:", seeds)
    frames_dir = out / "frames"
    frames_dir.mkdir(exist_ok=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()
    n, summary = 0, []
    for ep_no, seed in enumerate(seeds, 1):
        eps = [run_episode(teacher, seed, E, args.env), run_episode(fuzzy, seed, E, args.env, model),
               run_episode(tree, seed, E, args.env)]
        summary.append((seed, [(round(float(e["total"]), 1), e["end"][0]) for e in eps]))
        print(f"tohum {seed}: öğretmen {summary[-1][1][0]}, bulanık {summary[-1][1][1]}, ağaç {summary[-1][1][2]}")
        T = max(len(e["frames"]) for e in eps) + int(1.5 * E["fps"])
        if args.preview:
            p = out / "onizleme.png"
            compose(eps, min(100, T - 1), seed, ep_no, len(seeds), texts, E, titles).save(p)
            print("önizleme:", p)
            return
        ep_dir = out / f"ep{ep_no}"
        ep_dir.mkdir(exist_ok=True)
        for f in ep_dir.glob("*.png"):
            f.unlink()
        for t in range(T):
            img = compose(eps, t, seed, ep_no, len(seeds), texts, E, titles)
            img.save(frames_dir / f"{n:06d}.png")
            img.save(ep_dir / f"{t:05d}.png")
            n += 1

    fps = str(E["fps"])
    mp4 = out / f"{args.env}_demo.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", fps, "-i", str(frames_dir / "%06d.png"),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-vf", "scale=1800:-2", str(mp4)], check=True)
    gif = out / f"{args.env}_demo_bolum{args.gif_episode}.gif"
    vf = "fps=25,scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", fps,
                    "-i", str(out / f"ep{args.gif_episode}" / "%05d.png"), "-vf", vf, str(gif)], check=True)
    with open(out / "ozet.txt", "w", encoding="utf-8") as fh:
        fh.write(f"ortam: {args.env}, öğrenci: {run} (öğretmen {args.teacher}, tohum {args.student_seed})\n")
        fh.write(f"seçim RNG tohumu: {SELECTION_RNG_SEED}\n")
        for seed, res in summary:
            fh.write(f"tohum {seed}: öğretmen {res[0]}, bulanık {res[1]}, ağaç {res[2]}\n")
    print("yazıldı:", mp4, gif)


if __name__ == "__main__":
    main()
