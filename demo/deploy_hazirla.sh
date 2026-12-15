#!/usr/bin/env bash
# Streamlit Community Cloud için demoyu ayrı bir klasöre (varsayılan: ../it2distill-demo) paketler.
# Ana depoya dokunmaz. Kullanım (proje kökünde):  bash demo/deploy_hazirla.sh [hedef_klasör] [conda_ortamı]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/../it2distill-demo}"
ENVN="${2:-demo}"
CONDA="${CONDA_EXE:-conda}"
cd "$ROOT"
echo ">> hedef: $OUT"
mkdir -p "$OUT"
rsync -a --delete --exclude '__pycache__' src configs demo "$OUT/"
# results: öğrenciler, damıtım verisi, CSV'ler ve best_model.zip; son ağırlıklar, loglar ve diğer arşivler hariç
rsync -a --delete --exclude '__pycache__' --exclude 'teacher_final*' --exclude '*.log' \
  --include 'best_model.zip' --exclude '*.zip' results "$OUT/"

# sürümleri yerelde çalışan demo ortamından al (bulutta aynı sürümler kurulsun)
VERS=$("$CONDA" run -n "$ENVN" python -c '
from importlib.metadata import version
for p in ["numpy","pandas","scipy","scikit-learn","pyyaml","gymnasium","stable-baselines3",
          "streamlit","plotly","pillow","imageio-ffmpeg","matplotlib","tqdm","torch"]:
    try: print(p, version(p))
    except Exception: print(p, "")
')
{
  echo "--extra-index-url https://download.pytorch.org/whl/cpu"
  echo "$VERS" | while read -r n v; do
    [ -z "$n" ] && continue
    if [ "$n" = torch ] && [ -n "$v" ]; then echo "torch==${v%%+*}+cpu"
    elif [ "$n" = gymnasium ]; then echo "gymnasium[box2d]${v:+==$v}"
    elif [ -n "$v" ]; then echo "$n==$v"
    else echo "$n"; fi
  done
} > "$OUT/requirements.txt"
printf "swig\nbuild-essential\n" > "$OUT/packages.txt"
mkdir -p "$OUT/.streamlit"
printf "[server]\nheadless = true\n" > "$OUT/.streamlit/config.toml"
printf "__pycache__/\n*.pyc\n.DS_Store\n" > "$OUT/.gitignore"
cat > "$OUT/README.md" <<'MD'
# Derin RL politikalarının okunabilir bulanık kurallara damıtılması: demo

Streamlit uygulaması: `demo/demo_app.py`.
Yerelde: `pip install -r requirements.txt && streamlit run demo/demo_app.py`
MD

echo ">> requirements.txt:"; cat "$OUT/requirements.txt"
echo ">> boyut:"; du -sh "$OUT"
find "$OUT" -type f -size +90M -exec echo "UYARI (GitHub 100 MB sınırı):" {} \;
[ -d "$OUT/.git" ] || git -C "$OUT" init -q -b main
git -C "$OUT" add -A
git -C "$OUT" commit -qm "demo güncellemesi $(date +%F)" || echo ">> değişiklik yok"
echo ">> hazır: $OUT"
