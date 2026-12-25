#!/bin/bash
# スキルを直したあとに1回流す: テスト → 個人情報の検査 → 版を上げる → コミットとプッシュ → 各ツールへのリンク
#   ./update.sh "何を直したか"          変更を公開する
#   ./update.sh "何を直したか" --new    新しいファイルも含めて公開する
#   ./update.sh --check                 テストと検査だけ
#   ./update.sh --link                  リンクだけ
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD; export PYTHONDONTWRITEBYTECODE=1
stop() { echo "中止: $*" >&2; exit 1; }
link() {
    local bad=0 d s to
    for d in ~/.claude/skills ~/.qoder/skills ~/.codex/skills ~/.gemini/config/skills; do
        [ -d "$d" ] || continue
        for s in skills/*/; do
            s=$(basename "$s"); to="$d/$s"
            if [ -e "$to" ] && [ ! -L "$to" ]; then echo "リンクできない(実物のフォルダがある): $to"; bad=1; continue; fi
            ln -sfn "$ROOT/skills/$s" "$to"
        done
        echo "リンク済み: $d"
    done
    return $bad
}
check() {
    command -v uv >/dev/null || stop "uv が必要(https://docs.astral.sh/uv/)"
    local t hit w; t=$(mktemp -d); echo "テスト中(3つ同時)"
    local py=(uv run -q --no-project --python 3.13 --with numpy --with scipy --with "pillow>=10.1")
    # 個人情報: このパソコンのユーザーフォルダ、ユーザー名、git に登録したメール
    for w in "$HOME" "$(id -un)" "$(git config --global user.email || true)"; do
        [ -n "$w" ] || continue
        if hit=$(git grep -nIiF --untracked -e "$w"); then echo "$hit"; stop "個人情報らしい文字がある"; fi
    done
    "${py[@]}" python skills/fix-pixel-art/scripts/selftest.py > "$t/fix-pixel-art" 2>&1 & local a=$!
    "${py[@]}" --with "bpy==5.3.*" python skills/pixel2voxel/scripts/selftest.py > "$t/pixel2voxel" 2>&1 & local b=$!
    ( S="$ROOT/skills/illust2blender"; export PYTHONPATH="$S/scripts"; mkdir "$t/work"; cp "$S/assets/example.png" "$t/work/"; cd "$t/work"
      run=("${py[@]}" --with "bpy==5.3.*" --with scikit-image python)
      "${run[@]}" "$S/scripts/example.py" v0 && "${run[@]}" "$S/scripts/gate.py" v0/model.blend example.png --out v0/gate --no-images ) > "$t/illust2blender" 2>&1 & local c=$!
    local ng=0
    wait $a || { ng=1; echo "不合格 fix-pixel-art"; }
    wait $b || { ng=1; echo "不合格 pixel2voxel"; }
    wait $c || { ng=1; echo "不合格 illust2blender"; }
    [ $ng = 0 ] || { tail -n 8 "$t"/{fix-pixel-art,pixel2voxel,illust2blender}; stop "テストが不合格。記録: $t"; }
    rm -rf "$t"; echo "テスト 3つとも合格、個人情報の検査も合格"
}
case "${1:-}" in
    --link) link; exit ;;
    --check) check; exit ;;
    ""|-*) sed -n '2,6p' "$0"; exit 2 ;;
esac
[ "$(git branch --show-current)" = main ] || stop "main ブランチで流す"
git pull -q --ff-only || stop "GitHub 側と食い違っている"
[ -n "$(git status --porcelain)" ] || { echo "変更なし"; link; exit; }
new=$(git ls-files --others --exclude-standard)
if [ -n "$new" ] && [ "${2:-}" != --new ]; then echo "$new"; stop "新しいファイルがある。中身を見て、公開してよければ --new を付ける"; fi
check
v=$(python3 - <<'P'
import re
p = '.claude-plugin/plugin.json'; s = open(p, encoding='utf-8').read()
a, b, c = map(int, re.search(r'"version": "(\d+)\.(\d+)\.(\d+)"', s).groups()); v = f'{a}.{b}.{c + 1}'
open(p, 'w', encoding='utf-8').write(re.sub(r'"version": "[^"]+"', f'"version": "{v}"', s)); print(v)
P
)
git add -A; git commit -q -m "$1"; git push -q; echo "プッシュ済み: $v"
link
echo "残り: claude.ai のプラグイン。Claude Code で「$ROOT をプラグインとして保存して」と頼む"
