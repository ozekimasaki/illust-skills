# illust-skills

イラストやドット絵を扱う、AI エージェント向けのスキル集です。

| スキル | できること |
|---|---|
| [illust2blender](skills/illust2blender/SKILL.md) | イラスト1枚から Blender の3Dモデル(`.blend` / `.glb`)を作り、合格値とレビューで判定する |
| [fix-pixel-art](skills/fix-pixel-art/SKILL.md) | AI が作った崩れたドット絵を、1マス1色・1マス1px の PNG に直す |

## 入れ方

使いたいスキルのフォルダを、エージェントのスキル置き場所にコピーします。Claude Code の例:

```bash
mkdir -p ~/.claude/skills
cp -R skills/fix-pixel-art skills/illust2blender ~/.claude/skills/
```

Codex は `~/.codex/skills/`、Qoder は `~/.qoder/skills/`、Antigravity CLI(agy)は `~/.gemini/config/skills/` です。

## 必要なもの

| スキル | 環境 |
|---|---|
| illust2blender | Python 3.13、`pip install "bpy==5.3.*" numpy scipy scikit-image pillow` |
| fix-pixel-art | Python 3、`pip install numpy "pillow>=10.1"` |

## 使い方

画像を添えて「このイラストを3Dにして」「このドット絵を直して」と頼みます。スクリプトだけでも動きます。

```bash
python3 skills/fix-pixel-art/scripts/dotfix.py input.png --out out/v1
```

## 動作確認

```bash
python3 skills/fix-pixel-art/scripts/selftest.py
```

illust2blender の確認手順は、[SKILL.md の「0. 準備」](skills/illust2blender/SKILL.md)にあります。

## 参考にしたもの

illust2blender は、[image2blender](https://github.com/tyohnn/image2blender) と [img2threejs](https://github.com/img2threejs/img2threejs)(ともに Apache-2.0)の進め方を参考にしています。コードは独自に書いたものです。

## ライセンス

[MIT](LICENSE)
