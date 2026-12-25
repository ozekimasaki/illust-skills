# illust-skills

イラストやドット絵を扱う、AI エージェント向けのスキル集です。

| スキル | できること |
|---|---|
| [illust2blender](skills/illust2blender/SKILL.md) | イラスト1枚から Blender の3Dモデル(`.blend` / `.glb`)を作り、合格値とレビューで判定する |
| [fix-pixel-art](skills/fix-pixel-art/SKILL.md) | AI が作った崩れたドット絵を、1マス1色・1マス1px の PNG に直す |
| [pixel2voxel](skills/pixel2voxel/SKILL.md) | ドット絵から、1マス=1ブロックの立体(`.blend` / `.glb`)を作る |

3つとも、スクリプトが測って合否を出し、ずれた所を数値で補正して測り直します。AI の目分量に頼るのは、測れないこと(何に見えるか、後ろ姿が自然か)だけです。

## 入れ方

リポジトリを1つ置き、各ツールのスキル置き場所からリンクします。

```bash
git clone https://github.com/ozekimasaki/illust-skills.git
cd illust-skills
./update.sh --link
```

Claude Code(`~/.claude/skills`)、Qoder(`~/.qoder/skills`)、Codex(`~/.codex/skills`)、Antigravity CLI(`~/.gemini/config/skills`)のうち、フォルダがあるものにつなぎます。リンクなので、`git pull` すればそのまま新しくなります。コピーで使うなら `skills/` の中のフォルダを置き場所へ写してください。

リポジトリ全体は、3つのスキルが入った Claude のプラグイン(`illust-skills`)としても使えます。

## 必要なもの

| スキル | 環境 |
|---|---|
| illust2blender | Python 3.13、`pip install "bpy==5.3.*" numpy scipy scikit-image pillow` |
| pixel2voxel | Python 3.13、`pip install "bpy==5.3.*" numpy scipy pillow` |
| fix-pixel-art | Python 3、`pip install numpy "pillow>=10.1"` |

## 使い方

画像を添えて「このイラストを3Dにして」「このドット絵を直して」「このドット絵を立体にして」と頼みます。スクリプトだけでも動きます。

```bash
python3 skills/fix-pixel-art/scripts/dotfix.py input.png --out out/v1
python3 skills/pixel2voxel/scripts/voxel.py out/v1/sprite.png --out out/v2
```

## 動作確認

```bash
python3 skills/fix-pixel-art/scripts/selftest.py
python3 skills/pixel2voxel/scripts/selftest.py
```

[uv](https://docs.astral.sh/uv/) があれば、`./update.sh --check` で3つまとめて確かめられます。illust2blender だけの確認手順は、[SKILL.md の「0. 準備」](skills/illust2blender/SKILL.md)にあります。

## 直したものを公開する(管理者向け)

```bash
./update.sh "何を直したか"
```

テストと個人情報の検査に通ったときだけ、版を上げてプッシュし、リンクを張り直します。

## 参考にしたもの

illust2blender は、[image2blender](https://github.com/tyohnn/image2blender) と [img2threejs](https://github.com/img2threejs/img2threejs)(ともに Apache-2.0)の進め方を参考にしています。コードは独自に書いたものです。

## ライセンス

[MIT](LICENSE)
