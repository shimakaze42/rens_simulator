# rens_simulator — Noctilux-M 50mm f/0.95 シミュレータ

スマホで撮った1枚の写真から、**Leica Noctilux-M 50mm f/0.95 ASPH を開放で撮ったような描写**を合成する試作です。

- 写真の各画素の距離（深度）を推定し、そこからボケの大きさを計算する
- ボケの形と明るさは、実測値に合わせたレンズモデルで決める

土台は [willthehuman/depth-of-field-studio](https://github.com/willthehuman/depth-of-field-studio)（MIT）です。深度推定は Apple の [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) を使います。

## 再現している描写

数式と根拠は [docs/LENS_MODEL.md](docs/LENS_MODEL.md) にまとめています。

| 描写 | モデル |
|---|---|
| 背景が溶ける | 薄レンズ式の錯乱円。光の量のまま（リニア光で）足し合わせ、エネルギーを保存する。白飛びした点光源は明るさを戻す |
| 前ボケが被写体にかぶさる | 手前のボケが届く範囲の地図を作り、被覆率（α）で上に合成する |
| 中央から同心円状にボケが広がる | 像面湾曲 κh²、非点収差（接線方向への伸び）、口径食 |
| 猫目・レモン形のボケ | 絞りと2つの鏡筒の円の重なり。Noctilux の実測値に当てはめた（RMS 1.9%） |
| 周辺減光 | 実測値 3.5EV（f/0.95）から f/5.6 まで |
| 開放のにじみ・紫のハロー | 球面収差の光の裾 |
| 前ボケは紫、後ボケは緑の縁 | 軸上色収差 |
| ピント部の解像感 | ピントが合った画素だけ細部のコントラストを上げる |

画面右の「Lens character」で、プリセット「Noctilux 50/0.95」と11本のスライダー（溶け、縁、口径食、同心円の流れ、像面湾曲、周辺減光、色収差、にじみ、解像感、露出）を調整できます。

## 動かし方（GPU なしで可）

```bash
python -m venv venv
venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -r requirements-cpu.txt
git clone --depth 1 https://github.com/apple-aiml-research/ml-depth-pro-2.git repo
venv/bin/pip install -e repo
HF_HUB_DISABLE_XET=1 venv/bin/python app.py      # http://127.0.0.1:7860
```

- GPU が無い環境では、Depth Pro 2 の **B** を自動で使います。4コアの CPU で1枚およそ30〜40秒です。
  - `DEPTH_MODEL=depthpro2-s` でより速く、`depthpro2-h` でより精密になります。
- ボケの描画はブラウザの WebGL2 で行います。内蔵 GPU やスマホでも動きます。
- 深度マップを外から渡すこともできます（`/api/analyze` に `depth` として .npy を送る。単位はメートル）。iPhone のポートレート深度を取り込むための入口です。

### コマンドラインで描画する

```bash
node tools/render_cli.js photo.jpg out.jpg --focus 0.5,0.4 --crop 0
```

- `--focus u,v`：ピントを合わせる位置（画面上の相対座標）
- `--preset neutral`：レンズの癖を全部オフにする
- `--set glow=1.5`：スライダーの値を個別に上書きする

### iPhone だけで使う（端末内処理版）

サーバーが無いページ（Hugging Face の Static Space など）として開くと、`static/local.js` が深度推定（Depth Anything V2 Small）と人物の切り抜き（MODNet）をブラウザ内で実行します。写真は外部に送られません。

- 公開先：https://huggingface.co/spaces/Shimakaze42/rens_simulator（非公開）
- Depth Anything は距離を相対値でしか出さないため、被写体の距離を仮定してボケの大きさを決めています（人物がいれば1.4m、いなければ4m）。強さは「Blur strength」で調整します。

### Docker / Hugging Face Spaces

`Dockerfile` は Hugging Face Spaces（Docker SDK、無料の CPU basic）でそのまま動きます。ポートは 7860 です。

## 撮影のすすめ（iPhone 12 Pro）

- **2x（52mm 相当）で撮る**：50mm の画角にほぼ一致するので、切り出しが不要です。
- 夜はナイトモード、または ProRAW で撮ると、暗部と光源の情報が多く残ります。

## 既知の課題

- **髪や手の輪郭の縁取り**：深度マップの境界がずれると、輪郭の外側にシャープな縁が残る。深度とは別に輪郭を推定して、レイヤーに分ける方式で対応予定。
- **点光源のボケ玉の中心**：小さな点が残ることがある。点光源をスプライトで描く方式を検討中。
- **前ボケの合成の限界**：1枚の画像には、前景に隠れた背景の情報が無い。

## ライセンス

- コード：MIT（[LICENSE](LICENSE)）
- Depth Pro 2 の重みとパッケージ：Apple の研究用ライセンスで、**非商用の研究目的のみ**。詳細は [NOTICE.md](NOTICE.md)。
