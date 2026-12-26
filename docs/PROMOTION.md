# fmatrix から cmatmul へ移す基準

cmatmul は、研究用リポジトリ [ieee0824/fmatrix](https://github.com/ieee0824/fmatrix) で実験し、結果が出た方式だけを置くライブラリです。fmatrix はコピー元として参照するだけで、ここから変更することはありません。

## 基準

次の4つをすべて満たした方式だけを移します。

1. 汎用 CPU で、BLAS などの標準的な実装と比べて実時間を測ってある。Pi や QEMU で数えた命令数だけの結果は対象にしない。
2. 効く入力と効かない入力の両方が記録されている。
3. 出力の全要素が、参照実装との比較で一致している。
4. 移すときに、根拠になった fmatrix の結果とコミットをこの文書に書く。

## 移すときの作業

- パッケージをそのままコピーせず、測った経路と、その経路が必要とする部分だけを残す。対照実験用のビルドタグ（`benchcontrol`・`chainbench`・`armprobe`）付きのコードと、ARMv6（`arm.6`）向けのコードは持ち込まない。
- 対象は arm64 と、Go だけで書いた版（`purego`、amd64 などで動く）。arm64 のアセンブリでは、Go 1.25 以前のアセンブラが読めない命令を `WORD` で機械語に置き換え、元の命令をコメントに残す。
- テストは合成データだけを使う。外部のデータセットは同梱しない。

## 移した方式

コピー元はすべて fmatrix の `e5cb1590a1c8d13acf7c58c011d6ce17ab5b02f3`（2026-12-25）です。

| パッケージ | fmatrix のパス | 最後に変更されたコミット | 根拠になった結果 |
|---|---|---|---|
| `residual` | `residual/` | `7f7102d6db5268627e247b201e792070461c9aef` | [docs/SINGLE.md](https://github.com/ieee0824/fmatrix/blob/e5cb1590a1c8d13acf7c58c011d6ce17ab5b02f3/docs/SINGLE.md) |
| `corner` | `corner/` | `44e66d148eb31f77cd376b2f8928db0bddeba386` | [docs/CORNER_RESULTS.md](https://github.com/ieee0824/fmatrix/blob/e5cb1590a1c8d13acf7c58c011d6ce17ab5b02f3/docs/CORNER_RESULTS.md) |
| `lowbit` | `lowbit/` | `8efebaba8d43cb71500c0e1bfac3953fa797e460` | [docs/LOWBIT_RESULTS.md](https://github.com/ieee0824/fmatrix/blob/e5cb1590a1c8d13acf7c58c011d6ce17ab5b02f3/docs/LOWBIT_RESULTS.md)、[docs/TILE_RESULTS.md](https://github.com/ieee0824/fmatrix/blob/e5cb1590a1c8d13acf7c58c011d6ce17ab5b02f3/docs/TILE_RESULTS.md) |

### residual

Apple M2 の1スレッドで測った結果です。

- **効いた入力:** FP32 の段差のある 4,096 角で、準備後の積が Accelerate SGEMM の 49.7〜58.5 倍、圧縮から初回の積までが 21.8〜26.0 倍。一般の長方形の合成入力でも、準備後の積は 10.9〜13.6 倍。
- **効かなかった入力:**
  - 32 角と 64 角では、準備後も BLAS の方が速い。
  - 独立な乱数・UCI Chess・MNIST では、自動選択（`TryExact`）が圧縮を見送る。
  - 右辺が1列で左辺を一度しか使わない場合は、初回の積が BLAS より遅い。
- **残したもの:** `TryExact`、`TryLeft`、`FromChanges`、`Plan.Mul`、`Plan.Exact`、`Plan.Rows`。
  - 内部で使う `prepare`・`tryPaths` と、別の経路の積（`mulDirect`・`mulRuns`・`mulLeft`）、正確さの証明の中身（`grid`・`productGrid`・`peakGrid`）は非公開にした。
  - `Plan.Mul` は、fmatrix の `MulMerged` にあたる。
- **残さなかったもの:** Baseline・States・Hybrid・RLE・Intervals・Optimize（木の探索）・直列化。

### corner

Apple M2 の1スレッドで、倍精度 BLAS と比べた結果です。

- **効いた入力:** 4,096 角の `odd` 入力で、準備後の積が DGEMM の 10.92 倍、圧縮込みで 6.07 倍。
- **効かなかった入力:**
  - 512 角未満では BLAS の方が速い。
  - 独立な乱数では、時間も保存量も増える。
- **残したもの:** `New`、`Pack`、`Prepare`（組ごとに向きを決める方式）、`PrepareRows` と `Plan.Visit`。
- **残さなかったもの:** Spans・Stars・Points・Positions・Overlaps・Switches・Panels・Streams・ランク推定・Incidence と Window の計数。

### lowbit

Apple M2 の1スレッドで測った結果です。

- **効いた入力:**
  - 4 ビットの左辺に8ビットのベクトルを掛ける積が、16倍して積和する方式の 1.17〜1.31 倍。SGEMV よりもずっと速い。
  - タイル版は 4,096×4,096×2 で SGEMM の 22 倍。
- **効かなかった入力:**
  - 32 列以上では、BLAS の方が速くなる。
  - 32×64 のような小さな行列では、16倍して積和する方式の 0.88 倍。
- **残したもの:** `PackLeft`・`PackRight`・`Left.Mul`・`Left.MulVec`、`PackTileLeft`・`PackTileRight`・`TileLeft.Mul`・`TileLeft.MulFresh`。
- **残さなかったもの:** Scaled・Entropy（rANS）・Indexed・Segmented・Extracted・`lookup`、16倍して積和する対照。
