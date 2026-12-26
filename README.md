# cmatmul

行列を圧縮したまま、展開せずに掛け算する Go ライブラリです。圧縮は可逆です。整数の積は全要素が正確です。FP32 の `residual.TryExact` は、結果が正確だと証明できたときだけ圧縮します。

研究用リポジトリ [ieee0824/fmatrix](https://github.com/ieee0824/fmatrix) で実験し、汎用 CPU で効果を確かめた方式だけをここに移しています。移す基準と、それぞれの根拠になった結果は [docs/PROMOTION.md](docs/PROMOTION.md) にあります。

```sh
go get github.com/ieee0824/cmatmul
```

Go 1.22 以降で動きます。外部への依存は `golang.org/x/sys` だけです。

## どれを使うか

| 入力の特徴 | パッケージ | Apple M2・1スレッドでの実測 | 向かない場合 |
|---|---|---|---|
| FP32 で、隣り合う行（A）や列（B）が少しずつしか違わない | [`residual`](residual) | 段差のある 4,096 角で、準備後の積が SGEMM の約 50〜58 倍 | 乱数や画像など（自動で圧縮を見送る）、64 角以下 |
| 整数で、縦と横の差（混合差分）がほとんど 0 になる | [`corner`](corner) | 4,096 角で DGEMM の 10.9 倍（圧縮込みで 6.1 倍） | 512 角未満、乱数 |
| 1・2・4・8 ビットの符号付き整数を、少ない列数で掛ける | [`lowbit`](lowbit) | 4 ビット×8 ビットのベクトル積が、16倍して積和する方式の 1.2〜1.3 倍。タイル版は2列で SGEMM の 22 倍 | 32 列以上（BLAS の方が速い） |

**BLAS の代わりにはなりません。** どの方式も、その方式が狙う構造を持つ入力でだけ速くなります。

## 使用例

```go
import "github.com/ieee0824/cmatmul/residual"

// 圧縮できれば正確だと証明したうえで掛ける。できなければ通常の密な積を使う。
p, ok, err := residual.TryExact(a, b, m, k, n)
if err != nil {
	return err // 寸法とスライスの長さが合わない
}
if ok {
	err = p.Mul(c, make([]uint64, p.ScratchWords()))
} else {
	denseMul(c, a, b, m, k, n)
}
```

```go
import "github.com/ieee0824/cmatmul/lowbit"

left, err := lowbit.PackLeft(weights, m, k, 4) // 4 ビットの符号付き整数
if err != nil { /* ... */ }
out := make([]int32, m)
err = left.MulVec(out, x) // x は長さ k の int8 ベクトル
```

各パッケージの `example_test.go` に、動く使用例があります。

## 対応環境

- **arm64:** SDOT（FEAT_DotProd）と SMMLA（FEAT_I8MM）があれば、アセンブリのカーネルを使います。CPU の判定は、macOS では sysctl、それ以外では `golang.org/x/sys/cpu` で行います。
- **それ以外のアーキテクチャ（amd64 など）:** Go だけで書いた版が動き、同じ結果を返します。`-tags purego` を付けると、arm64 でもこの版になります。

## テスト

```sh
go test ./...
go test -tags purego ./...
```

## ベンチマーク

```sh
GOMAXPROCS=1 go test -run '^$' -bench . -count 5 ./...
```

- **比較の相手:** Go で素直に書いた密な積のループです。BLAS ではありません。cmatmul は外部に依存しないためです。
  - Go のループは BLAS よりずっと遅いので、ここでの倍率は上の表（fmatrix で Accelerate と比べたもの）よりかなり大きくなります。
  - 採用するかどうかは、上の表の倍率で判断してください。
- **入力:** fmatrix と同じ式で作ります。
  - `residual`: 段差のある行列
  - `corner`: `odd` 入力
  - `lowbit`: 一様な4ビットと8ビットの値
  - どのパッケージでも、効かない入力も測ります。
- **検算:** 計時の前に、圧縮した積の全要素が密なループの答えと一致するかを確かめます。

Apple M2・Go 1.27.5・1スレッドで、5回の中央値です。

| パッケージ | 条件 | 密なループ | cmatmul | 倍率 |
|---|---|---:|---:|---:|
| `residual` | 段差 1,024 角、準備後の `Product.Mul` | 350 ms | 0.119 ms | 約 2,900 |
| `residual` | 同じ入力で、`TryExact` から積まで | 350 ms | 0.359 ms | 約 970 |
| `residual` | 乱数 256 角で `TryExact` が見送るまで | — | 31 ns | — |
| `corner` | `odd` 1,024 角、準備後の `Plan.Mul` | 464 ms | 2.65 ms | 約 175 |
| `corner` | 乱数 256 角、準備後の `Plan.Mul` | 6.9 ms | 16.4 ms | **0.42（遅い）** |
| `lowbit` | 4 ビット 4,096 角 × 8 ビットのベクトル | 5.35 ms | 0.126 ms | 約 42 |
| `lowbit` | 4 ビット 1,024 角 × 8 ビット 8 列、タイル版 | 2.81 ms | 0.045 ms | 約 62 |

`residual` は、乱数の入力をごく小さな標本で見送ります。そのため、見送るときの費用はほぼかかりません。

## ライセンス

MIT
