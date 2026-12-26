package residual_test

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ieee0824/cmatmul/residual"
)

// The benchmarks compare with denseGo, a plain Go loop, not with BLAS. The
// ratios are therefore not the ones in README.md, which were measured
// against Accelerate in fmatrix. Every compressed result is checked against
// denseGo before timing starts.

// step returns the q by q matrices A_it = 1 + 2[t <= i] and B = A^T, the
// stepped input of fmatrix docs/SINGLE.md. Consecutive rows of A, and
// consecutive columns of B, differ in one position. All products are small
// integers, so every method must agree exactly.
func step(q int) (a, b []float32) {
	a, b = make([]float32, q*q), make([]float32, q*q)
	for i := range q {
		for t := range q {
			v := float32(1)
			if t <= i {
				v = 3
			}
			a[i*q+t], b[t*q+i] = v, v
		}
	}
	return a, b
}

// denseGo overwrites c with a times b using the cache-friendly i-t-j loop.
func denseGo(c, a, b []float32, m, k, n int) {
	clear(c)
	for i := range m {
		ci := c[i*n : (i+1)*n]
		for t, av := range a[i*k : (i+1)*k] {
			for j, bv := range b[t*n : (t+1)*n] {
				ci[j] += av * bv
			}
		}
	}
}

// denseVec overwrites c with the m by k matrix a times the vector x, one
// contiguous dot product per row.
func denseVec(c, a, x []float32, m, k int) {
	for i := range m {
		row := a[i*k : (i+1)*k]
		x := x[:len(row)]
		var s float32
		for t, av := range row {
			s += av * x[t]
		}
		c[i] = s
	}
}

func checkEqual(b *testing.B, got, want []float32) {
	b.Helper()
	if !slices.Equal(got, want) {
		b.Fatal("compressed product differs from the dense product")
	}
}

// BenchmarkStep measures the square stepped input:
//   - dense: denseGo.
//   - prepared: Product.Mul on a product that TryExact built beforehand.
//   - first: TryExact from the dense inputs, then Mul, every iteration.
//   - rows: Rows.Visit over every row, without a dense output.
func BenchmarkStep(b *testing.B) {
	for _, q := range []int{64, 256, 1024} {
		a, bm := step(q)
		want, c := make([]float32, q*q), make([]float32, q*q)
		denseGo(want, a, bm, q, q, q)
		p, ok, err := residual.TryExact(a, bm, q, q, q)
		if err != nil || !ok || !p.Both() {
			b.Fatal("TryExact declined the stepped input", q, err)
		}
		scratch := make([]uint64, p.ScratchWords())
		if err := p.Mul(c, scratch); err != nil {
			b.Fatal(err)
		}
		checkEqual(b, c, want)

		b.Run(fmt.Sprintf("q=%d/dense", q), func(b *testing.B) {
			for range b.N {
				denseGo(c, a, bm, q, q, q)
			}
		})
		b.Run(fmt.Sprintf("q=%d/prepared", q), func(b *testing.B) {
			b.ReportMetric(float64(p.RetainedBytes()), "retained-B")
			for range b.N {
				if err := p.Mul(c, scratch); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("q=%d/first", q), func(b *testing.B) {
			for range b.N {
				p, ok, err := residual.TryExact(a, bm, q, q, q)
				if err != nil || !ok {
					b.Fatal("declined", err)
				}
				if err := p.Mul(c, make([]uint64, p.ScratchWords())); err != nil {
					b.Fatal(err)
				}
			}
		})
		rows := p.Plan().Rows()
		buf, marks := make([]float32, rows.BufferLen()), make([]uint64, rows.ScratchWords())
		b.Run(fmt.Sprintf("q=%d/rows", q), func(b *testing.B) {
			var sink float32
			for range b.N {
				if _, err := rows.Visit(buf, marks, func(_ int, row []float32) bool {
					sink += row[0]
					return true
				}); err != nil {
					b.Fatal(err)
				}
			}
			_ = sink
		})
	}
}

// BenchmarkDecline measures the cost of TryExact on independent random
// values, which it declines, next to the dense product the caller then
// runs anyway.
func BenchmarkDecline(b *testing.B) {
	const q = 256
	rng := rand.New(rand.NewPCG(1, 2))
	a, bm, c := make([]float32, q*q), make([]float32, q*q), make([]float32, q*q)
	for i := range a {
		a[i], bm[i] = rng.Float32(), rng.Float32()
	}
	if _, ok, err := residual.TryExact(a, bm, q, q, q); err != nil || ok {
		b.Fatal("expected TryExact to decline random input", err)
	}
	b.Run(fmt.Sprintf("q=%d/dense", q), func(b *testing.B) {
		for range b.N {
			denseGo(c, a, bm, q, q, q)
		}
	})
	b.Run(fmt.Sprintf("q=%d/try", q), func(b *testing.B) {
		for range b.N {
			if _, ok, _ := residual.TryExact(a, bm, q, q, q); ok {
				b.Fatal("accepted")
			}
		}
	})
}

// BenchmarkLeftVector measures a compressed stepped A times a new vector
// each iteration (Left.Mul with n=1), against the dense loop denseVec.
func BenchmarkLeftVector(b *testing.B) {
	for _, q := range []int{1024, 4096} {
		a, _ := step(q)
		l, ok, err := residual.TryLeft(a, q, q, 0)
		if err != nil || !ok {
			b.Fatal("TryLeft declined the stepped input", q, err)
		}
		rng := rand.New(rand.NewPCG(3, 4))
		xs := make([][]float32, 4)
		for i := range xs {
			xs[i] = make([]float32, q)
			for t := range xs[i] {
				xs[i][t] = float32(rng.IntN(16) - 8)
			}
		}
		want, c := make([]float32, q), make([]float32, q)
		for _, x := range xs {
			denseVec(want, a, x, q, q)
			if err := l.Mul(c, x, 1); err != nil {
				b.Fatal(err)
			}
			checkEqual(b, c, want)
		}

		b.Run(fmt.Sprintf("q=%d/dense", q), func(b *testing.B) {
			for i := range b.N {
				denseVec(c, a, xs[i%len(xs)], q, q)
			}
		})
		b.Run(fmt.Sprintf("q=%d/left", q), func(b *testing.B) {
			b.ReportMetric(float64(l.RetainedBytes()), "retained-B")
			for i := range b.N {
				if err := l.Mul(c, xs[i%len(xs)], 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
