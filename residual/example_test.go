package residual_test

import (
	"fmt"

	"github.com/ieee0824/cmatmul/residual"
)

// denseMul is any ordinary product, used when TryExact declines.
func denseMul(c, a, b []float32, m, k, n int) {
	for i := range m {
		for j := range n {
			var s float32
			for t := range k {
				s += a[i*k+t] * b[t*n+j]
			}
			c[i*n+j] = s
		}
	}
}

func ExampleTryExact() {
	// Dense row-major matrices. Only the accepted branch carries an
	// exactness proof.
	const q = 64
	a, b, c := make([]float32, q*q), make([]float32, q*q), make([]float32, q*q)
	for i := range q {
		for t := range q {
			v := float32(1)
			if t <= i {
				v = 3
			}
			a[i*q+t], b[t*q+i] = v, v
		}
	}
	p, ok, err := residual.TryExact(a, b, q, q, q)
	if err != nil {
		panic(err)
	}
	if ok {
		if err := p.Mul(c, make([]uint64, p.ScratchWords())); err != nil {
			panic(err)
		}
		fmt.Println(p.Both(), p.Stats().Products)
	} else {
		denseMul(c, a, b, q, q, q)
	}
	fmt.Println(c[0], c[q*q-1])
	// Output:
	// true 253
	// 72 576
}

func ExampleTryLeft() {
	// A has rows that differ from their predecessor in one position.
	// A positive limit caps the stored residuals; zero applies a density
	// heuristic meant for large matrices.
	a := []float32{
		1, 2, 3,
		1, 2, 4,
		1, 5, 4,
	}
	left, ok, err := residual.TryLeft(a, 3, 3, 8)
	if err != nil {
		panic(err)
	}
	if !ok {
		panic("not compressible")
	}
	c := make([]float32, 3)
	for _, b := range [][]float32{{1, 0, 0}, {0, 1, 1}} {
		if err := left.Mul(c, b, 1); err != nil {
			panic(err)
		}
		fmt.Println(c)
	}
	// Output:
	// [1 1 1]
	// [5 6 9]
}

func ExamplePlan_Rows() {
	// A = [[1,0],[1,2],[1,2]], B = [[3,3,3],[0,5,4]].
	left := []residual.Change{{Vertex: 0, Axis: 0, Delta: 1}, {Vertex: 1, Axis: 1, Delta: 2}}
	right := []residual.Change{{Vertex: 0, Axis: 0, Delta: 3}, {Vertex: 1, Axis: 1, Delta: 5}, {Vertex: 2, Axis: 1, Delta: -1}}
	p, err := residual.FromChanges(3, 2, 3, left, right)
	if err != nil {
		panic(err)
	}
	fmt.Println(p.Exact())
	r := p.Rows()
	fmt.Println(r.LiveRows(), r.BufferLen(), r.ScratchWords())
	_, err = r.Visit(make([]float32, r.BufferLen()), make([]uint64, r.ScratchWords()), func(i int, row []float32) bool {
		fmt.Println(i, row)
		return true
	})
	if err != nil {
		panic(err)
	}
	// Output:
	// true
	// 1 3 0
	// 0 [3 3 3]
	// 1 [3 13 11]
	// 2 [3 13 11]
}
