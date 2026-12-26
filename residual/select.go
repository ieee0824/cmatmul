package residual

import "math"

// Product is the result of a successful TryExact call. It stores either
// a pair of compressed inputs, or a compressed left input and an immutable
// view of the original right input.
type Product struct {
	pair *Plan
	left Left
	b    []float32
	n    int
	grid grid
}

// TryExact multiplies the row-major matrices a (m by k) and b (k by n)
// in compressed form when that is possible with a proof that all output
// arithmetic is exact. It is a conservative heuristic; it may decline
// useful inputs. It never estimates elapsed time.
//
// When the inputs are not suitable it returns ok=false with a nil error,
// so the caller can use its usual dense multiplication. It returns
// [ErrShape] if the dimensions do not match the slice lengths.
//
// The caller must keep b unchanged when Both reports false. Neither a
// nor b is retained for a two-sided product. Negative zeros and nonfinite
// values are declined. The proof assumes gradual underflow.
func TryExact(a, b []float32, m, k, n int) (p *Product, ok bool, err error) {
	if !size(m, k) || !size(k, n) || !size(m, n) || len(a) != m*k || len(b) != k*n {
		return nil, false, ErrShape
	}
	p, ok = tryExact(a, b, m, k, n)
	return p, ok, nil
}

func tryExact(a, b []float32, m, k, n int) (*Product, bool) {
	if denseSample(a, m, k, false) || !promising(a, b, m, k, n) {
		return nil, false
	}
	l, ok, _ := TryLeft(a, m, k, int64(len(a))/8) // shapes were checked by TryExact
	if !ok {
		return nil, false
	}
	denseBytes := 4 * (int64(len(a)) + int64(len(b)))
	if n > 1 && !denseSample(b, k, n, true) {
		limit := (int64(len(a))+int64(len(b)))/8 - int64(l.Nonzeros())
		if r, ok := scan(b, k, n, true, limit); ok {
			q := assemble(l.data, r, m, k, n)
			if q.RetainedBytes() < denseBytes && q.Stats().Products <= max(int64(m)*int64(n)/4, int64(m)+int64(k)+int64(n)) {
				g := q.productGrid()
				if !g.Exact() {
					g = q.peakGrid()
				}
				if g.Exact() {
					return &Product{pair: q, n: n, grid: g}, true
				}
			}
		}
	}
	// A dense update pays for all n columns on every nonzero. Require a
	// larger saving in scalar products than on the fully compressed path.
	if int64(l.Nonzeros())*64 > int64(len(a)) || l.RetainedBytes() >= 4*int64(len(a)) {
		return nil, false
	}
	g, ok := l.denseGrid(b, n)
	if !ok {
		return nil, false
	}
	return &Product{left: l, n: n, b: b, grid: g}, true
}

// Probe matching inner coordinates. The target K/(m*n) is a sum
// of per-coordinate products of change rates, not a product of their
// marginal averages. Use separate row and column grids for Gram inputs.
// The deterministic grid can miss localized structure. It is only a
// shortcut for declining a plan; every accepted plan is checked in full.
func promising(a, b []float32, m, k, n int) bool {
	if m < 9 || k < 16 {
		return true
	}
	const samples = 16
	axes := min(32, k)
	var rows [samples]int
	var cols [samples]int
	for r := range samples {
		rows[r] = (1 + int(int64(r)*int64(m-2)/(samples-1))) * k
		cols[r] = 1 + int(int64(2*r+1)*int64(n-1)/(2*samples))
	}
	var left, perOutput float64
	for h := range axes {
		t := int(int64(h) * int64(k-1) / int64(axes-1))
		u := 0
		for _, row := range rows {
			if a[row+t] != a[row-k+t] {
				u++
			}
		}
		ex := float64(u) * float64(m-1) / samples
		if a[t] != 0 {
			ex++
		}
		left += ex
		if left > float64(axes)*float64(m)/8 {
			return false
		}
		if n > 1 && ex > 0 {
			v := 0
			for _, j := range cols {
				if b[t*n+j] != b[t*n+j-1] {
					v++
				}
			}
			fx := float64(v) * float64(n-1) / samples
			if b[t*n] != 0 {
				fx++
			}
			perOutput += ex * fx
		}
	}
	if left*64 <= float64(axes)*float64(m) {
		return true
	}
	return n > 1 && 4*perOutput*float64(k) <= float64(axes)*float64(m)*float64(n)
}

// Both reports whether both inputs were compressed.
func (p *Product) Both() bool { return p.pair != nil }

// Plan returns the immutable two-sided plan for serialization, streaming
// or sharing individual operands. It is nil for a one-sided product.
func (p *Product) Plan() *Plan { return p.pair }

func (p *Product) cert() grid { return p.grid }

// ScratchWords returns the number of uint64s that Mul needs as scratch.
// It is zero for a one-sided product.
func (p *Product) ScratchWords() int {
	if p.Both() {
		return p.pair.ScratchWords()
	}
	return 0
}

// RetainedBytes returns the memory held by the product, including
// unused slice capacity and, for a one-sided product, the retained dense
// right input.
func (p *Product) RetainedBytes() int64 {
	if p.Both() {
		return p.pair.RetainedBytes()
	}
	return p.left.RetainedBytes() + 4*int64(len(p.b))
}

// Stats returns the product's sizes and operation counts.
func (p *Product) Stats() Stats {
	if p.Both() {
		z := p.pair.Stats()
		z.ScratchBytes = 8 * int64(p.pair.ScratchWords())
		return z
	}
	l, n := p.left, p.n
	var links int
	for _, v := range l.data.parent {
		if v != 0 {
			links++
		}
	}
	return Stats{M: l.m, K: l.k, N: n, LeftNNZ: l.Nonzeros(), RightNNZ: len(p.b),
		RowLinks: links, Products: int64(l.Nonzeros()) * int64(n), RestoreAdds: int64(links) * int64(n),
		LeftBytes: l.Bytes(), RightBytes: 4 * int64(len(p.b))}
}

// Mul overwrites c (m by n, row-major) with the product. It requires
// ScratchWords uint64s of scratch. For one-sided products, c must be
// disjoint from the retained dense right input. It returns [ErrShape],
// before writing c, if the slice lengths are wrong.
func (p *Product) Mul(c []float32, scratch []uint64) error {
	if p == nil {
		return ErrShape
	}
	if p.Both() {
		return p.pair.Mul(c, scratch)
	}
	return p.left.Mul(c, p.b, p.n)
}

// When columns are independent, at most one value per row of B
// contributes to a given output. Its maximum magnitude therefore
// suffices. The first test is an inexpensive bound for byte-sized
// integers. The second uses a separate binary grid per inner position.
func (l Left) denseGrid(b []float32, n int) (grid, bool) {
	small := true
	var high float32
	for _, x := range b {
		u := math.Float32bits(x)
		if u&0x7fffffff > math.Float32bits(127) || u != math.Float32bits(float32(int32(x))) {
			small = false
			break
		}
		high = max(high, math.Float32frombits(u&0x7fffffff))
	}
	if small {
		var g grid
		for _, v := range l.data.value {
			g.term(v)
		}
		g.Units = min(uint64(over), g.Units*uint64(high))
		if g.Exact() {
			return g, true
		}
	}
	mass := make([]grid, l.k)
	for i, t := range l.data.index {
		mass[t].term(l.data.value[i])
	}
	var total grid
	for t, x := range mass {
		var y grid
		for _, v := range b[t*n : (t+1)*n] {
			u := math.Float32bits(v)
			if u == 1<<31 || u&0x7fffffff >= 0x7f800000 {
				return grid{}, false
			}
			if x.Units != 0 {
				y.maximum(v)
			}
		}
		total.add(x.Units*y.Units, x.Exponent+y.Exponent)
		if !total.Exact() {
			return grid{}, false
		}
	}
	return total, true
}
