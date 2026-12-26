package residual

// ScratchWords returns the minimum number of uint64s needed by Mul.
// A single right path and at most two terms per left row need none.
func (p *Plan) ScratchWords() int {
	if p.stats.ColLinks == p.n-1 && !p.wide {
		return 0
	}
	return p.runWords()
}

// Mul overwrites c (m by n, row-major) with the product. It needs
// ScratchWords uint64s of scratch, whose contents need not be zero.
// Use Exact to check whether the result is certified to be exact.
// It returns [ErrShape], before writing c, if c does not have m*n
// elements or scratch is shorter than ScratchWords.
//
// If the right differences form a single path, Mul visits short lists in
// column order without recording the touched columns in a bitmap. Other
// rows use the usual bitmap.
func (p *Plan) Mul(c []float32, scratch []uint64) error {
	if p == nil || len(c) != p.m*p.n || len(scratch) < p.ScratchWords() {
		return ErrShape
	}
	p.product(c, scratch, true)
	return nil
}

// mergeRow evaluates one left row with 0, 1 or 2 terms. The CSR indices
// in each right list are strictly increasing. A tie must be resolved
// inside EF before adding it to the running prefix.
func (p *Plan) mergeRow(d, base []float32, i int, neg bool) {
	l, r := &p.left, &p.right
	a, end := l.offset[i], l.offset[i+1]
	if a == end {
		fill(d, base, 0, len(d), 0, neg)
		return
	}
	t, x := l.index[a], l.value[a]
	h, stop := r.offset[t], r.offset[t+1]
	start := 0
	var v float32
	if a+1 == end {
		for ; h < stop; h++ {
			j := int(r.index[h])
			if start < j {
				fill(d, base, start, j, v, neg)
			}
			v += float32(x * r.value[h])
			start = j
		}
	} else {
		u, y := l.index[a+1], l.value[a+1]
		g, last := r.offset[u], r.offset[u+1]
		for h < stop || g < last {
			j := uint32(len(d))
			if h < stop {
				j = r.index[h]
			}
			if g < last {
				j = min(j, r.index[g])
			}
			if start < int(j) {
				fill(d, base, start, int(j), v, neg)
			}
			var z float32
			if h < stop && r.index[h] == j {
				z = float32(x * r.value[h])
				h++
			}
			if g < last && r.index[g] == j {
				z += y * r.value[g]
				g++
			}
			v += z
			start = int(j)
		}
	}
	fill(d, base, start, len(d), v, neg)
}
