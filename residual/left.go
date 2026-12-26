package residual

// Left retains only the compressed rows of A. It supports new dense
// right operands with any positive number of columns.
type Left struct {
	m, k int
	data side
}

// Left returns a read-only view. Keeping this value alive does not
// retain the right factor, including if the original B is discarded.
func (p *Plan) Left() Left { return Left{p.m, p.k, p.left} }

// TryLeft compresses the m by k row-major matrix a by storing each row
// as its exact difference from a parent row. A positive limit bounds the
// number of stored residuals. Zero tries a small rejection sample and
// requires at most one nonzero per eight input values.
//
// It returns ok=false, with a nil error, when a is not sparse enough in
// this representation; the caller then uses a dense product. It returns
// [ErrShape] if the dimensions do not match len(a) and [ErrOptions] if
// limit is negative. The input can be reused after TryLeft returns.
func TryLeft(a []float32, m, k int, limit int64) (Left, bool, error) {
	if !size(m, k) || len(a) != m*k {
		return Left{}, false, ErrShape
	}
	if limit < 0 {
		return Left{}, false, ErrOptions
	}
	if limit == 0 {
		if denseSample(a, m, k, false) {
			return Left{}, false, nil
		}
		limit = int64(len(a)) / 8
	}
	s, ok := scan(a, m, k, false, limit)
	if !ok {
		return Left{}, false, nil
	}
	return Left{m, k, s}, true, nil
}

// Bytes returns the encoded payload length, excluding capacity slack.
func (l Left) Bytes() int64 { return l.data.bytes() }

// RetainedBytes includes unused array capacities.
func (l Left) RetainedBytes() int64 { return l.data.retainedBytes() }

// Nonzeros returns the number of scalar residuals.
func (l Left) Nonzeros() int { return len(l.data.value) }

// Mul overwrites c (m by n, row-major) with A times the dense k by n
// row-major matrix b. c must not overlap b. No allocation or dense copy
// of A is required. Single-change rows combine scaling and restoration.
// It returns [ErrShape], before writing c, if the slice lengths do not
// match the dimensions.
func (l Left) Mul(c, b []float32, n int) error {
	if l.m == 0 || !size(l.m, n) || !size(l.k, n) || len(c) != l.m*n || len(b) != l.k*n {
		return ErrShape
	}
	l.multiply(c, b, n, true)
	return nil
}

func (l Left) multiply(c, b []float32, n int, small bool) {
	if !size(l.m, n) || !size(l.k, n) || len(c) != l.m*n || len(b) != l.k*n {
		panic(ErrShape)
	}
	s := &l.data
	if n == 1 && small && s.order == nil {
		l.scalar(c, b)
		return
	}
	if n == 1 {
		for pos := 0; pos < l.m; pos++ {
			i := s.vertex(pos)
			var v float32
			for j := s.offset[i]; j < s.offset[i+1]; j++ {
				v += float32(s.value[j] * b[s.index[j]])
			}
			if link := s.parent[i]; link > 0 {
				v += c[link-1]
			} else if link < 0 {
				v -= c[-link-1]
			}
			c[i] = v
		}
		return
	}
	if n <= 4 && small {
		l.narrow(c, b, n)
		return
	}
	for pos := 0; pos < l.m; pos++ {
		i := s.vertex(pos)
		row := c[i*n : (i+1)*n]
		start, end, link := s.offset[i], s.offset[i+1], s.parent[i]
		if start == end {
			fill(row, parentRow(c, n, link), 0, n, 0, link < 0)
			continue
		}
		if end == start+1 && link > 0 {
			t, x := int(s.index[start]), s.value[start]
			update(row, parentRow(c, n, link), b[t*n:(t+1)*n], x)
			continue
		}
		clear(row)
		for a := start; a < end; a++ {
			t, x := int(s.index[a]), s.value[a]
			update(row, row, b[t*n:(t+1)*n], x)
		}
		restoreRow(c, i, n, link)
	}
}
