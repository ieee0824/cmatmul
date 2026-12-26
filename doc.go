// Package cmatmul is the root of a collection of matrix products that
// run on compressed operands without expanding them. Each subpackage
// targets one kind of structure and returns exact results:
//
//   - [github.com/ieee0824/cmatmul/residual]: float32 matrices whose
//     consecutive rows of A and columns of B differ in few positions.
//   - [github.com/ieee0824/cmatmul/corner]: integer matrices whose mixed
//     differences A[i,j]-A[i-1,j]-A[i,j-1]+A[i-1,j-1] are sparse.
//   - [github.com/ieee0824/cmatmul/lowbit]: signed 1-, 2-, 4- or 8-bit
//     integer matrices multiplied by one to about sixteen columns.
//
// None of these is a general replacement for BLAS. Each one pays off
// only on inputs with the structure it exploits, and the package
// documentation states where it was measured to win and to lose.
//
// The methods were developed and measured in the fmatrix research
// repository and moved here once their results held up; see
// docs/PROMOTION.md.
package cmatmul
