# Linear Algebra Basics

## Matrices
### Types
- Square matrix: m = n
- Identity matrix: I (diagonal = 1, rest = 0)
- Diagonal matrix: non-zero only on diagonal
- Symmetric: A = Aᵀ
- Skew-symmetric: A = -Aᵀ
- Orthogonal: AAᵀ = I

### Operations
- (A + B)ᵀ = Aᵀ + Bᵀ
- (AB)ᵀ = BᵀAᵀ
- (kA)ᵀ = kAᵀ
- A(B + C) = AB + AC

### Matrix Multiplication
(AB)ᵢⱼ = Σ aᵢₖ × bₖⱼ
Note: AB ≠ BA in general (non-commutative)
(AB)C = A(BC) (associative)

## Determinants
### 2×2 Matrix
det([a b; c d]) = ad - bc

### 3×3 Matrix (Cofactor Expansion)
det(A) = a₁₁(a₂₂a₃₃ - a₂₃a₃₂) - a₁₂(a₂₁a₃₃ - a₂₃a₃₁) + a₁₃(a₂₁a₃₂ - a₂₂a₃₁)

### Properties
- det(AB) = det(A) × det(B)
- det(Aᵀ) = det(A)
- det(kA) = kⁿ × det(A) for n×n matrix
- If a row/column is all zeros → det = 0
- Swapping two rows → det changes sign
- det(A⁻¹) = 1/det(A)

## Inverse of a Matrix
A⁻¹ = adj(A) / det(A), exists iff det(A) ≠ 0

### 2×2 Inverse
[a b; c d]⁻¹ = (1/(ad-bc)) × [d -b; -c a]

## Systems of Linear Equations
### Cramer's Rule
For AX = B (n equations, n unknowns):
xᵢ = det(Aᵢ) / det(A)
where Aᵢ is A with column i replaced by B.

### Consistency
- det(A) ≠ 0: unique solution
- det(A) = 0 and adj(A)×B = 0: infinitely many solutions
- det(A) = 0 and adj(A)×B ≠ 0: no solution

## Eigenvalues & Eigenvectors
- det(A - λI) = 0 → characteristic equation → eigenvalues λ
- (A - λI)v = 0 → eigenvectors v
- Sum of eigenvalues = trace(A)
- Product of eigenvalues = det(A)

## Rank
- Rank(A) = number of non-zero rows in row echelon form
- Rank(A) ≤ min(m, n)
