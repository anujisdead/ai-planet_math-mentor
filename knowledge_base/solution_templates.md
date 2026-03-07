# Solution Templates for JEE Math Problems

## Template: Solving Quadratic Equations
**Problem type**: ax² + bx + c = 0
**Steps**:
1. Identify coefficients a, b, c
2. Compute discriminant D = b² - 4ac
3. If D ≥ 0: x = (-b ± √D) / (2a)
4. If D < 0: roots are complex: x = (-b ± i√|D|) / (2a)
5. Verify by substituting roots back

## Template: Probability with Bayes' Theorem
**Problem type**: Find P(cause | effect)
**Steps**:
1. Identify events and given probabilities
2. Identify prior probabilities P(Aᵢ)
3. Identify likelihoods P(B|Aᵢ)
4. Compute total probability P(B) = Σ P(B|Aᵢ)P(Aᵢ)
5. Apply Bayes: P(Aᵢ|B) = P(B|Aᵢ)P(Aᵢ) / P(B)

## Template: Finding Maxima/Minima
**Problem type**: Optimize f(x)
**Steps**:
1. Find f'(x)
2. Set f'(x) = 0, solve for critical points
3. Find f''(x) at each critical point
4. f''(x) > 0 → minimum, f''(x) < 0 → maximum
5. Check boundary values if domain is restricted
6. Compare all candidate values to find global max/min

## Template: Evaluating Limits
**Problem type**: lim(x→a) f(x)
**Steps**:
1. Try direct substitution
2. If indeterminate (0/0, ∞/∞):
   a. Try algebraic simplification (factoring, rationalizing)
   b. Try L'Hôpital's rule if applicable
   c. Try standard limit forms
3. Verify the limit makes sense

## Template: System of Linear Equations
**Problem type**: Solve AX = B
**Steps**:
1. Write augmented matrix [A|B]
2. Row reduce to echelon form
3. Check rank conditions for solution existence
4. If unique solution: back-substitute
5. If infinite solutions: express in parametric form

## Template: Binomial Probability
**Problem type**: n trials, probability p, find P(X = k)
**Steps**:
1. Confirm: fixed n, independent trials, constant p
2. P(X = k) = C(n,k) × p^k × (1-p)^(n-k)
3. For P(X ≥ k): use complement = 1 - P(X < k)
4. Mean = np, Variance = np(1-p)

## Template: Matrix Inverse
**Problem type**: Find A⁻¹
**Steps**:
1. Compute det(A)
2. If det(A) = 0 → not invertible, stop
3. For 2×2: use formula directly
4. For 3×3: find cofactor matrix → adjugate → divide by det
5. Verify: A × A⁻¹ = I
