# Probability Rules & Distributions

## Basic Probability
- P(A) = Number of favorable outcomes / Total outcomes
- 0 ≤ P(A) ≤ 1
- P(A') = 1 - P(A) (complement)

## Addition Rule
- P(A ∪ B) = P(A) + P(B) - P(A ∩ B)
- If mutually exclusive: P(A ∪ B) = P(A) + P(B)

## Multiplication Rule
- P(A ∩ B) = P(A) × P(B|A) = P(B) × P(A|B)
- If independent: P(A ∩ B) = P(A) × P(B)

## Conditional Probability
- P(A|B) = P(A ∩ B) / P(B), where P(B) > 0

## Bayes' Theorem
P(A|B) = P(B|A) × P(A) / P(B)
P(Aᵢ|B) = P(B|Aᵢ)P(Aᵢ) / Σ P(B|Aⱼ)P(Aⱼ)

## Permutations & Combinations
- nPr = n! / (n-r)!
- nCr = n! / (r!(n-r)!)
- nCr = nC(n-r)
- nC0 + nC1 + ... + nCn = 2ⁿ

## Binomial Distribution
- P(X = k) = C(n,k) × p^k × (1-p)^(n-k)
- Mean: μ = np
- Variance: σ² = np(1-p)

## Geometric Distribution
- P(X = k) = (1-p)^(k-1) × p
- Mean: 1/p

## Expected Value
- E(X) = Σ xᵢ × P(xᵢ)
- E(aX + b) = a × E(X) + b
- Var(X) = E(X²) - [E(X)]²

## Independent Events
Events A and B are independent if:
P(A ∩ B) = P(A) × P(B)

## Total Probability
P(B) = Σ P(B|Aᵢ) × P(Aᵢ) (partition of sample space)
