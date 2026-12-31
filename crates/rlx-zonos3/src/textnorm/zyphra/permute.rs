//! `Normalizer._permute`, `generate_permutations`, `_estimate_number_of_permutations_in_nested_dict` and
//! `_split_tokens_to_reduce_number_of_permutations` (`normalize.py`).

use crate::textnorm::zyphra::tag::{Dict, Value};

pub const MAX_PERMUTATIONS_PER_SPLIT: u128 = 729;

/// `_estimate_number_of_permutations_in_nested_dict`.
pub fn estimate(d: &Dict) -> u128 {
    let mut n: u128 = 1;
    for (_, v) in d {
        if let Value::Dict(inner) = v {
            n = n.saturating_mul(estimate(inner));
        }
    }
    n.saturating_mul(factorial(d.len()))
}

fn factorial(n: usize) -> u128 {
    (1..=n as u128).fold(1u128, |a, b| a.saturating_mul(b))
}

/// The unsplittable-token `ValueError` raised outside the per-split `try`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooManyPermutations;

/// `_split_tokens_to_reduce_number_of_permutations` (max 729).
pub fn split<'t, 'a>(tokens: &'t [Dict<'a>]) -> Result<Vec<&'t [Dict<'a>]>, TooManyPermutations> {
    let mut splits = Vec::new();
    let mut prev = 0usize;
    let mut cur: u128 = 1;
    for (i, tok) in tokens.iter().enumerate() {
        let n = estimate(tok);
        if n.saturating_mul(cur) > MAX_PERMUTATIONS_PER_SPLIT {
            splits.push(&tokens[prev..i]);
            prev = i;
            cur = 1;
        }
        if n > MAX_PERMUTATIONS_PER_SPLIT {
            return Err(TooManyPermutations);
        }
        cur = cur.saturating_mul(n);
    }
    splits.push(&tokens[prev..]);
    Ok(splits)
}

/// Whether `_permute` raises for this dict (a `None` value anywhere in it).
pub fn has_none(d: &Dict) -> bool {
    d.iter().any(|(_, v)| match v {
        Value::None => true,
        Value::Dict(inner) => has_none(inner),
        _ => false,
    })
}

/// `itertools.permutations(range(n))` order: lexicographic over index sequences.
fn next_permutation(p: &mut [usize]) -> bool {
    if p.len() < 2 {
        return false;
    }
    let mut i = p.len() - 1;
    while i > 0 && p[i - 1] >= p[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = p.len() - 1;
    while p[j] <= p[i - 1] {
        j -= 1;
    }
    p.swap(i - 1, j);
    p[i..].reverse();
    true
}

/// Every field ordering `_permute(d)` serializes, in its order, as reordered dict trees. Visits until `f` returns
/// `Some`. The caller has checked [`has_none`] (the serialization raises before yielding anything otherwise).
pub fn first_ordering<'a, T>(d: &Dict<'a>, f: &mut dyn FnMut(&Dict<'a>) -> Option<T>) -> Option<T> {
    // The first ordering is `d` itself (identity at every level): visit it without copying. The enumeration below
    // starts with that same ordering (its first visit), so it is skipped there.
    if let Some(r) = f(d) {
        return Some(r);
    }
    let mut first = true;
    let mut rest = |ordering: &Dict<'a>| {
        if std::mem::take(&mut first) {
            return None;
        }
        f(ordering)
    };
    let preserve = d.iter().any(|(k, _)| k == "preserve_order");
    let mut order: Vec<usize> = (0..d.len()).collect();
    let mut current: Dict<'a> = Vec::with_capacity(d.len());
    loop {
        if let Some(r) = product(d, &order, 0, &mut current, &mut rest) {
            return Some(r);
        }
        if preserve || !next_permutation(&mut order) {
            return None;
        }
    }
}

/// Cartesian product over the nested dicts' orderings, earlier fields slowest (`itertools.product(subl, ...)`).
fn product<'a, T>(
    d: &Dict<'a>,
    order: &[usize],
    k: usize,
    current: &mut Dict<'a>,
    f: &mut dyn FnMut(&Dict<'a>) -> Option<T>,
) -> Option<T> {
    if k == order.len() {
        return f(current);
    }
    let (key, value) = &d[order[k]];
    match value {
        Value::Dict(inner) => first_ordering(inner, &mut |inner_ordering: &Dict<'a>| {
            current.push((key.clone(), Value::Dict(inner_ordering.clone())));
            let r = product(d, order, k + 1, current, f);
            current.pop();
            r
        }),
        other => {
            current.push((key.clone(), other.clone()));
            let r = product(d, order, k + 1, current, f);
            current.pop();
            r
        }
    }
}
