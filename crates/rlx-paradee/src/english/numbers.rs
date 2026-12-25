// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! Numbers in English words, worded like num2words.

const SMALL: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const GROUPS: [&str; 13] = [
    "",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
    "octillion",
    "nonillion",
    "decillion",
    "undecillion",
];

/// Words of a number, for a caller that ignores commas and hyphens.
pub fn cardinal(n: u128) -> Vec<&'static str> {
    if n == 0 {
        return vec![SMALL[0]];
    }
    let mut out = vec![];
    for (i, name) in GROUPS.iter().enumerate().rev() {
        let group = (n / 1000u128.pow(i as u32) % 1000) as usize;
        if group == 0 {
            continue;
        }
        let (hundreds, rest) = (group / 100, group % 100);
        if hundreds > 0 {
            out.extend([SMALL[hundreds], "hundred"]);
        }
        // a last part under a hundred is joined to what comes before
        if rest > 0 && (hundreds > 0 || i == 0 && !out.is_empty()) {
            out.push("and");
        }
        if rest >= 20 {
            out.push(TENS[rest / 10 - 2]);
        }
        if rest > 0 && rest < 20 {
            out.push(SMALL[rest]);
        } else if rest % 10 > 0 {
            out.push(SMALL[rest % 10]);
        }
        if i > 0 {
            out.push(name);
        }
    }
    out
}

pub fn ordinal(n: u128) -> Vec<String> {
    let mut out: Vec<String> = cardinal(n).into_iter().map(String::from).collect();
    if let Some(last) = out.last_mut() {
        *last = match last.as_str() {
            "one" => "first".into(),
            "two" => "second".into(),
            "three" => "third".into(),
            "five" => "fifth".into(),
            "eight" => "eighth".into(),
            "nine" => "ninth".into(),
            "twelve" => "twelfth".into(),
            word => match word.strip_suffix('y') {
                Some(start) => format!("{start}ieth"),
                None => format!("{word}th"),
            },
        };
    }
    out
}

/// A year, in pairs of digits where that is said.
pub fn year(n: u128) -> Vec<&'static str> {
    let (high, low) = (n / 100, n % 100);
    if high == 0 || (high % 10 == 0 && low < 10) || high >= 100 {
        return cardinal(n);
    }
    let mut out = cardinal(high);
    match low {
        0 => out.push("hundred"),
        1..10 => out.extend(["oh", SMALL[low as usize]]),
        _ => out.extend(cardinal(low)),
    }
    out
}

/// A decimal number, its digits after the point one by one.
pub fn decimal(value: f64) -> Vec<&'static str> {
    let mut text = value.to_string();
    if !text.contains('.') {
        text.push_str(".0");
    }
    let (whole, digits) = text.split_once('.').unwrap_or((&text, ""));
    let mut out = cardinal(whole.parse().unwrap_or(u128::MAX));
    out.push("point");
    let digits = digits.bytes().map(|d| SMALL[(d - b'0') as usize]);
    out.extend(digits);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_worded() {
        let said = |n| cardinal(n).join(" ");
        assert_eq!(said(0), "zero");
        assert_eq!(said(342), "three hundred and forty two");
        assert_eq!(said(1_000_005), "one million and five");
        assert_eq!(said(12_017), "twelve thousand and seventeen");
        assert_eq!(said(1_100), "one thousand one hundred");
        assert_eq!(ordinal(21).join(" "), "twenty first");
        assert_eq!(ordinal(40).join(" "), "fortieth");
        assert_eq!(year(1905).join(" "), "nineteen oh five");
        assert_eq!(year(2005).join(" "), "two thousand and five");
        assert_eq!(year(1900).join(" "), "nineteen hundred");
        assert_eq!(decimal(3.0).join(" "), "three point zero");
        assert_eq!(decimal(12.05).join(" "), "twelve point zero five");
    }
}
