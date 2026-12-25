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

//! Text normalization against the package the reference uses.

use std::cell::Cell;
use std::time::{Duration, Instant};

use rlx_zonos3::textnorm::{collapse_line_breaks, english};

fn markup() -> Vec<String> {
    [
        "laugh", "breath", "sigh", "cough", "panting", "shouting", "crying",
    ]
    .map(str::to_string)
    .into()
}

/// The original's own test inputs, and what it makes of them.
const CASES: &[(&str, &str)] = &[
    (
        "It costs $5.\nNext day.",
        "It costs five dollars. Next day.",
    ),
    ("We are open 24/7.", "We are open twenty four seven."),
    (
        "So I said <laugh/> no way, $5.",
        "So I said <laugh/> no way, five dollars.",
    ),
    (
        "<shouting>Get out!</shouting> It costs $5 <sigh/> today.",
        "<shouting>Get out!</shouting> It costs five dollars <sigh/> today.",
    ),
    (
        "Call me at 123 Main Street, please.",
        "Call me at one twenty three Main Street, please.",
    ),
    ("Dr. Smith's 2nd visit", "doctor Smith's second visit"),
    ("-5 degrees", "minus five degrees"),
    ("5-10 km", "five to ten kilometers"),
    ("10:30 - 11:45", "ten thirty to eleven forty five"),
    ("2 3/4 inches", "two and three quarters inches"),
    ("$3.5M", "three point five million dollars"),
    ("www.example.com", "WWW dot example dot com"),
    (
        "555-123-4567",
        "five five five, one two three, four five six seven",
    ),
    ("Jan. 5th, 2021", "january fifth, twenty twenty one"),
    ("'90s", "nineties"),
    ("Henry VIII", "Henry the eighth"),
    ("No. 5", "number five"),
    (
        "2788 San Tomas Expy, Santa Clara, CA 95051",
        "twenty seven eighty eight San Tomas Expressway, Santa Clara, California nine five zero five one",
    ),
    ("2006-08-05", "august fifth two thousand six"),
    ("16 July 1943", "the sixteenth of july nineteen forty three"),
    (
        "We have seen YoY growth in 2Q22",
        "We have seen YoY growth in the second quarter of twenty two",
    ),
    ("5.4, or 5.5", "five point four, or five point five"),
    ("2 1/2", "two and a half"),
    ("1-2=5", "one minus two equals five"),
    ("2°C", "two degrees Celsius"),
    ("¥30 billion", "thirty billion yen"),
    (
        "124,444,234,854,823,834,553",
        "one hundred twenty four quintillion four hundred forty four quadrillion two hundred thirty four trillion eight hundred fifty four billion eight hundred twenty three million eight hundred thirty four thousand five hundred and fifty three",
    ),
    ("In 1990, he left.", "In nineteen ninety, he left."),
    ("$50.00-$100.00", "fifty dollars to one hundred dollars"),
    (
        "785,537,361,209,650",
        "seven hundred eighty five trillion five hundred thirty seven billion three hundred sixty one million two hundred nine thousand six hundred and fifty",
    ),
    (
        "6661816.9 sextillion",
        "six million six hundred sixty one thousand eight hundred and sixteen point nine sextillion",
    ),
    (
        "141,698.245534 decillion",
        "one hundred forty one thousand six hundred and ninety eight point two four five five three four decillion",
    ),
    (
        "shp 9,862,632 million",
        "shp nine thousand eight hundred and sixty two, six hundred thirty two million",
    ),
    (
        "441,160 Missouri/cir",
        "four hundred forty one thousand one hundred and sixty missouri slash cir",
    ),
    (
        "320,042Washington",
        "three hundred and twenty,zero four two Washington",
    ),
    (
        "IP address is 117.671.3587",
        "IP address is one one seven, six seven one, three five eight seven",
    ),
    (
        "(713) 911-0885",
        "seven one three, nine one one, zero eight eight five",
    ),
    (
        "ssn is 3260 3520 3605 7387",
        "ssn is three thousand two hundred and sixty three thousand five hundred and twenty three thousand six hundred and five seven thousand three hundred and eighty seven",
    ),
    (
        "hit me up at 0.396.376.294",
        "hit me up at zero dot three nine six dot three seven six dot two nine four",
    ),
    ("you?we@we.net", "you question mark we at we dot net"),
    ("https://of.jpg/are", "of dot jpeg slash are"),
    (
        "is 65440.72·_",
        "is sixty five thousand four hundred and forty point seven two· underscore",
    ),
    (
        "to$ 78404 * $to",
        "to dollar seven eight four zero four asterisk dollar to",
    ),
    (
        "they \"you@are.fr\" they",
        "they \"you at are dot FR\" they",
    ),
    ("you\n\n500\n\nbut", "you five hundred but"),
    (
        "\tthey  908,621 New Hampshire  they",
        "they nine hundred eight thousand six hundred and twenty one New Hampshire they",
    ),
    (
        "on\r\nSSN 480-504-3044\r\nthey",
        "on SSN four eight zero, five zero four, three zero four four they",
    ),
    (
        "  from  930295013  is",
        "from nine three zero two nine five zero one three is",
    ),
    ("[jan 1th] and", "[january first] and"),
    ("]it12@they.br]", "]it one two at they dot BR]"),
    (
        "[ssn is (098) 252-6960[",
        "[ssn is zero nine eight, two five two, six nine six zero[",
    ),
    (
        "They this but bf are of you 40jct and from 22:10:14 not that this VII Abbott with is.",
        "They this but BF are of you forty jct and from twenty two hours ten minutes and fourteen seconds not that this VII Abbott with is.",
    ),
    (
        "by ssn is 002.976.3486 it 96/61 they 7:02 P.M in for was -8188 he is we -266 by.",
        "by ssn is zero zero two, nine seven six, three four eight six it ninety six sixty firsts they seven o two PM in for was minus eight thousand one hundred and eighty eight he is we minus two hundred and sixty six by.",
    ),
    (
        "this at for oct 31, 1316 that and not 30th at Vrtis have in -65/6?",
        "this at for october thirty first, thirteen sixteen that and not thirtieth at VRTI's have in -sixty five sixths?",
    ),
    (
        "but have is 3884672 a 4078 8695 6470 0144 not SSN is 8174659385 are -83.34 she the?",
        "but have is three eight eight four six seven two a four thousand and seventy eight eight thousand six hundred and ninety five six thousand four hundred and seventy zero one four four not SSN is eight one seven four six five nine three eight five are minus eighty three point three four she the?",
    ),
    (
        "are but 4:40 et we by he 63rd \n not it 454,456.48 cyp you he?",
        "are but four forty ET we by he sixty third not it four hundred fifty four thousand four hundred and fifty six point four eight cyp you he?",
    ),
    (
        "from and he 82 £ is 49.208099 a have is IV Ronnie \u{e000}kæt\u{e001} of 27th of to?",
        "from and he eighty two pounds is forty nine point two zero eight zero nine nine a have is IV Ronnie \u{e000}kæt\u{e001} of twenty seventh of to?",
    ),
    (
        "She he at ⅗ <shouting> </shouting> she 1,059 from http://www.was.edu.",
        "She he at three fifths <shouting> </shouting> she one thousand and fifty nine from was dot edu.",
    ),
    ("587Pennsylvania", "five hundred eighty seven Pennsylvania"),
    ("and AM&FM but", "and AM and FM but"),
    ("she Capt. with", "she captain with"),
    ("they dsl they", "they DSL they"),
    ("from G. E. but", "from GE but"),
    ("have Isgec but", "have ISGEC but"),
    ("a M.I.A.'s by", "a MIA's by"),
    ("she pwll from", "she PWLL from"),
    ("are szkic for", "are SZKIC for"),
    ("have U.V. they", "have UV they"),
    ("for Z. H. you", "for ZH you"),
    (
        "Thanks, @alex! Your entry is #1 in the #VoiceAI challenge.",
        "Thanks, at alex! Your entry is number one in the VoiceAI challenge.",
    ),
    ("C# and F# minor", "C sharp and F sharp minor"),
    (
        "It was adopted by NATO.The development began.",
        "It was adopted by NATO. The development began.",
    ),
    ("a IV Judd**", "a IV Judd asterisk asterisk"),
    ("**$5** only", "five dollars only"),
    (
        "# Release notes\nWe shipped it.",
        "Release notes. We shipped it.",
    ),
    (
        "5 Ω resistor and 10 kΩ",
        "five ohms resistor and ten kilohms",
    ),
];

#[test]
fn english_is_read_as_the_reference_does() {
    for (text, want) in CASES {
        assert_eq!(english(text, &markup()), *want, "{text}");
    }
}

#[test]
fn line_breaks_become_spaces() {
    for (text, want) in [
        ("one line", "one line"),
        ("two  spaces ", "two  spaces "),
        ("a.\n\nb\tc \r\n d", "a. b c d"),
        ("\n", " "),
        ("a\u{a0}b\u{3000}c", "a b c"),
        ("", ""),
    ] {
        assert_eq!(collapse_line_breaks(text), want);
    }
}

#[test]
fn odd_text_does_no_harm() {
    let words = "9".repeat(400) + " " + &"$1,234.56 ".repeat(20) + &"1/2 ".repeat(20);
    let mut texts = vec![
        words,
        "x".repeat(20_000),
        "\u{e000}".repeat(9) + "\u{e001}<laugh/><",
        "[](((**__~~\u{60}\u{60}\u{60}|#&#xffffffffff;&nope;".to_string(),
        "\u{f0000}\u{fffff}\u{202e}\u{1f3fb}\u{200d}\u{fe0f}\u{20e3}".to_string(),
        "\0\u{1}\u{ffff}".to_string(),
    ];
    // Short strings of what the rules look for.
    let parts = [
        "1",
        "2.5",
        "$",
        "€",
        "%",
        "/",
        "-",
        ":",
        "st",
        "am",
        "km",
        ".",
        ",",
        " ",
        "@",
        "II",
        "e",
        "½",
        "#",
        "+",
        "1990s",
        "°",
        "*",
        "(",
        ")",
        "Dr",
        "&",
        "=",
        "\u{1f600}",
        "10,000",
        "0",
        "'",
    ];
    let mut state = 7u32;
    for _ in 0..3000 {
        let mut text = String::new();
        for _ in 0..7 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            text += parts[(state >> 16) as usize % parts.len()];
        }
        texts.push(text);
    }
    // A grammar's panic is caught and the text kept as typed, so it only shows here.
    thread_local!(static PANICS: Cell<usize> = const { Cell::new(0) });
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        PANICS.set(PANICS.get() + 1);
        report(info);
    }));
    for text in &texts {
        english(text, &markup());
        assert_eq!(PANICS.get(), 0, "{text:?}");
    }
}

/// A list pasted without spaces is one run to every rule.
#[test]
fn a_long_run_without_spaces_takes_little_time() {
    for (part, times) in [
        ("12,7,350,", 300),
        ("1:", 1500),
        ("1,", 3000),
        ("1-", 1500),
        ("1/2-", 700),
        ("a1.", 1000),
        ("$1,", 1000),
        ("1.5;", 700),
        ("(1)", 1000),
    ] {
        let start = Instant::now();
        let out = english(&part.repeat(times), &markup());
        let took = start.elapsed();
        println!("{part:?} x {times}: {took:.2?}, {} bytes", out.len());
        assert!(took < Duration::from_secs(8), "{part:?}: {took:.2?}");
    }
}

/// The pre-pass marks its place with characters a text may have as well.
#[test]
fn a_typed_private_character_does_not_become_markup() {
    for (text, want) in [
        ("a \u{f0000} b <laugh/> c", "a \u{f0000} b <laugh/> c"),
        (
            "<laugh/> \u{f0001} <sigh/> $5",
            "<laugh/> \u{f0001} <sigh/> five dollars",
        ),
    ] {
        assert_eq!(english(text, &markup()), want);
    }
}

/// The output of `zonos3_dump_reference.py text`, for English texts.
#[test]
fn a_larger_set_is_read_as_the_reference_does() {
    let Ok(path) = std::env::var("RLX_ZONOS3_TEXTS") else {
        println!("RLX_ZONOS3_TEXTS is not set: only the built-in texts were compared");
        return;
    };
    let pairs = std::fs::read_to_string(path).expect("the file");
    let pairs: Vec<serde_json::Value> = serde_json::from_str(&pairs).expect("a list");
    let part = |v: &serde_json::Value, key: &str| v[key].as_str().expect("a string").to_string();
    let pairs: Vec<_> = (pairs.iter())
        .map(|v| (part(v, "text"), part(v, "normalized")))
        .collect();
    let wrong: Vec<_> = (pairs.iter())
        .filter(|(text, want)| english(text, &markup()) != *want)
        .collect();
    for (text, want) in wrong.iter().take(20) {
        println!(
            "{text:?}\n  want {want:?}\n  got  {:?}",
            english(text, &markup())
        );
    }
    println!("{} of {} texts differ", wrong.len(), pairs.len());
    assert!(wrong.is_empty());
}
