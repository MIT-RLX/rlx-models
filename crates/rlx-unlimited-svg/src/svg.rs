// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Pull the SVG document out of the generated text.

/// First `<svg …>…</svg>` span: the card's `re.search(r"<svg\b.*?</svg>",
/// raw, re.DOTALL)`. `None` when no element opens, or it never closes (the
/// token budget ran out mid-document).
pub fn extract_svg(text: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(at) = text[from..].find("<svg") {
        let start = from + at;
        let after = text[start + 4..].chars().next();
        // `\b`: the tag name must end here (`<svg>`, `<svg ` — not `<svgfoo`).
        if after.is_none_or(|c| !(c.is_alphanumeric() || c == '_')) {
            let end = text[start..].find("</svg>")?;
            return Some(&text[start..start + end + "</svg>".len()]);
        }
        from = start + 4;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_the_first_complete_document() {
        let raw = "noise <svg width=\"2\"><g><path d=\"M0 0\"/></g></svg> tail </svg>";
        assert_eq!(
            extract_svg(raw),
            Some("<svg width=\"2\"><g><path d=\"M0 0\"/></g></svg>")
        );
    }

    #[test]
    fn needs_a_word_boundary_after_the_tag_name() {
        assert_eq!(
            extract_svg("<svgx></svg><svg>a</svg>"),
            Some("<svg>a</svg>")
        );
        let doc = "<svg\nviewBox=\"0 0 1 1\"></svg>";
        assert_eq!(extract_svg(doc), Some(doc));
    }

    #[test]
    fn unterminated_document_is_none() {
        assert_eq!(extract_svg("<svg><rect/>"), None);
        assert_eq!(extract_svg("no markup"), None);
    }
}
