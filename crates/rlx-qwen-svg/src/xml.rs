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

//! Just enough XML for a Qwen-SVG document: elements, attributes with entity
//! references, namespaces (default and prefixed), comments, CDATA,
//! processing instructions. Line ends are normalized and whitespace in
//! attribute values becomes spaces, as in any XML parser, so values read as
//! the DOM's `getAttribute` returns them. An element keeps its `textContent`
//! (a scene's audio document travels as CDATA in a `<metadata>`).
//! `<!DOCTYPE` is refused, as the reference decoder refuses it.

use anyhow::{Result, anyhow, bail};

/// One element. Children are elements only (the DOM's `children`).
#[derive(Debug, Clone)]
pub struct Element {
    /// Resolved namespace URI (empty when none is in scope).
    pub namespace: String,
    /// Name without its prefix.
    pub local_name: String,
    /// Attributes in document order, names as written (prefix kept).
    pub attributes: Vec<(String, String)>,
    pub children: Vec<Element>,
    /// `textContent`: character data and CDATA of this element and its
    /// descendants in document order, entity references resolved.
    pub text: String,
}

impl Element {
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    pub fn is(&self, namespace: &str, local_name: &str) -> bool {
        self.namespace == namespace && self.local_name == local_name
    }

    /// First element (`self` included) whose `id` is `id`.
    pub fn by_id(&self, id: &str) -> Option<&Element> {
        if self.attr("id") == Some(id) {
            return Some(self);
        }
        self.children.iter().find_map(|c| c.by_id(id))
    }

    /// Every descendant (not `self`) with this namespace and local name, in
    /// document order — `getElementsByTagNameNS`.
    pub fn descendants<'a>(
        &'a self,
        namespace: &str,
        local_name: &str,
        out: &mut Vec<&'a Element>,
    ) {
        for child in &self.children {
            if child.is(namespace, local_name) {
                out.push(child);
            }
            child.descendants(namespace, local_name, out);
        }
    }
}

/// Parse a document and return its root element.
pub fn parse(source: &str) -> Result<Element> {
    // Line-end normalization (XML 1.0 §2.11): CRLF and lone CR become LF.
    let normalized;
    let source = if source.contains('\r') {
        normalized = source.replace("\r\n", "\n").replace('\r', "\n");
        normalized.as_str()
    } else {
        source
    };
    let mut p = Parser {
        s: source.as_bytes(),
        src: source,
        pos: 0,
    };
    p.misc()?;
    if p.pos >= p.s.len() || p.s[p.pos] != b'<' {
        bail!("no root element");
    }
    let root = p.element(&[("xml".into(), XML_NS.into())])?;
    p.misc()?;
    if p.pos != p.s.len() {
        bail!("content after the root element");
    }
    Ok(root)
}

const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";

struct Parser<'a> {
    s: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl Parser<'_> {
    fn starts(&self, pat: &str) -> bool {
        self.s[self.pos..].starts_with(pat.as_bytes())
    }

    fn skip_past(&mut self, pat: &str) -> Result<()> {
        let at = self.src[self.pos..]
            .find(pat)
            .ok_or_else(|| anyhow!("unterminated markup (expected {pat:?})"))?;
        self.pos += at + pat.len();
        Ok(())
    }

    fn skip_ws(&mut self) {
        while self.pos < self.s.len() && self.s[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    /// Prolog / epilogue: whitespace, comments, PIs.
    fn misc(&mut self) -> Result<()> {
        loop {
            self.skip_ws();
            if self.starts("<?") {
                self.skip_past("?>")?;
            } else if self.starts("<!--") {
                self.skip_past("-->")?;
            } else if self.starts("<!") {
                bail!("SVG external declarations are unavailable");
            } else {
                return Ok(());
            }
        }
    }

    fn name(&mut self) -> Result<&str> {
        let start = self.pos;
        while self.pos < self.s.len() {
            let c = self.s[self.pos];
            if c.is_ascii_whitespace() || matches!(c, b'/' | b'>' | b'=') {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            bail!("expected a name at byte {start}");
        }
        Ok(&self.src[start..self.pos])
    }

    fn element(&mut self, scope: &[(String, String)]) -> Result<Element> {
        self.pos += 1; // '<'
        let qname = self.name()?.to_string();
        let mut attributes = Vec::new();
        let self_closing = loop {
            self.skip_ws();
            if self.starts("/>") {
                self.pos += 2;
                break true;
            }
            if self.starts(">") {
                self.pos += 1;
                break false;
            }
            let name = self.name()?.to_string();
            self.skip_ws();
            if !self.starts("=") {
                bail!("attribute {name} has no value");
            }
            self.pos += 1;
            self.skip_ws();
            let quote = *self
                .s
                .get(self.pos)
                .ok_or_else(|| anyhow!("unexpected end"))?;
            if quote != b'"' && quote != b'\'' {
                bail!("attribute {name} is not quoted");
            }
            self.pos += 1;
            let start = self.pos;
            while self.pos < self.s.len() && self.s[self.pos] != quote {
                if self.s[self.pos] == b'<' {
                    bail!("'<' in attribute {name}");
                }
                self.pos += 1;
            }
            if self.pos >= self.s.len() {
                bail!("unterminated attribute {name}");
            }
            // Attribute-value normalization (§3.3.3): literal whitespace
            // becomes a space; character references are kept as written.
            let value = unescape(&self.src[start..self.pos].replace(['\t', '\n'], " "))?;
            self.pos += 1;
            if attributes.iter().any(|(n, _)| *n == name) {
                bail!("duplicate attribute {name}");
            }
            attributes.push((name, value));
        };

        // Namespace scope: declarations on this element shadow the parent's.
        let mut inner: Vec<(String, String)> = scope.to_vec();
        for (name, value) in &attributes {
            if name == "xmlns" {
                inner.push((String::new(), value.clone()));
            } else if let Some(prefix) = name.strip_prefix("xmlns:") {
                inner.push((prefix.to_string(), value.clone()));
            }
        }
        let (prefix, local_name) = match qname.split_once(':') {
            Some((p, l)) => (p, l.to_string()),
            None => ("", qname.clone()),
        };
        let namespace = match inner.iter().rev().find(|(p, _)| p == prefix) {
            Some((_, uri)) => uri.clone(),
            None if prefix.is_empty() => String::new(),
            None => bail!("undeclared namespace prefix {prefix}"),
        };

        let mut children = Vec::new();
        let mut text = String::new();
        if !self_closing {
            loop {
                let next = self.src[self.pos..]
                    .find('<')
                    .ok_or_else(|| anyhow!("element {qname} is not closed"))?;
                text.push_str(&unescape(&self.src[self.pos..self.pos + next])?);
                self.pos += next;
                if self.starts("</") {
                    self.pos += 2;
                    let end = self.name()?.to_string();
                    if end != qname {
                        bail!("</{end}> closes <{qname}>");
                    }
                    self.skip_ws();
                    if !self.starts(">") {
                        bail!("malformed end tag </{end}");
                    }
                    self.pos += 1;
                    break;
                } else if self.starts("<!--") {
                    self.skip_past("-->")?;
                } else if self.starts("<![CDATA[") {
                    let body = self.pos + "<![CDATA[".len();
                    self.skip_past("]]>")?;
                    text.push_str(&self.src[body..self.pos - "]]>".len()]);
                } else if self.starts("<?") {
                    self.skip_past("?>")?;
                } else if self.starts("<!") {
                    bail!("SVG external declarations are unavailable");
                } else {
                    let child = self.element(&inner)?;
                    text.push_str(&child.text);
                    children.push(child);
                }
            }
        }
        Ok(Element {
            namespace,
            local_name,
            attributes,
            children,
            text,
        })
    }
}

fn unescape(raw: &str) -> Result<String> {
    if !raw.contains('&') {
        return Ok(raw.to_string());
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let end = rest[at..]
            .find(';')
            .ok_or_else(|| anyhow!("unterminated entity reference"))?;
        let entity = &rest[at + 1..at + end];
        let c = match entity {
            "lt" => '<',
            "gt" => '>',
            "amp" => '&',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let code = if let Some(hex) = entity.strip_prefix("#x") {
                    u32::from_str_radix(hex, 16)
                } else if let Some(dec) = entity.strip_prefix('#') {
                    dec.parse()
                } else {
                    bail!("unknown entity &{entity};");
                };
                code.ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| anyhow!("bad character reference &{entity};"))?
            }
        };
        out.push(c);
        rest = &rest[at + end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespaces_resolve_and_text_is_kept() {
        let doc = r#"<?xml version="1.0"?><!-- c --><svg xmlns="http://www.w3.org/2000/svg" xmlns:a="urn:x">
            <g id="one">text<![CDATA[ <audio> ]]></g><a:b k='1 &amp; &#x32;'/><c xmlns="urn:y"><d/></c></svg>"#;
        let root = parse(doc).unwrap();
        assert!(root.is("http://www.w3.org/2000/svg", "svg"));
        assert_eq!(root.children.len(), 3);
        assert!(root.children[0].children.is_empty());
        assert_eq!(root.children[0].text, "text <audio> ");
        assert!(root.text.contains("text <audio> "));
        assert_eq!(root.by_id("one").unwrap().local_name, "g");
        assert!(root.children[1].is("urn:x", "b"));
        assert_eq!(root.children[1].attr("k"), Some("1 & 2"));
        assert!(root.children[2].children[0].is("urn:y", "d"));
    }

    #[test]
    fn attribute_whitespace_and_line_ends_normalize() {
        let root = parse("<svg a=\"1\r\n2\t3&#10;4\">x\ry<g>z</g></svg>").unwrap();
        assert_eq!(root.attr("a"), Some("1 2 3\n4"));
        assert_eq!(root.text, "x\nyz");
    }

    #[test]
    fn refuses_doctype_and_mismatched_tags() {
        assert!(parse("<!DOCTYPE svg><svg/>").is_err());
        assert!(parse("<svg><g></svg>").is_err());
        assert!(parse("<svg/><svg/>").is_err());
    }
}
