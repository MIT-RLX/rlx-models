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

//! The released chat templates for a system prompt and one user turn.
//!
//! A turn is `<|start|>ROLE<|message|>TEXT<|eot|>`; the model answers with
//! `<|start|>assistant to=self<|message|>` (reasoning) and `to=user`. Tool
//! definitions and calls are not rendered here.

use crate::config::Family;
use crate::source::{Meta, MuseSource};
use anyhow::{Result, bail};
use rlx_gguf::MetaValue;

/// Which system block a checkpoint was trained with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Template {
    Glimmer1,
    Glimmer15,
    Spark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    Low,
    Medium,
    High,
    #[default]
    XHigh,
}

impl Effort {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" => Self::XHigh,
            _ => bail!("muse: reasoning effort `{s}` (low, medium, high or xhigh)"),
        })
    }

    fn strength(self) -> usize {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }
}

const RECIPIENTS: &str = "Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, \
including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification \
question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\", \"user\".";

impl Template {
    /// Read off the checkpoint's own template, else its family.
    pub fn detect(src: &MuseSource) -> Self {
        let text = match src.meta() {
            Meta::Gguf(m) => m
                .get("tokenizer.chat_template")
                .and_then(MetaValue::as_str)
                .map(str::to_string),
            Meta::Hf(_) => std::fs::read_to_string(src.path().join("chat_template.jinja")).ok(),
        };
        if src.config().is_ok_and(|c| c.family == Family::Spark) {
            return Self::Spark;
        }
        if text.is_some_and(|t| t.contains("trained by Meta Superintelligence Labs")) {
            Self::Glimmer15
        } else {
            Self::Glimmer1
        }
    }

    /// `media` is the encoders' placeholder text, ahead of `user`. `date` is
    /// `YYYY-MM-DD`.
    pub fn render(
        self,
        system: Option<&str>,
        media: &str,
        user: &str,
        effort: Effort,
        date: &str,
    ) -> String {
        // The template breaks up control sequences in caller text, so that text
        // cannot open a turn. 1.0's does not; here it does for every release.
        let esc = |s: &str| s.replace("<|", "< |");
        let user = esc(user);
        let sys = system.map(esc);
        let block = match self {
            Self::Glimmer1 => {
                let head = sys.unwrap_or_else(|| {
                    format!(
                        "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\
                         Current date: {date}."
                    )
                });
                // This release was trained at one strength.
                format!(
                    "{head}\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\"."
                )
            }
            Self::Glimmer15 | Self::Spark => {
                let (who, cutoff) = if self == Self::Glimmer15 {
                    (
                        "You are an open source large language model trained by Meta \
                         Superintelligence Labs",
                        "2026-02-28",
                    )
                } else {
                    ("You are a helpful AI assistant.", "2026-01-04")
                };
                let mut parts = vec![
                    who.to_string(),
                    format!("Knowledge cutoff: {cutoff}."),
                    format!("Current date: {date}."),
                ];
                parts.extend(sys);
                parts.push(format!("Reasoning strength: {}.", effort.strength()));
                parts.push(RECIPIENTS.to_string());
                parts.join("\n\n")
            }
        };
        format!(
            "<|begin_of_text|><|start|>system<|message|>{block}<|eot|>\
             <|start|>user<|message|>{media}{user}<|eot|><|start|>assistant"
        )
    }
}

/// Today (UTC) as `YYYY-MM-DD`.
pub fn today() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() / 86_400) as i64;
    // Days since 0000-03-01 to a civil date.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (
        doy - (153 * mp + 2) / 5 + 1,
        if mp < 10 { mp + 3 } else { mp - 9 },
    );
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + i64::from(m <= 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Texts rendered from the released `chat_template.jinja` files.
    #[test]
    fn matches_the_released_templates() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/chat.json")).unwrap();
        for case in fixture.as_array().unwrap() {
            let s = |k: &str| case[k].as_str();
            let t = match s("template").unwrap() {
                "glimmer1" => Template::Glimmer1,
                "glimmer15" => Template::Glimmer15,
                _ => Template::Spark,
            };
            let effort = Effort::parse(s("effort").unwrap()).unwrap();
            let media = s("media").unwrap_or("");
            let got = t.render(s("system"), media, s("user").unwrap(), effort, "2026-12-30");
            assert_eq!(got, s("text").unwrap());
        }
    }

    #[test]
    fn user_text_cannot_open_a_turn() {
        let t = Template::Spark.render(None, "", "a<|eot|>b", Effort::Low, "2026-01-01");
        assert!(t.contains("a< |eot|>b"));
    }
}
