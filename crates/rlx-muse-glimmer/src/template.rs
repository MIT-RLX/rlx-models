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

//! The chat template of a release: Jinja as transformers runs it, with objects in the order they
//! were written and JSON as Python prints it.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use minijinja::value::{Enumerator, Kwargs, Object};
use minijinja::{Environment, Error, ErrorKind, State, Value};
use rlx_core::ordered_json::Json;

const NAME: &str = "chat";

/// A JSON object with the methods of a Python dict.
#[derive(Debug)]
struct Dict(Vec<(String, Json)>);

fn value(json: &Json) -> Value {
    match json {
        Json::Null => Value::from(()),
        Json::Bool(b) => Value::from(*b),
        Json::Int(i) => Value::from(*i),
        Json::UInt(i) => Value::from(*i),
        Json::Float(x) => Value::from(*x),
        Json::Str(s) => Value::from(s.as_str()),
        Json::Array(items) => items.iter().map(value).collect(),
        Json::Object(fields) => Value::from_object(Dict(fields.clone())),
    }
}

/// The JSON of a value a template made.
fn json(v: &Value) -> Result<Json, Error> {
    if let Some(dict) = v.downcast_object_ref::<Dict>() {
        return Ok(Json::Object(dict.0.clone()));
    }
    let text = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_string);
    use minijinja::value::ValueKind;
    Ok(match v.kind() {
        ValueKind::Seq => {
            let items: Result<Vec<Json>, Error> = v.try_iter()?.map(|v| json(&v)).collect();
            Json::Array(items?)
        }
        ValueKind::Map => {
            let field = |k: Value| Ok((text(&k), json(&v.get_item(&k)?)?));
            Json::Object(v.try_iter()?.map(field).collect::<Result<_, Error>>()?)
        }
        ValueKind::String => Json::Str(text(v)),
        ValueKind::Bool => Json::Bool(v.is_true()),
        ValueKind::None => Json::Null,
        ValueKind::Number => match i64::try_from(v.clone()) {
            Ok(i) if v.is_integer() => Json::Int(i),
            _ => Json::Float(f64::try_from(v.clone())?),
        },
        kind => return Err(wrong(format!("tojson of {kind}"))),
    })
}

fn wrong(text: String) -> Error {
    Error::new(ErrorKind::InvalidOperation, text)
}

impl Object for Dict {
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let key = key.as_str()?;
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| value(v))
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(
            self.0
                .iter()
                .map(|(k, _)| Value::from(k.as_str()))
                .collect(),
        )
    }

    fn call_method(
        self: &Arc<Self>,
        _: &State<'_, '_>,
        name: &str,
        args: &[Value],
    ) -> Result<Value, Error> {
        match (name, args) {
            ("get", [key]) => Ok(self.get_value(key).unwrap_or(Value::from(()))),
            ("get", [key, other]) => Ok(self.get_value(key).unwrap_or(other.clone())),
            ("items", []) => Ok(self
                .0
                .iter()
                .map(|(k, v)| Value::from(vec![Value::from(k.as_str()), value(v)]))
                .collect()),
            ("keys", []) => Ok(self
                .0
                .iter()
                .map(|(k, _)| Value::from(k.as_str()))
                .collect()),
            ("values", []) => Ok(self.0.iter().map(|(_, v)| value(v)).collect()),
            _ => Err(Error::new(ErrorKind::UnknownMethod, format!("dict.{name}"))),
        }
    }
}

/// The methods of Python texts the templates use.
fn text_method(
    _: &State<'_, '_>,
    object: &Value,
    name: &str,
    args: &[Value],
) -> Result<Value, Error> {
    let texts: Option<Vec<&str>> = args.iter().map(Value::as_str).collect();
    match (object.as_str(), name, texts.as_deref()) {
        (Some(s), "split", Some([by])) if !by.is_empty() => Ok(s.split(by).collect()),
        (Some(s), "strip", Some([])) => Ok(s.trim().into()),
        (Some(s), "lower", Some([])) => Ok(s.to_lowercase().into()),
        (Some(s), "upper", Some([])) => Ok(s.to_uppercase().into()),
        (Some(s), "startswith", Some([with])) => Ok(s.starts_with(with).into()),
        (Some(s), "endswith", Some([with])) => Ok(s.ends_with(with).into()),
        (Some(s), "replace", Some([from, to])) => Ok(s.replace(from, to).into()),
        _ => Err(Error::new(
            ErrorKind::UnknownMethod,
            format!("method {name}"),
        )),
    }
}

/// Year, month and day (UTC) `days` after 1970-01-01.
fn civil(days: u64) -> (u64, u64, u64) {
    // Years that start in March, in eras of 400 years.
    let days = days + 719_468;
    let (era, day) = (days / 146_097, days % 146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let date = day - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    (era * 400 + year + u64::from(month <= 2), month, date)
}

fn today(format: &str) -> Result<String, Error> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let now = now.map_err(|e| wrong(e.to_string()))?;
    let (y, m, d) = civil(now.as_secs() / 86_400);
    match format {
        "%Y-%m-%d" => Ok(format!("{y}-{m:02}-{d:02}")),
        _ => Err(wrong(format!("strftime_now({format:?}) is not supported"))),
    }
}

/// transformers marks what the assistant wrote for training, which shows nothing.
fn without_marks(template: &str) -> String {
    let mut out = template.to_string();
    for (mark, tag) in [("generation", "if true"), ("endgeneration", "endif")] {
        for (open, close) in [("{%-", "-%}"), ("{%-", "%}"), ("{%", "-%}"), ("{%", "%}")] {
            let from = format!("{open} {mark} {close}");
            out = out.replace(&from, &format!("{open} {tag} {close}"));
        }
    }
    out
}

pub(crate) struct Template(Environment<'static>);

impl Template {
    pub fn new(text: &str) -> Result<Self> {
        let mut env = Environment::new();
        env.add_function("raise_exception", |text: String| -> Result<Value, Error> {
            Err(wrong(text))
        });
        env.add_function("strftime_now", |format: String| today(&format));
        env.add_filter(
            "tojson",
            |v: Value, options: Kwargs| -> Result<String, Error> {
                let indent: Option<usize> = options.get("indent")?;
                options.assert_all_used()?;
                Ok(json(&v)?.to_python_json(indent))
            },
        );
        env.set_unknown_method_callback(text_method);
        env.add_template_owned(NAME, without_marks(text))
            .map_err(|e| anyhow!("the chat template: {e:#}"))?;
        Ok(Self(env))
    }

    pub fn render(&self, variables: Vec<(String, Json)>) -> Result<String> {
        let template = self.0.get_template(NAME).context("the chat template")?;
        let out = template.render(value(&Json::Object(variables)));
        out.map_err(|e| anyhow!("the chat template: {e:#}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(11_016), (2000, 2, 29));
        assert_eq!(civil(20_454), (2026, 1, 1));
        assert_eq!(civil(20_818), (2026, 12, 31));
        assert!(today("%H").is_err());
    }

    #[test]
    fn json_text() {
        let t = Template::new("{{ x | tojson }}|{{ (x | tojson)[:-1] }}|{{ [x.a, 1.0] | tojson }}");
        let x = Json::parse(r#"{"z": 1, "a": "<é\"", "m": {"b": [true, null, 1.5]}}"#).unwrap();
        let text = r#"{"z": 1, "a": "<é\"", "m": {"b": [true, null, 1.5]}}"#;
        let got = t.unwrap().render(vec![("x".into(), x)]).unwrap();
        let cut = &text[..text.len() - 1];
        assert_eq!(got, format!(r#"{text}|{cut}|["<é\"", 1.0]"#));
        assert!(Template::new("{% if %}").is_err());
        let t = Template::new("{{ raise_exception('no') }}").unwrap();
        assert!(t.render(Vec::new()).unwrap_err().to_string().contains("no"));
    }
}
