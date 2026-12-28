//! One JSON object per move.

use crate::json::parse_json;
use crate::ring::{Action, Kind};

pub fn parse_action_json(line: &str) -> Result<Action, String> {
    let j = parse_json(line.trim())?;
    let typ = j
        .get_str("type")
        .ok_or_else(|| "missing string field 'type'".to_string())?;
    match typ {
        "survey" => {
            let ks = j
                .get_str("kind")
                .ok_or_else(|| "survey missing 'kind'".to_string())?;
            let kind =
                Kind::from_apparent_str(ks).ok_or_else(|| format!("invalid survey kind '{ks}'"))?;
            let start = j
                .get_i64("start")
                .ok_or_else(|| "survey missing 'start'".to_string())?;
            let len = j
                .get_i64("len")
                .ok_or_else(|| "survey missing 'len'".to_string())?;
            if !(1..=10).contains(&start) || !(1..=5).contains(&len) {
                return Err("survey start must be 1..=10 and len 1..=5".into());
            }
            Ok(Action::Survey {
                kind,
                start: start as u8,
                len: len as u8,
            })
        }
        "probe" => {
            let s = j
                .get_i64("sector")
                .ok_or_else(|| "probe missing 'sector'".to_string())?;
            if !(1..=10).contains(&s) {
                return Err("probe sector must be 1..=10".into());
            }
            Ok(Action::Probe { sector: s as u8 })
        }
        "research" => {
            let t = j
                .get_i64("topic")
                .ok_or_else(|| "research missing 'topic'".to_string())?;
            if !(0..=3).contains(&t) {
                return Err("research topic must be 0..=3".into());
            }
            Ok(Action::Research { topic: t as usize })
        }
        "audit" => Ok(Action::Audit),
        "locate" => {
            let s = j
                .get_i64("sector")
                .ok_or_else(|| "locate missing 'sector'".to_string())?;
            let ls = j
                .get_str("left")
                .ok_or_else(|| "locate missing 'left'".to_string())?;
            let rs = j
                .get_str("right")
                .ok_or_else(|| "locate missing 'right'".to_string())?;
            if !(1..=10).contains(&s) {
                return Err("locate sector must be 1..=10".into());
            }
            let left =
                Kind::from_apparent_str(ls).ok_or_else(|| format!("invalid left kind '{ls}'"))?;
            let right =
                Kind::from_apparent_str(rs).ok_or_else(|| format!("invalid right kind '{rs}'"))?;
            Ok(Action::Locate {
                sector: s as u8,
                left,
                right,
            })
        }
        other => Err(format!("unknown action type '{other}'")),
    }
}

pub fn action_json(action: &Action) -> String {
    match action {
        Action::Survey { kind, start, len } => format!(
            "{{\"type\":\"survey\",\"kind\":\"{}\",\"start\":{start},\"len\":{len}}}",
            kind.as_str()
        ),
        Action::Probe { sector } => format!("{{\"type\":\"probe\",\"sector\":{sector}}}"),
        Action::Research { topic } => format!("{{\"type\":\"research\",\"topic\":{topic}}}"),
        Action::Audit => "{\"type\":\"audit\"}".into(),
        Action::Locate {
            sector,
            left,
            right,
        } => format!(
            "{{\"type\":\"locate\",\"sector\":{sector},\"left\":\"{}\",\"right\":\"{}\"}}",
            left.as_str(),
            right.as_str()
        ),
    }
}
