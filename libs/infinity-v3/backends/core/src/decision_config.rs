//! `decision_config.json` metadata shared by the router, downloads and backends.
use serde_json::Value;
use std::path::Path;

/// Whether the `decision_config.json` at `path` holds OneJev slot metadata.
///
/// OneJev checkpoints may ship a `decision_config.json` whose `format_id` starts
/// with `onejev-` (OneJev 1.6 uses `onejev-slot-v2`). Unlike Perplexity and D3
/// metadata it does not describe a readout head; these checkpoints still decide
/// through option tokens. A missing or unparsable file is not slot metadata.
pub fn onejev_slot_metadata(path: &Path) -> bool {
    std::fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .is_some_and(|config| is_onejev_format(&config))
}

fn is_onejev_format(config: &Value) -> bool {
    config["format_id"]
        .as_str()
        .is_some_and(|id| id.starts_with("onejev-"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_onejev_format_ids_are_slot_metadata() {
        assert!(is_onejev_format(&json!({"format_id":"onejev-slot-v2"})));
        assert!(is_onejev_format(&json!({"format_id":"onejev-slot-v3"})));
        for readout in [
            json!({"format_id":"d3-code-readout-v1"}),
            json!({"format_version":2}),
            json!({"format_id":"OneJev-slot-v2"}),
            json!({"format_id":2}),
            json!({}),
            json!(null),
        ] {
            assert!(!is_onejev_format(&readout), "{readout}");
        }
    }

    #[test]
    fn missing_or_invalid_files_are_not_slot_metadata() {
        let path = std::env::temp_dir().join(format!(
            "decision-config-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        let file = path.join("decision_config.json");
        assert!(!onejev_slot_metadata(&file));
        std::fs::write(&file, b"invalid JSON").unwrap();
        assert!(!onejev_slot_metadata(&file));
        std::fs::write(&file, br#"{"format_id":"d3-code-readout-v1"}"#).unwrap();
        assert!(!onejev_slot_metadata(&file));
        std::fs::write(&file, br#"{"format_id":"onejev-slot-v2"}"#).unwrap();
        assert!(onejev_slot_metadata(&file));
        std::fs::remove_dir_all(path).unwrap();
    }
}
