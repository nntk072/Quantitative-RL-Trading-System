//! Checkpoint action-identity check, the native counterpart of
//! `learning/rl/agent.py::validate_model_action_schema` for versioned checkpoints.
//!
//! A checkpoint is accepted only when its recorded width, schema version and layout key equal
//! the expected action identity exactly. Width alone never identifies a layout (`6_dir` and
//! `6_sl` share a width). Unversioned checkpoints and every migration are refused explicitly.
//! The Python adapter keeps the one legacy migration (`legacy4_no_exit_v1`); this boundary
//! neither rewrites layouts nor weights, and it never embeds a policy.

use crate::DecisioningError;

/// The action identity a caller expects: schema version, layout key and width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionIdentity<'a> {
    pub version: &'a str,
    pub key: &'a str,
    pub width: usize,
}

/// The action identity recorded with a checkpoint. `None` marks metadata that was never written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointRecord<'a> {
    pub width: usize,
    pub version: Option<&'a str>,
    pub layout_key: Option<&'a str>,
}

/// Accepts a checkpoint whose recorded identity equals `expected`.
///
/// Refusals:
/// - no recorded version: [`DecisioningError::CheckpointRefused`] without legacy opt-in and
///   [`DecisioningError::MigrationRefused`] with it, because the legacy path is a migration;
/// - width, version or layout differing from `expected`: [`DecisioningError::CheckpointRefused`]
///   naming the first disagreeing field, in the reference's check order.
pub fn verify_action_identity(
    record: CheckpointRecord<'_>,
    expected: ActionIdentity<'_>,
    legacy_opt_in: bool,
) -> Result<(), DecisioningError> {
    let Some(version) = record.version else {
        return Err(if legacy_opt_in {
            DecisioningError::MigrationRefused(
                "unversioned checkpoints are migrated only by the Python adapter",
            )
        } else {
            DecisioningError::CheckpointRefused(
                "unversioned action checkpoint needs explicit legacy opt-in",
            )
        });
    };
    if record.width != expected.width {
        return Err(DecisioningError::CheckpointRefused(
            "checkpoint action width disagrees with the expected width",
        ));
    }
    if version != expected.version {
        return Err(DecisioningError::CheckpointRefused(
            "action schema version differs from the expected version",
        ));
    }
    match record.layout_key {
        Some(key) if key == expected.key => Ok(()),
        _ => Err(DecisioningError::CheckpointRefused(
            "action layout differs from the expected layout",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPECTED: ActionIdentity<'static> = ActionIdentity {
        version: "overlay-action-v2",
        key: "6_dir",
        width: 6,
    };

    fn record(
        width: usize,
        version: Option<&'static str>,
        key: Option<&'static str>,
    ) -> CheckpointRecord<'static> {
        CheckpointRecord {
            width,
            version,
            layout_key: key,
        }
    }

    #[test]
    fn an_exact_identity_is_accepted() {
        let ok = record(6, Some("overlay-action-v2"), Some("6_dir"));
        assert_eq!(verify_action_identity(ok, EXPECTED, false), Ok(()));
    }

    #[test]
    fn same_width_different_layout_is_refused_because_width_is_not_identity() {
        let other = record(6, Some("overlay-action-v2"), Some("6_sl"));
        assert!(matches!(
            verify_action_identity(other, EXPECTED, false),
            Err(DecisioningError::CheckpointRefused(reason)) if reason.contains("layout")
        ));
    }

    #[test]
    fn width_and_version_disagreements_are_refused_in_reference_order() {
        let wide = record(7, Some("overlay-action-v2"), Some("6_dir"));
        assert!(matches!(
            verify_action_identity(wide, EXPECTED, false),
            Err(DecisioningError::CheckpointRefused(reason)) if reason.contains("width")
        ));
        let version = record(6, Some("overlay-action-v1"), Some("6_dir"));
        assert!(matches!(
            verify_action_identity(version, EXPECTED, false),
            Err(DecisioningError::CheckpointRefused(reason)) if reason.contains("version")
        ));
        let missing_layout = record(6, Some("overlay-action-v2"), None);
        assert!(matches!(
            verify_action_identity(missing_layout, EXPECTED, false),
            Err(DecisioningError::CheckpointRefused(_))
        ));
    }

    #[test]
    fn unversioned_checkpoints_are_refused_and_legacy_opt_in_is_an_explicit_migration_refusal() {
        let legacy = record(4, None, None);
        assert!(matches!(
            verify_action_identity(legacy, EXPECTED, false),
            Err(DecisioningError::CheckpointRefused(_))
        ));
        assert!(matches!(
            verify_action_identity(legacy, EXPECTED, true),
            Err(DecisioningError::MigrationRefused(_))
        ));
    }
}
