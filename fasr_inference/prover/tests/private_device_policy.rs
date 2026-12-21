use zkml_proto::v4_route::{LIFTED, OPEN_ONLY_FLAGS, flag_open_only_at, screen_open_only_flags_at};
use zkml_verifier::profile::Profile;

#[test]
fn no_private_device_authorizations_are_distributed() {
    assert!(LIFTED.is_empty());
    assert!(!OPEN_ONLY_FLAGS.is_empty());
    for flag in OPEN_ONLY_FLAGS {
        assert_eq!(flag_open_only_at(flag, true, Profile::Open), Ok(true));
        for profile in Profile::ALL {
            if profile == Profile::Open {
                continue;
            }
            assert_eq!(flag_open_only_at(flag, false, profile), Ok(false));
            let why = screen_open_only_flags_at(profile, |name| name == flag).unwrap_err();
            assert!(why.starts_with(&format!("{flag} refused: ")), "{why}");
        }
    }
}
