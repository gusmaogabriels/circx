# Shelved (non-circx) integrator tests live under _archive/ and are excluded from
# the suite — circx is the single supported method. See CIRCX_MIGRATION notes.
collect_ignore_glob = ["_archive/*", "*/_archive/*", "**/_archive/*"]
