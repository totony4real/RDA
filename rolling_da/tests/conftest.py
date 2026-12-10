from hypothesis import HealthCheck, settings

# Pure functions use the profile's example count; properties that run a Lightning
# trainer or spawn processes scale theirs from it (see ``strategies.examples``).
# Choose a profile with ``pytest --hypothesis-profile thorough``.
settings.register_profile('default', max_examples=100)
settings.register_profile(
    'thorough',
    max_examples=1000,
    suppress_health_check=[HealthCheck.too_slow],
)
