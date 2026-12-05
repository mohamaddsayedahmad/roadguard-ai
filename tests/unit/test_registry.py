from roadguard.ingestion.registry import load_sources

REQUIRED_P0 = {"locr", "tariak", "osm_lebanon"}


def test_registry_loads_and_has_p0_sources():
    sources = load_sources()
    assert set(sources) >= REQUIRED_P0
    for s in sources.values():
        assert s.title and s.owner and s.role


def test_every_non_planned_source_has_url_license_and_check_date():
    for s in load_sources().values():
        if s.status != "planned":
            assert s.url, s.key
            assert s.license, s.key
            assert s.verified_on, s.key


def test_only_event_sources_may_feed_accidents_table():
    sources = load_sources()
    assert sources["locr"].is_individual_accident_records
    assert not sources["cas_car_accidents"].is_individual_accident_records
