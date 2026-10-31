import re

from pharmaalign.sources import DATA_SOURCES

URL = re.compile(r"^https?://[^\s]+$")


def test_all_links_are_well_formed():
    for key, s in DATA_SOURCES.items():
        for f in ("download", "page", "mirror", "alt", "account"):
            if f in s:
                assert URL.match(s[f]), (key, f)
        assert s["name"] and s["access"]


def test_env_vars_match_real_data_tests():
    envs = {s["env"] for s in DATA_SOURCES.values() if "env" in s}
    assert {"MEDDRA_DIR", "SNOMED_DIR", "SIDER_FILE"} <= envs
