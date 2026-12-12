"""Security measures: secret nonce, salted data hashes with a private key, the
data commitment, and verification that trusts only the verifier's own circuits, a pinned
vk and the public SRS."""
import importlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = sorted(ROOT.glob("run_setup_pro*.py"))[0].stem
R = importlib.import_module(RUNNER)
BASH_FILE = next(ROOT.glob("*.sh"))
NEW = ("NONCE", "SALT_KEY", "PINNED_VK", "DATA_COMMITMENT")


def _shared_srs():
    d = ROOT
    while d != d.parent and not (d / "create_zkpenv.sh").is_file():
        d = d.parent
    return d / "micromamba" / "srs"


def test_security_settings_defaults_and_checks():
    c = R.build_config({}, ROOT)
    assert c.nonce == "secret"
    assert c.salt_key == ROOT / "private" / "salt.key"
    assert c.pinned_vk is None and c.data_commitment is None
    c = R.build_config({"NONCE": "seed", "PINNED_VK": "published/pinned_vk.json"}, ROOT)
    assert c.nonce == "seed" and c.pinned_vk == ROOT / "published" / "pinned_vk.json"
    with pytest.raises(R.SettingError):
        R.build_config({"NONCE": "fixed"}, ROOT)
    assert {"commit", "pin"} <= set(R.SINGLE)


def test_new_settings_in_bash_settings_fwd_and_block():
    s = BASH_FILE.read_text()
    for k in NEW:
        assert k in R.DEFAULTS
        assert s.count(k) >= 3, k            # settings block, SETTINGS array, FWD list
        assert f'"${{{k}' in s, k


def test_secret_nonce_is_random_wide_and_exact_in_float32():
    c = R.build_config({}, ROOT)
    a, b = R.make_nonce(c, "run", "ds@v1", "t"), R.make_nonce(c, "run", "ds@v1", "t")
    assert a != b                             # fresh randomness every time
    for x in a + b:
        i = x * 2 ** c.scale
        assert i == int(i) and -2 ** 23 <= i < 2 ** 23
        assert float(np.float32(x)) == x      # ezkl reads inputs as float32
    s = R.build_config({"NONCE": "seed"}, ROOT)
    assert R.make_nonce(s, "run", "ds@v1", "t") == R.make_nonce(s, "run", "ds@v1", "t")
    assert R.make_nonce(s, "run", "ds@v1", "t") != R.make_nonce(s, "run", "ds@v1", "u")


def test_salt_key_is_private_and_salt_deterministic(tmp_path):
    c = R.build_config({"SALT_KEY": str(tmp_path / "private" / "salt.key")}, ROOT)
    with pytest.raises(R.DataError):
        R.salt_key(c)                          # not made unless asked
    k = R.salt_key(c, create=True)
    assert stat.S_IMODE(os.stat(c.salt_key).st_mode) == 0o600
    assert R.salt_key(c) == k                  # made once, then read
    s1 = R.data_salt(k, "ds@v1", "t", "data", 14)
    assert len(s1) == R.SALT_LEN and s1 == R.data_salt(k, "ds@v1", "t", "data", 14)
    assert s1 != R.data_salt(k, "ds@v1", "u", "data", 14)
    assert s1 != R.data_salt(b"x" * 64, "ds@v1", "t", "data", 14)
    for x in s1:
        assert float(np.float32(x)) == x and (x * 2 ** 14).is_integer()


def test_salted_hash_differs_from_plain_hash():
    pytest.importorskip("ezkl")
    data = [0.5, 0.25, 0.0, 0.0]
    salt = R.data_salt(b"k" * 64, "ds@v1", "t", "data", 14)
    assert R.felt_hash(data + salt, 14) != R.felt_hash(data, 14)
    assert R.felt_hash(data, 14) == R.felt_hash(list(data), 14)


def test_srs_must_be_the_public_one(tmp_path):
    fake = tmp_path / "kzg17.srs"
    fake.write_bytes(b"not the public srs")
    with pytest.raises(R.VerifyError):
        R.check_srs(fake, 17, False)
    R.check_srs(fake, 17, True)                # DEV_SRS=yes: accepted (insecure, tests)
    with pytest.raises(R.VerifyError):
        R.check_srs(tmp_path / "missing.srs", 17, False)
    real = _shared_srs() / "kzg17.srs"
    if real.is_file():
        R.check_srs(real, 17, False)


def _fake_circuit(d):
    d.mkdir(parents=True)
    for f in ("settings.json", "network.compiled", "pk.key"):
        (d / f).write_text("x")
    (d / "vk.key").write_bytes(b"vk bytes")
    (d / "manifest.json").write_text(json.dumps({
        "vk_sha256": R.sha256_file(d / "vk.key"), "settings_sha256": "s", "logrows": 17}))


def test_verify_uses_only_the_verifiers_circuits_and_pins(tmp_path):
    mine = tmp_path / "artifacts" / "c0" / "c0_x__aaaa1111"
    _fake_circuit(mine)
    c = R.build_config({"DEV_SRS": "yes"}, ROOT)
    # the run names a folder elsewhere with the same label: the verifier's own is used
    got = R.trusted_circuits(c, {"C0": "/prover/disk/c0/c0_x__aaaa1111"}, {"C0": mine})
    assert got == {"C0": mine}
    with pytest.raises(R.VerifyError):         # another circuit (other settings or code)
        R.trusted_circuits(c, {"C0": "/prover/c0/c0_x__bbbb2222"}, {"C0": mine})
    with pytest.raises(R.VerifyError):         # a circuit these settings do not have
        R.trusted_circuits(c, {"C9": "/prover/c0/c0_x__aaaa1111"}, {"C0": mine})
    pins = tmp_path / "pinned_vk.json"
    pins.write_text(json.dumps({"circuits": {mine.name: {
        "vk_sha256": R.sha256_file(mine / "vk.key")}}}))
    cp = R.build_config({"DEV_SRS": "yes", "PINNED_VK": str(pins)}, ROOT)
    assert R.trusted_circuits(cp, {"C0": str(mine)}, {"C0": mine}) == {"C0": mine}
    pins.write_text(json.dumps({"circuits": {mine.name: {"vk_sha256": "0" * 64}}}))
    with pytest.raises(R.VerifyError):         # vk not the pinned one
        R.trusted_circuits(cp, {"C0": str(mine)}, {"C0": mine})


def test_commitment_links():
    com = {"_file": "c.json", "tests": {"a": {"hashes": {"data": "0x01"}}}}
    assert R.commitment_links(None, "a", ["0x01"], {"data": 0}) == []
    assert all(ok for _, ok in R.commitment_links(com, "a", ["0x01"], {"data": 0}))
    assert not any(ok for _, ok in R.commitment_links(com, "a", ["0x02"], {"data": 0}))
    assert not any(ok for _, ok in R.commitment_links(com, "b", ["0x01"], {"data": 0}))
