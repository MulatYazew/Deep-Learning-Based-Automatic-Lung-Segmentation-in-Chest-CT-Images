"""Split integrity: the designated partitions, no overlap, all sites, determinism."""

from src import dataset

PIDS = [f"LCTSC-Train-S{s}-{i:03d}" for s in (1, 2, 3) for i in range(1, 13)] + [
    f"LCTSC-Test-S{s}-{i}" for s in (1, 2, 3) for i in (101, 102, 103, 104, 201, 202, 203, 204)
]


def test_split_is_the_designated_one():
    sp = dataset.make_split(PIDS, 20261216)
    chk = dataset.check_split(sp)
    assert chk["overlap"] == 0 and chk["all_sites"]
    assert chk["sizes"] == [36, 24] and chk["val_per_site"] == [8, 8, 8]
    assert all(p.startswith("LCTSC-Train-") for p in sp["train"])
    assert all(p.startswith("LCTSC-Test-") for p in sp["validation"])


def test_split_deterministic():
    assert dataset.make_split(PIDS, 7) == dataset.make_split(PIDS[::-1], 7)


def test_no_hidden_case_in_any_partition():
    sp = dataset.make_split(PIDS + ["LUNG1-001"], 7)
    assert "LUNG1-001" not in sp["train"] + sp["validation"]
