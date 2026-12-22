"""Count and uniqueness checks for the eta-T sweep audit (results/rev6_audit/exclusion_all.csv)."""
import os
import pandas as pd

D = os.path.join(os.path.dirname(__file__), '..', 'results', 'rev6_audit')


def test_run_counts_and_uniqueness():
    d = pd.read_csv(os.path.join(D, 'exclusion_all.csv'))
    assert len(d) == 720
    grid = d[(d.arm == 'adam') & (d.B == 512)]
    assert len(grid) == 648
    assert not grid.duplicated(['cid', 'lr', 'T', 'seed']).any()
    assert grid.groupby(['cid', 'lr', 'T']).size().eq(12).all()
    assert sorted(grid.seed.unique()) == list(range(3000, 3012))


def test_exclusion_rule_reproduction():
    d = pd.read_csv(os.path.join(D, 'exclusion_all.csv'))
    assert ((d.selection_loss > d.threshold) == d.excluded).all()
    hi = d[(d.arm == 'adam') & (d.B == 512) & (d.cid == 'C2') & (d.lr == 0.064) & (d['T'] == 24000)]
    assert hi.excluded.sum() == 9
    assert (hi.excluded == (hi.coverage < 40)).all()
    assert d[d.arm == 'adam'].excluded.sum() == 12
    assert d[d.arm == 'adam_rotH'].excluded.sum() == 10
