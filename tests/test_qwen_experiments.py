import pytest
from src.qwen_training import training_row_index


def test_shuffled_epochs_cover_all_rows_and_resume_identically():
    n=41
    indices=[training_row_index(s,n,42,"seeded_shuffle") for s in range(2*n)]
    assert sorted(indices[:n])==list(range(n))
    assert sorted(indices[n:])==list(range(n))
    assert indices[:n]!=indices[n:]
    assert indices[17:]==[training_row_index(s,n,42,"seeded_shuffle") for s in range(17,2*n)]
    assert indices!=[training_row_index(s,n,43,"seeded_shuffle") for s in range(2*n)]
    assert [training_row_index(s,n,42) for s in range(n)]==list(range(n))
    with pytest.raises(ValueError):training_row_index(0,n,42,"unknown")
