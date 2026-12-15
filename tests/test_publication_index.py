"""Publication identity survives ring wrap, reuse, reset and separate views."""
import pytest
import torch

from dex_rl.buffers.publication_index import PublicationIndex
from dex_rl.buffers.slot_table import ReplayRules, SlotTable

pytestmark = pytest.mark.replay_buffer


def table_with_publications(n=8, journal=4):
    table = SlotTable(n, 2, ReplayRules(), round_slots=1)
    table.index_publications(PublicationIndex.allocate(n, journal_capacity=journal))
    return table


def publish(table, *slots):
    indices = torch.tensor(slots, dtype=torch.int64).numpy()
    table.claim(indices, 0)
    table.complete(indices)


def test_overflow_finds_cold_survivor_but_not_recycled_incarnations():
    table = table_with_publications(journal=2)
    publish(table, 0)
    for _ in range(5):
        publish(table, 1)
    cursor, slots = table.read_publications(0)
    assert cursor == 6 and slots.tolist() == [0, 1]
    assert table.read_publications(cursor)[1].numel() == 0


def test_journal_discards_old_entry_for_republished_physical_slot():
    table = table_with_publications()
    publish(table, 2)
    publish(table, 3)
    publish(table, 2)
    cursor, slots = table.read_publications(0)
    assert cursor == 3 and slots.tolist() == [3, 2]


def test_large_publication_recovers_prefix_that_did_not_fit_journal():
    table = table_with_publications(journal=2)
    publish(table, 0, 1, 2, 3, 4)
    assert table.read_publications(0)[1].tolist() == [0, 1, 2, 3, 4]


def test_reset_preserves_cursor_and_filters_retired_publications():
    table = table_with_publications()
    publish(table, 0, 1)
    cursor, _ = table.read_publications(0)
    table.reset()
    assert table.read_publications(0)[1].numel() == 0
    publish(table, 1)
    next_cursor, slots = table.read_publications(cursor)
    assert next_cursor > cursor and slots.tolist() == [1]


def test_filling_free_and_leased_states_have_distinct_read_semantics():
    table = table_with_publications()
    publish(table, 0, 1, 2)
    table.claim(torch.tensor([0]).numpy(), 0)
    table.free(torch.tensor([1]).numpy())
    table.acquire(torch.tensor([2]).numpy())
    assert table.read_publications(0)[1].tolist() == [2]
    table.release(torch.tensor([2]).numpy())


@pytest.mark.parametrize("journal", [2, 8])
def test_reader_shard_cursor_advances_over_foreign_publications(journal):
    table = table_with_publications(journal=journal)
    publish(table, 7, 6, 0)
    cursor, slots = table.read_publications(0, within=slice(0, 4))
    assert cursor == 3 and slots.tolist() == [0]
    publish(table, 5)
    next_cursor, slots = table.read_publications(cursor, within=slice(0, 4))
    assert next_cursor == 4 and slots.numel() == 0


def test_independent_index_views_share_publications():
    words = torch.zeros(PublicationIndex.word_count(8, journal_capacity=2), dtype=torch.int64)
    writer = PublicationIndex(words, 8, journal_capacity=2)
    reader = PublicationIndex(words, 8, journal_capacity=2)
    writer.publish(torch.tensor([3, 7, 1]))
    cursor, slots = reader.select_since(0, torch.full((8,), 2))
    assert cursor == 3 and slots.tolist() == [3, 7, 1]


def test_invalid_cursor_does_not_silently_rewind():
    table = table_with_publications()
    with pytest.raises(ValueError, match="storage lifetime"):
        table.read_publications(1)
    with pytest.raises(ValueError, match="storage lifetime"):
        table.read_publications(-1)


def test_no_new_publications_do_not_scan_status_or_sequence():
    index = PublicationIndex.allocate(8)
    # Empty status is intentional: a caught-up reader never indexes capacity.
    assert index.select_since(0, torch.empty(0))[1].numel() == 0
