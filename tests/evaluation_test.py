"""Tests for the CSV export of the Evaluation class."""

from bsm2_python.evaluation import Evaluation


def test_export_keeps_columns_aligned_after_a_shorter_series(tmp_path):
    """A series that has run out of rows must not shift the columns of the series after it."""
    output_file = tmp_path / 'evaluation.csv'
    evaluator = Evaluation(str(output_file))
    evaluator.add_new_data('short', ['a', 'b'], ['m', 's'])
    evaluator.add_new_data('long', ['c'], ['kg'])
    evaluator.update_data('short', [1.0, 2.0], 0.0)
    for day in range(3):
        evaluator.update_data('long', [10.0 + day], float(day))
    evaluator.export_data()

    rows = [line.split(';') for line in output_file.read_text(encoding='utf-8').splitlines()]
    header = rows[0]
    assert all(len(row) == len(header) for row in rows)

    timestamp_col = header.index('timestamp [d]', header.index('long'))
    value_col = header.index('c [kg]')
    assert [row[timestamp_col] for row in rows[1:]] == ['0.0', '1.0', '2.0']
    assert [row[value_col] for row in rows[1:]] == ['10.0', '11.0', '12.0']
    # the finished series leaves its own columns empty
    assert rows[2][: header.index('long')] == [''] * header.index('long')
