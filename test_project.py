import csv
import math

import pytest

from project import (
    analytical_solution,
    build_mse_table,
    calculate_gradients,
    calculate_mse,
    convert_lny,
    convert_y,
    generate_predictions,
    gradient_descent,
    matrix_inverse,
    matrix_multiply,
    parse_args,
    polynomial_features,
    predict,
    read_csv,
    train,
)


def test_read_csv(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("x,y\n1,2\n-0.5,3.25\n\n")
    assert read_csv(str(path)) == [[1.0, 2.0], [-0.5, 3.25]]


def test_read_csv_errors(tmp_path):
    bad_value = tmp_path / "bad.csv"
    bad_value.write_text("x,y\n1,abc\n")
    with pytest.raises(ValueError):
        read_csv(str(bad_value))

    header_only = tmp_path / "empty.csv"
    header_only.write_text("x,y\n")
    with pytest.raises(ValueError):
        read_csv(str(header_only))

    with pytest.raises(FileNotFoundError):
        read_csv(str(tmp_path / "missing.csv"))


def test_polynomial_features():
    X, y = polynomial_features(3, [[2.0, 10.0], [-1.0, 4.0]])
    assert X == [[1, 2.0, 4.0, 8.0], [1, -1.0, 1.0, -1.0]]
    assert y == [[10.0], [4.0]]


def test_matrix_multiply():
    A = [[1, 2], [3, 4]]
    B = [[5], [6]]
    assert matrix_multiply(A, B) == [[17], [39]]
    assert matrix_multiply(A, [[1, 0], [0, 1]]) == A


def test_matrix_inverse():
    inverse = matrix_inverse([[4, 7], [2, 6]])
    expected = [[0.6, -0.7], [-0.2, 0.4]]
    for row, expected_row in zip(inverse, expected):
        assert row == pytest.approx(expected_row)

    with pytest.raises(ValueError):
        matrix_inverse([[1, 2], [2, 4]])


def test_analytical_solution_recovers_polynomial():
    # y = 1 + 2x - 0.5x^2 is a perfect fit for a degree 2 model.
    data = [[x, 1 + 2 * x - 0.5 * x ** 2] for x in [-3, -1, 0, 1, 2, 4]]
    X, y = polynomial_features(2, data)
    beta = analytical_solution(X, y)
    assert [row[0] for row in beta] == pytest.approx([1.0, 2.0, -0.5])


def test_predict():
    X = [[1, 2], [1, 3]]
    beta = [[1.0], [0.5]]
    assert predict(X, beta) == [[2.0], [2.5]]


def test_calculate_mse():
    assert calculate_mse([[1], [2], [3]], [[1], [2], [3]]) == 0
    assert calculate_mse([[1], [3]], [[2], [5]]) == pytest.approx(2.5)

    with pytest.raises(ValueError):
        calculate_mse([[1]], [[1], [2]])
    with pytest.raises(ValueError):
        calculate_mse([], [])


def test_log_conversion_round_trip():
    y = [[0.5], [1.0], [20.0]]
    round_trip = convert_y(convert_lny(y))
    assert [row[0] for row in round_trip] == pytest.approx([0.5, 1.0, 20.0])
    assert convert_lny([[math.e]])[0][0] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        convert_lny([[1.0], [0.0]])
    with pytest.raises(ValueError):
        convert_lny([[-2.0]])


def test_calculate_gradients():
    X = [[1, 0], [1, 1]]
    y_true = [[1], [3]]
    y_pred = [[0], [0]]
    # 2 * X^T * (y_pred - y_true) = 2 * [[-4], [-3]]
    assert calculate_gradients(X, y_true, y_pred) == [[-8], [-6]]


def test_gradient_descent_step():
    new_weights = gradient_descent([[-8.0], [-6.0]], [[0.0], [0.0]], 0.1)
    assert [row[0] for row in new_weights] == pytest.approx([0.8, 0.6])


def test_train_matches_analytical_solution():
    data = [[x, 1 + 2 * x] for x in [-1.0, -0.5, 0.0, 0.5, 1.0]]
    X, y = polynomial_features(1, data)
    weights, loss_history = train(X, y, [[0.0], [0.0]], learning_rate=0.05,
                                  tolerance=1e-9, max_epochs=5000)
    assert [row[0] for row in weights] == pytest.approx([1.0, 2.0], abs=1e-4)
    assert loss_history[-1] < loss_history[0]


def test_train_respects_epoch_limit():
    data = [[x, 3 * x] for x in [-1.0, 0.0, 1.0]]
    X, y = polynomial_features(1, data)
    _, loss_history = train(X, y, [[0.0], [0.0]], learning_rate=0.001,
                            tolerance=1e-12, max_epochs=10)
    assert len(loss_history) == 11  # initial loss + 10 epochs


def test_build_mse_table_on_exact_data():
    train_data = [[x, 2 + x ** 2] for x in [-3, -2, -1, 0, 1, 2, 3, 4]]
    test_data = [[-2.5, 2 + 2.5 ** 2], [1.5, 2 + 1.5 ** 2]]
    rows = build_mse_table(train_data, test_data, use_log=False)

    assert [row[0] for row in rows] == list(range(1, 9))
    assert rows[0][2] > 1          # a line cannot fit a parabola
    assert rows[1][1] == pytest.approx(0, abs=1e-12)  # degree 2 fits exactly
    assert rows[1][2] == pytest.approx(0, abs=1e-12)


def test_generate_predictions(tmp_path):
    # y = exp(0.5 + 0.2x) is exactly linear on the ln(y) scale.
    train_data = [[x, math.exp(0.5 + 0.2 * x)] for x in [-2, -1, 0, 1, 2, 3]]
    input_file = tmp_path / "predict_x.csv"
    input_file.write_text("id,x\n7,0.5\n8,-1.5\n")
    output_file = tmp_path / "out.csv"

    count = generate_predictions(train_data, str(input_file), str(output_file), degree=2)

    assert count == 2
    with open(output_file, newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["id"] for row in rows] == ["7", "8"]
    assert float(rows[0]["y"]) == pytest.approx(math.exp(0.5 + 0.2 * 0.5))
    assert float(rows[1]["y"]) == pytest.approx(math.exp(0.5 + 0.2 * -1.5))


def test_generate_predictions_bad_input(tmp_path):
    train_data = [[x, math.exp(x / 5)] for x in range(-3, 4)]
    input_file = tmp_path / "wrong.csv"
    input_file.write_text("name,value\na,1\n")
    with pytest.raises(ValueError):
        generate_predictions(train_data, str(input_file), str(tmp_path / "out.csv"), degree=2)


def test_parse_args():
    args = parse_args([])
    assert args.train == "train.csv"
    assert args.normal_degree == 5
    assert args.log_degree == 7
    assert args.skip_gd is False

    args = parse_args(["--train", "a.csv", "--log-degree", "3", "--skip-gd"])
    assert args.train == "a.csv"
    assert args.log_degree == 3
    assert args.skip_gd is True

    with pytest.raises(SystemExit):
        parse_args(["--normal-degree", "20"])
    with pytest.raises(SystemExit):
        parse_args(["--gd-epochs", "0"])
