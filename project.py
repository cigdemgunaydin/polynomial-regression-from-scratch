"""Polynomial regression from scratch: normal vs. logarithmic (ln y) models.

The program fits polynomials of degree 1-8 to training data with the normal
equation (beta = (X^T X)^-1 X^T y), compares them on test data with MSE,
repeats everything on ln(y), checks the result against gradient descent and
finally predicts y for new x values.  All matrix algebra is written by hand;
NumPy is only used to generate evenly spaced points for plots.
"""

import argparse
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")  # draw to files only, so the program also works without a display
import matplotlib.pyplot as plt
import numpy as np
from tabulate import tabulate

DEFAULT_LEARNING_RATE = 0.01
DEFAULT_TOLERANCE = 1e-6
DEFAULT_MAX_EPOCHS = 20000
NORMAL_DEGREE = 5
LOG_DEGREE = 7
MIN_DEGREE = 2
MAX_DEGREE = 8


def main():
    args = parse_args(sys.argv[1:])

    try:
        os.makedirs(args.outdir, exist_ok=True)
        train_data = read_csv(args.train)
        test_data = read_csv(args.test)

        # Step 1: show how the training and test points are distributed.
        plot_data(train_data, test_data, args.outdir)

        # Step 2-3: coefficients and MSE for degrees 1-8 (normal regression).
        print("\n===== NORMAL REGRESSION =====")
        print_beta_table(build_beta_table(train_data, use_log=False), use_log=False)
        print_mse_table(build_mse_table(train_data, test_data, use_log=False), use_log=False)
        plot_mse(build_mse_table(train_data, test_data, use_log=False), args.outdir, use_log=False)

        # Step 4: the same calculations on ln(y).
        print("\n===== LOGARITHMIC REGRESSION =====")
        print_beta_table(build_beta_table(train_data, use_log=True), use_log=True)
        print_mse_table(build_mse_table(train_data, test_data, use_log=True), use_log=True)
        plot_mse(build_mse_table(train_data, test_data, use_log=True), args.outdir, use_log=True)

        # Step 5: residuals of the chosen degree and its two neighbours.
        plot_residuals(train_data, args.normal_degree, args.outdir, use_log=False)
        plot_residuals(train_data, args.log_degree, args.outdir, use_log=True)

        # Step 6: compare both chosen models on [-4, 4].
        plot_predictions(train_data, args.normal_degree, args.log_degree, args.outdir)

        # Step 7: gradient descent against the analytical solution.
        if not args.skip_gd:
            compare_gradient_descent(
                train_data, args.normal_degree, args.outdir, args.gd_epochs, use_log=False
            )
            compare_gradient_descent(
                train_data, args.log_degree, args.outdir, args.gd_epochs, use_log=True
            )

        # Step 8: predict y for the unknown x values with the logarithmic model.
        count = generate_predictions(train_data, args.predict, args.output, args.log_degree)
        print(f"\n{count} predictions saved to {args.output}")
        print(f"Plots saved in {args.outdir}/")
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Compare normal and logarithmic polynomial regression."
    )
    parser.add_argument("--train", default="train.csv", help="training CSV with header x,y")
    parser.add_argument("--test", default="test.csv", help="test CSV with header x,y")
    parser.add_argument("--predict", default="predict_x.csv", help="CSV with header id,x")
    parser.add_argument("--output", default="predictions.csv", help="where predictions are written")
    parser.add_argument("--outdir", default="output", help="folder for the generated plots")
    parser.add_argument("--normal-degree", type=int, default=NORMAL_DEGREE,
                        help=f"degree of the normal model ({MIN_DEGREE}-{MAX_DEGREE})")
    parser.add_argument("--log-degree", type=int, default=LOG_DEGREE,
                        help=f"degree of the ln(y) model ({MIN_DEGREE}-{MAX_DEGREE})")
    parser.add_argument("--gd-epochs", type=int, default=DEFAULT_MAX_EPOCHS,
                        help="maximum gradient descent epochs")
    parser.add_argument("--skip-gd", action="store_true", help="skip the gradient descent step")
    args = parser.parse_args(argv)

    for name in ("normal_degree", "log_degree"):
        if not MIN_DEGREE <= getattr(args, name) <= MAX_DEGREE:
            parser.error(f"--{name.replace('_', '-')} must be between {MIN_DEGREE} and {MAX_DEGREE}")
    if args.gd_epochs < 1:
        parser.error("--gd-epochs must be at least 1")
    return args


def read_csv(path):
    data = []

    # Skip the header line and read every value as a float.
    with open(path, "r", newline="") as file:
        reader = csv.reader(file)
        next(reader, None)
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            try:
                values = [float(value) for value in row]
            except ValueError:
                raise ValueError(f"{path}, line {line_number}: values must be numbers")
            if len(values) < 2:
                raise ValueError(f"{path}, line {line_number}: expected columns x and y")
            data.append(values)

    if not data:
        raise ValueError(f"{path} contains no data rows")
    return data


def read_prediction_inputs(path):
    with open(path, "r", newline="") as file:
        rows = list(csv.DictReader(file))

    try:
        return [(row["id"], float(row["x"])) for row in rows]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path} needs the columns 'id' and 'x' with numeric x values")


def polynomial_features(degree, matrix):
    X = []

    # Split every row into x and y.
    x_values = [row[0] for row in matrix]
    y_true = [[row[1]] for row in matrix]

    # Build the row [1, x, x^2, ..., x^degree] for every x.
    for x in x_values:
        X.append([x ** power for power in range(degree + 1)])

    return X, y_true


def scaled_polynomial_features(degree, matrix, scale):
    X = []
    y_true = [[row[1]] for row in matrix]

    # Dividing x by `scale` keeps high powers small, which gradient descent needs.
    for row in matrix:
        x = row[0] / scale
        X.append([x ** power for power in range(degree + 1)])

    return X, y_true


def convert_lny(y):
    # Natural logarithm of every y value; ln only exists for positive numbers.
    if any(row[0] <= 0 for row in y):
        raise ValueError("logarithmic regression needs every y value to be positive")
    return [[math.log(row[0])] for row in y]


def convert_y(y):
    # Undo ln(y) with exp so predictions are on the original scale again.
    return [[math.exp(row[0])] for row in y]


def matrix_multiply(A, B):
    result = []

    # Columns of B are easier to use as rows.
    B_transpose = [list(row) for row in zip(*B)]

    for row_A in A:
        new_row = []
        for col_B in B_transpose:
            total = 0
            for a, b in zip(row_A, col_B):
                total += a * b
            new_row.append(total)
        result.append(new_row)

    return result


def matrix_inverse(A):
    n = len(A)

    # Put A on the left and the identity matrix on the right.
    M = [list(map(float, row)) + [1.0 if i == j else 0.0 for j in range(n)]
         for i, row in enumerate(A)]

    # Gauss-Jordan elimination turns the left half into the identity matrix.
    for col in range(n):
        # The largest pivot keeps rounding errors small.
        p = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[p][col]) < 1e-12:
            raise ValueError("Matrix is singular and cannot be inverted")
        M[col], M[p] = M[p], M[col]

        # Divide the pivot row by the pivot value.
        piv = M[col][col]
        M[col] = [x / piv for x in M[col]]

        # Clear this column in every other row.
        for r in range(n):
            if r != col:
                f = M[r][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]

    # What remains on the right is the inverse of A.
    return [row[n:] for row in M]


def analytical_solution(X, y_true):
    # Normal equation: beta = (X^T X)^-1 X^T y.
    transpose_x = [list(row) for row in zip(*X)]
    return matrix_multiply(
        matrix_inverse(matrix_multiply(transpose_x, X)),
        matrix_multiply(transpose_x, y_true),
    )


def predict(X, beta):
    return matrix_multiply(X, beta)


def calculate_mse(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("Vector dimensions must match")

    if not y_true:
        raise ValueError("Vectors cannot be empty")

    n = len(y_true)
    return sum((actual[0] - predicted[0]) ** 2 for actual, predicted in zip(y_true, y_pred)) / n


def calculate_lse(y_true, y_pred):
    # Sum of squared errors.
    return sum((actual[0] - predicted[0]) ** 2 for actual, predicted in zip(y_true, y_pred))


def calculate_gradients(X, y_true, y_pred):
    # Gradient of the LSE: 2 * X^T * (y_pred - y_true).
    transpose_x = [list(row) for row in zip(*X)]
    errors = [[predicted[0] - actual[0]] for predicted, actual in zip(y_pred, y_true)]
    gradients = matrix_multiply(transpose_x, errors)
    return [[2 * row[0]] for row in gradients]


def gradient_descent(gradients, weights, learning_rate):
    # Move every coefficient one step against its gradient.
    return [[weight[0] - gradient[0] * learning_rate]
            for weight, gradient in zip(weights, gradients)]


def train(X, y_true, weights, learning_rate=DEFAULT_LEARNING_RATE,
          tolerance=DEFAULT_TOLERANCE, max_epochs=DEFAULT_MAX_EPOCHS):
    y_pred = predict(X, weights)
    epoch = 0
    gradient_norm = float("inf")

    # Remember the loss after every epoch so it can be plotted later.
    loss_history = [calculate_lse(y_true, y_pred)]

    # Stop when the gradient is tiny or the epoch limit is reached.
    while epoch < max_epochs and gradient_norm >= tolerance:
        gradients = calculate_gradients(X, y_true, y_pred)
        gradient_norm = sum(g[0] ** 2 for g in gradients) ** 0.5

        if gradient_norm >= tolerance:
            weights = gradient_descent(gradients, weights, learning_rate)
            y_pred = predict(X, weights)
            loss_history.append(calculate_lse(y_true, y_pred))
            epoch += 1

    return weights, loss_history


def build_beta_table(train_data, use_log=False):
    rows = []

    # One row of coefficients for every polynomial degree from 1 to 8.
    for degree in range(1, MAX_DEGREE + 1):
        X, y_true = polynomial_features(degree, train_data)
        if use_log:
            y_true = convert_lny(y_true)
        beta = analytical_solution(X, y_true)
        rows.append([degree] + [row[0] for row in beta])

    return rows


def build_mse_table(train_data, test_data, use_log=False):
    rows = []

    for degree in range(1, MAX_DEGREE + 1):
        X_train, y_train = polynomial_features(degree, train_data)
        X_test, y_test = polynomial_features(degree, test_data)
        y_target = convert_lny(y_train) if use_log else y_train

        # Coefficients come from the training data only.
        beta = analytical_solution(X_train, y_target)
        y_pred_train = predict(X_train, beta)
        y_pred_test = predict(X_test, beta)

        # The log model is judged on the original y scale.
        if use_log:
            y_pred_train = convert_y(y_pred_train)
            y_pred_test = convert_y(y_pred_test)

        rows.append([
            degree,
            calculate_mse(y_train, y_pred_train),
            calculate_mse(y_test, y_pred_test),
        ])

    return rows


def print_beta_table(rows, use_log=False):
    headers = ["Degree"] + [f"β{i}" for i in range(MAX_DEGREE + 1)]
    table = [row + [""] * (len(headers) - len(row)) for row in rows]

    print("\nLOG(Y) BETA TABLE" if use_log else "\nNORMAL BETA TABLE")
    print(tabulate(table, headers=headers, tablefmt="grid", floatfmt=".6f"))


def print_mse_table(rows, use_log=False):
    headers = ["Degree", "Training MSE", "Test MSE"]

    print("\nLOG(Y) MSE TABLE" if use_log else "\nNORMAL MSE TABLE")
    print(tabulate(rows, headers=headers, tablefmt="grid", floatfmt=".6f"))


def plot_data(train, test, outdir="."):
    plt.figure(figsize=(9, 5))
    plt.scatter([row[0] for row in train], [row[1] for row in train],
                color="blue", label="Training")
    plt.scatter([row[0] for row in test], [row[1] for row in test],
                color="orange", label="Test")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Training and Test Data")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(outdir, "train_test.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_mse(rows, outdir=".", use_log=False):
    degrees = [row[0] for row in rows]
    train_mse = [row[1] for row in rows]
    test_mse = [row[2] for row in rows]

    plt.figure(figsize=(9, 5))
    plt.plot(degrees, train_mse, marker="o", label="Training MSE")
    plt.plot(degrees, test_mse, marker="o", label="Test MSE")
    plt.xlabel("Polynomial Degree")
    plt.ylabel("MSE")
    plt.title("Log(Y) MSE Comparison" if use_log else "Normal MSE Comparison")

    if use_log:
        # A very large MSE at degree 1 would flatten all the other points.
        plt.yscale("log")
    plt.legend()
    plt.grid(True)

    filename = "mse_log.png" if use_log else "mse_normal.png"
    plt.savefig(os.path.join(outdir, filename), dpi=300)
    plt.close()


def plot_residuals(train_data, chosen, outdir=".", use_log=False):
    plt.figure(figsize=(9, 5))

    # Look at the chosen degree and its neighbours.
    for degree in range(chosen - 1, chosen + 2):
        X, y_true = polynomial_features(degree, train_data)
        y_target = convert_lny(y_true) if use_log else y_true

        beta = analytical_solution(X, y_target)
        y_pred = predict(X, beta)
        if use_log:
            y_pred = convert_y(y_pred)

        # Residual = actual y - predicted y.
        residuals = [actual[0] - predicted[0] for actual, predicted in zip(y_true, y_pred)]

        # The second column of X holds the x values.
        x_values = [row[1] for row in X]
        plt.scatter(x_values, residuals, label=f"Degree {degree}", alpha=0.7)

    plt.axhline(y=0, color="black", linestyle="--")
    plt.xlabel("X Values")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title("Log(Y) Residual Comparison" if use_log else "Normal Residual Comparison")
    plt.legend()
    plt.grid(True)

    filename = "residuals_log.png" if use_log else "residuals_normal.png"
    plt.savefig(os.path.join(outdir, filename), dpi=300, bbox_inches="tight")
    plt.close()


def plot_predictions(train_data, normal_degree=NORMAL_DEGREE, log_degree=LOG_DEGREE, outdir="."):
    # Fit both models on the training data.
    X_normal, y_train = polynomial_features(normal_degree, train_data)
    beta_normal = analytical_solution(X_normal, y_train)
    X_log, y_train = polynomial_features(log_degree, train_data)
    beta_log = analytical_solution(X_log, convert_lny(y_train))

    # 300 points between -4 and 4 give a smooth curve.
    x_values = np.linspace(-4, 4, 300)
    X_curve_normal = [[x ** power for power in range(normal_degree + 1)] for x in x_values]
    X_curve_log = [[x ** power for power in range(log_degree + 1)] for x in x_values]

    y_normal = [row[0] for row in predict(X_curve_normal, beta_normal)]
    y_log = [row[0] for row in convert_y(predict(X_curve_log, beta_log))]

    # A few sample points that show how the models behave outside the data.
    print("\n===== SAMPLE PREDICTIONS =====")
    print(f"{'x':>5}  {'Normal (' + str(normal_degree) + ')':>14}  {'Log (' + str(log_degree) + ')':>14}")
    for x in [1, 3.5, 4, -3.5, -4]:
        x_normal = [[x ** power for power in range(normal_degree + 1)]]
        x_log = [[x ** power for power in range(log_degree + 1)]]
        normal_value = predict(x_normal, beta_normal)[0][0]
        log_value = convert_y(predict(x_log, beta_log))[0][0]
        print(f"{x:5.1f}  {normal_value:14.6f}  {log_value:14.6f}")

    plt.figure(figsize=(10, 6))
    plt.scatter([row[0] for row in train_data], [row[1] for row in train_data],
                color="black", s=20, label="Training Data")
    plt.plot(x_values, y_normal, color="blue", label=f"Normal Degree {normal_degree}")
    plt.plot(x_values, y_log, color="red", label=f"Log Degree {log_degree}")
    plt.xlabel("X Values")
    plt.ylabel("Predicted Y")
    plt.title("Normal vs Logarithmic Polynomial Regression")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(outdir, "predictions_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_loss(loss_history, outdir=".", use_log=False):
    plt.figure(figsize=(9, 5))
    plt.plot(range(len(loss_history)), loss_history, color="blue", label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("LSE")

    # The loss drops fast at first and slowly afterwards, so use a log axis.
    plt.yscale("log")
    plt.title("Log(Y) Gradient Descent Loss" if use_log else "Normal Gradient Descent Loss")
    plt.legend()
    plt.grid(True)

    filename = "loss_log.png" if use_log else "loss_normal.png"
    plt.savefig(os.path.join(outdir, filename), dpi=300, bbox_inches="tight")
    plt.close()


def compare_gradient_descent(train_data, degree, outdir=".", max_epochs=DEFAULT_MAX_EPOCHS,
                             use_log=False):
    # Both solutions use the same scaled X matrix: x is divided by its largest absolute value.
    scale = max(abs(row[0]) for row in train_data) or 1.0
    X, y_true = scaled_polynomial_features(degree, train_data, scale)
    y_target = convert_lny(y_true) if use_log else y_true

    beta_analytic = analytical_solution(X, y_target)

    # Gradient descent starts from zero coefficients.
    weights = [[0.0] for _ in range(degree + 1)]
    beta_gd, loss_history = train(X, y_target, weights, max_epochs=max_epochs)

    print("\nLOG(Y) MODEL" if use_log else "\nNORMAL MODEL")
    print("ANALYTICAL vs GRADIENT DESCENT")

    # Convert both back to the original x scale so they match the beta tables.
    analytical_original = [beta_analytic[i][0] / (scale ** i) for i in range(degree + 1)]
    gd_original = [beta_gd[i][0] / (scale ** i) for i in range(degree + 1)]
    for i in range(degree + 1):
        print(f"Beta {i}: Analytical = {analytical_original[i]:.8f}, GD = {gd_original[i]:.8f}")

    epochs_done = len(loss_history) - 1
    print("Analytical LSE:", calculate_lse(y_target, predict(X, beta_analytic)))
    print("Gradient Descent LSE:", calculate_lse(y_target, predict(X, beta_gd)))
    print("Completed Epochs:", epochs_done)
    if epochs_done == max_epochs:
        print("Epoch limit reached; full convergence is not guaranteed.")

    plot_loss(loss_history, outdir, use_log)
    return analytical_original, gd_original


def generate_predictions(train_data, input_file, output_file, degree=LOG_DEGREE):
    # Train the ln(y) model on all training data.
    X_train, y_train = polynomial_features(degree, train_data)
    beta = analytical_solution(X_train, convert_lny(y_train))

    # Read the ids and x values that need a prediction.
    inputs = read_prediction_inputs(input_file)
    X_pred = [[x ** power for power in range(degree + 1)] for _, x in inputs]

    # Predict on the log scale first, then convert back to y.
    predictions = convert_y(predict(X_pred, beta))

    with open(output_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "y"])
        for (row_id, _), y_pred in zip(inputs, predictions):
            writer.writerow([row_id, y_pred[0]])

    return len(predictions)


if __name__ == "__main__":
    main()
