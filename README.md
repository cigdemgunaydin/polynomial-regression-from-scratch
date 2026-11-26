# Polynomial Regression from Scratch: Normal vs. Logarithmic Models

#### Video Demo: <URL HERE>

#### Description:

This project is a command-line program that fits polynomial regression models to a set of (x, y) points and compares two different ways of modelling the data. The first is ordinary polynomial regression, where y is fitted directly. The second is logarithmic regression, where a polynomial is fitted to ln(y) and the predictions are converted back with exp. The interesting part is that almost all of the mathematics is written by hand in plain Python: matrix multiplication, matrix inversion with Gauss-Jordan elimination, the normal equation, the mean squared error, and a gradient descent optimizer. NumPy is only used to create evenly spaced points for plotting, and the libraries `matplotlib` and `tabulate` are used for graphs and tables.

I wanted to understand what a library call such as `numpy.polyfit` or `LinearRegression().fit()` really does, so I rebuilt the whole pipeline myself and then used it to answer a practical question: when is it better to model ln(y) instead of y? A polynomial fitted to y can easily predict negative values, which is impossible for quantities such as prices, counts or concentrations. A polynomial fitted to ln(y) can never do that, because exp is always positive. It also turns multiplicative growth into something additive, which polynomials handle well.

## What the program does

When you run `project.py` it performs eight steps in order:

1. Reads the training and test CSV files and plots both sets of points.
2. Fits polynomials of degree 1 to 8 on the training data with the normal equation, beta = (XᵀX)⁻¹Xᵀy, and prints a table of all coefficients.
3. Computes the training and test MSE for every degree and plots how they change with the degree. This shows underfitting at low degrees and overfitting at high ones.
4. Repeats steps 2 and 3 with ln(y) as the target. The MSE of the log model is always measured on the original y scale, so the two tables can be compared fairly.
5. Draws residual plots for a chosen degree and its two neighbours, for both models.
6. Draws both chosen models on the interval [-4, 4], which is wider than the data, and prints a few sample predictions. This makes the difference in extrapolation behaviour visible.
7. Trains the same models with gradient descent starting from zero coefficients and compares the result with the analytical solution, including the loss curve.
8. Uses the logarithmic model to predict y for a list of unseen x values and writes them to a CSV file.

## Project files

- `project.py` contains `main` and all the functions. Computation and printing are separated on purpose, for example `build_beta_table` returns rows while `print_beta_table` only displays them. That makes the numeric code easy to test.
- `test_project.py` contains 17 `pytest` tests for the file reader, the polynomial features, matrix multiplication and inversion, the normal equation, MSE, the ln/exp conversion, gradients, gradient descent, the MSE table, the prediction writer and the argument parser.
- `requirements.txt` lists the packages to install.
- `train.csv`, `test.csv` and `predict_x.csv` are sample data so the project runs immediately. They are synthetic: a smooth positive curve with about 4% multiplicative noise (80 training points, 25 test points and 30 points to predict, all with x between -3 and 3).

## How to run it

```
pip install -r requirements.txt
python project.py
pytest
```

Plots are written to an `output/` folder and the predictions to `predictions.csv`. Everything can be changed from the command line:

```
python project.py --train my_train.csv --test my_test.csv --predict my_x.csv \
                  --output my_predictions.csv --normal-degree 4 --log-degree 3 \
                  --gd-epochs 50000
```

Use `--skip-gd` to skip the gradient descent step. The training and test files need a header line followed by numeric `x,y` rows. The prediction file needs the header `id,x`. For logarithmic regression every y value must be positive, and the program stops with a clear error message if it is not. Missing files, non-numeric values and empty files are also reported as short errors instead of Python tracebacks.

## Design decisions

**Hand-written linear algebra.** The matrix inverse uses Gauss-Jordan elimination with partial pivoting: for every column the row with the largest absolute pivot is swapped into place, which reduces rounding errors. If a pivot is smaller than 1e-12 the matrix is treated as singular and a `ValueError` is raised. This is slower than NumPy, but with a few hundred points and at most nine coefficients it finishes in a fraction of a second, and every step can be read and tested.

**Scaling for gradient descent.** High powers of x become huge, which makes plain gradient descent unstable. For the comparison step, x is divided by the largest absolute x of the training data before the powers are computed. Both the analytical and the gradient descent solution use this same scaled matrix, and the coefficients are converted back to the original scale before printing, so they match the beta tables. The default learning rate is 0.01 and the loop stops when the gradient norm drops below 1e-6 or when the epoch limit is reached.

**Epoch limit.** The default limit is 20,000 epochs so the whole program finishes in a few seconds. Pure Python gradient descent is slow, and higher degrees are badly conditioned, so they may need many more epochs. When the limit is reached the program says so instead of claiming convergence. You can raise it with `--gd-epochs`.

**Headless plotting.** The program selects the non-interactive Agg backend of `matplotlib`, so it saves PNG files and works over SSH or in a cloud editor without a display.

## Results on the sample data

On the bundled data the normal model reaches its lowest test MSE at degree 4 (about 0.0140), and the logarithmic model at degree 3 (about 0.0144). The two models are almost identical inside the range of the data. The difference appears outside it: at x = -4 the degree 5 normal model predicts about -0.68, while the degree 7 logarithmic model predicts about 0.03, which stays positive. At x = 4 the models disagree too (about 9.80 against 7.11), which shows how unreliable extrapolation is for any polynomial.

For gradient descent, the degree 5 normal model converges after about 11,600 epochs and its coefficients agree with the analytical ones to roughly five decimals. The degree 7 logarithmic model hits the 20,000 epoch limit, but its loss is already only about 0.1% above the analytical minimum. Some of its high-order coefficients still differ, which is expected when the features are strongly correlated.

The defaults of degree 5 (normal) and degree 7 (logarithmic) are only starting points. The MSE tables show which degree suits your data, and you can pass it with `--normal-degree` and `--log-degree`.

## Limitations

The program fits only one input variable. It does not use regularization, so degrees above the best one overfit, as the MSE tables show. It also does not do cross-validation, so the choice of degree relies on a single test set. Because everything is written in pure Python, it is meant for learning and for small datasets, not for large ones.
