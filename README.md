# Linear Regression from Scratch

Linear regression from scratch in Python with gradient descent (single-variable and multivariate), with the multivariate version compared against scikit-learn.

## What this project does

- **Single-variable linear regression** using gradient descent, to predict marks from hours studied.
- **Multivariate linear regression** in vectorized form with NumPy, to predict house price from size and number of bedrooms. Features are standardized before training.
- **Comparison with scikit-learn's `LinearRegression`** for the multivariate version.

## Datasets

| File | Used by | Contents |
|---|---|---|
| `data.csv` | `LinearReg.py` | Hours studied (x) and marks scored (y) |
| `home.txt` | `MVLRSKL.py` | House size, number of bedrooms and price |

## Method

**Model:** `prediction = w1*x1 + w2*x2 + ... + b` (for one feature: `y = m*x + b`)

**Gradient descent:** start with zero weights, then repeat for a fixed number of iterations:

```
weight = weight - learning_rate * (gradient of the cost with respect to that weight)
```

**Cost function:**
- `LinearReg.py` uses the mean squared error (MSE).
- `MVLRSKL.py` uses `1/(2m) * sum(squared errors)`, which is half the MSE.
- Both are calculated on all the data, with no train/test split.

**Settings used:**

| | Learning rate | Iterations |
|---|---|---|
| Single-variable | 0.0001 | 1000 |
| Multivariate | 0.01 | 1000 |

## Results

### Single-variable (hours studied vs. marks)

| | b (intercept) | m (slope) | Error (MSE) |
|---|---|---|---|
| Start (b=0, m=0) | 0 | 0 | 5565.11 |
| After 1000 iterations | 0.0889 | 1.4777 | 112.61 |

### Multivariate (house size and bedrooms vs. price)

The price and the features were standardized (mean 0, standard deviation 1), so the values below are in standardized units, not dollars.

| | Intercept | size | bedroom | Cost |
|---|---|---|---|---|
| My implementation | -1.1e-16 | 0.8785 | -0.0469 | 0.130703 |
| scikit-learn | -1.2e-16 | 0.8848 | -0.0532 | 0.130686 |

**Observations:**
- Both intercepts are essentially 0, as expected because every column was standardized.
- The coefficients agree to within about 0.006, and the costs differ by about 0.00002.
- A small gap is expected. scikit-learn solves for the best fit directly, while gradient descent approaches it step by step and stops after a fixed number of iterations.
- In this fit, size has a strong positive coefficient and the number of bedrooms has a small negative one.

<!-- After saving your plots in an images/ folder, remove these comment markers:
![Cost curve](images/error_vs_epoch.png)
-->

## How to run

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install numpy pandas matplotlib scikit-learn
python LinearReg.py             # single-variable version
python MVLRSKL.py               # multivariate version and scikit-learn comparison
```

## What I learned

- How gradient descent updates the weights step by step, and how the cost falls as it trains.
- How to write the cost function and the gradient update in vectorized form with NumPy.
- Why standardizing features matters for gradient descent, and how to read coefficients in standardized units.
- Why my results differ slightly from scikit-learn's.

## Credits

Followed the tutorials listed in the [project-based-learning](https://github.com/practical-tutorials/project-based-learning) repo: "Write Linear Regression From Scratch in Python" (video) and "Multivariate Linear Regression without sklearn". The comparison with scikit-learn is my own addition.
