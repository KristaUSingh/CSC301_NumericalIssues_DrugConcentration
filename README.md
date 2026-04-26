# SCR-003 Drug Concentration Modeling
## CSC 301 — Numerical Issues in Scientific Programming

Numerical analysis of pharmacokinetic data from the SCR-003 clinical trial,
applying IVP solvers and root-finding methods to model Moxifloxacin concentration.

## Methods Implemented

### Initial Value Problems (IVP)
- **Euler's Method** — O(h) first-order
- **Modified Euler / Heun's Method** — O(h²) second-order predictor-corrector
- **4th-Order Runge–Kutta (RK4)** — O(h⁴) gold standard

### Roots of Equations
- **Bisection Method** — linear convergence, guaranteed
- **Newton–Raphson Method** — quadratic convergence

### PK Model
One-compartment oral absorption model:
```
dC/dt = A·ka·ke·e^(-ka·t) - ke·C
C(t)  = A·(e^(-ke·t) - e^(-ka·t))   [analytical solution]
```
Parameters fitted via nonlinear least squares to SCR-003 Moxifloxacin mean data.

## Project Structure
```
scr003_project/
├── SCR-003_Clinical_Data.csv          # Raw clinical trial data
├── SCR003_Numerical_Methods.ipynb     # Main Jupyter notebook (submit this)
├── app.py                             # Streamlit interactive demo
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Running the Streamlit App

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploying to Streamlit Community Cloud (Free)

1. Push this folder to a GitHub repo
2. Go to https://share.streamlit.io
3. Click "New app" → select your repo → set main file = `app.py`
4. Deploy — get a shareable URL instantly

## Jupyter Notebook

The notebook contains all analysis with explanations, math derivations, and figures.
Run it with:
```bash
jupyter notebook SCR003_Numerical_Methods.ipynb
```

## Dataset
SCR-003 clinical trial data including ECG intervals and drug concentration 
measurements (Dofetilide, Lidocaine, Mexiletine, Moxifloxacin, Diltiazem)
across 5 treatment arms and multiple visits.
