# Enterprise Risk Dashboard (Capstone)

An interactive Streamlit-based enterprise risk management dashboard that provides comprehensive risk analysis, Monte Carlo simulation for loss estimation, and department-level drill-down capabilities. This capstone project synthesizes risk analysis concepts from the full project portfolio.

## Author

**Mezemir Neway Guchale**
Email: gumezemir@gmail.com
LinkedIn: [linkedin.com/in/mezemir-guchale](https://linkedin.com/in/mezemir-guchale)

## Project Structure

```
10-risk-dashboard-capstone/
├── configs/config.yaml              # Project configuration
├── app.py                           # Streamlit dashboard application
├── src/
│   ├── data/
│   │   ├── generate_dataset.py      # Enterprise risk event generator (500 events, 3 years)
│   │   └── loader.py                # Data loading utilities
│   ├── analysis/
│   │   ├── risk_engine.py           # Risk scoring, heatmaps, trends, aggregation
│   │   └── monte_carlo.py           # Monte Carlo loss distribution simulation
│   └── visualization/
│       └── charts.py                # Plotly + matplotlib charts
├── scripts/
│   └── run_pipeline.py              # Static report pipeline (--no-ui)
├── tests/                           # 12+ unit tests
├── data/                            # Generated datasets
├── reports/                         # Reports and figures
└── notebooks/                       # Exploratory analysis
```

## Dashboard Pages

| Page | Description |
|------|-------------|
| **Risk Overview** | KPIs, severity distribution, category breakdown |
| **Risk Heatmap** | Interactive likelihood x impact matrix |
| **Monte Carlo Simulation** | Loss distribution, VaR, Expected Shortfall |
| **Trends** | Time-series analysis of risk events and losses |
| **Department Drill-down** | Comparative department risk profiles |

## Key Features

- **Risk Scoring Engine**: Composite risk scores incorporating likelihood, impact, severity, and control effectiveness
- **Monte Carlo Simulation**: 10,000+ scenario simulations with VaR and Expected Shortfall at multiple confidence levels
- **Interactive Heatmap**: Likelihood x Impact risk matrix with loss overlays
- **Trend Analysis**: Quarterly risk event and loss trends with severity breakdown
- **Department Comparison**: Cross-department risk profiles with mitigation effectiveness

## Quick Start

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run static pipeline (generates data + reports)
python scripts/run_pipeline.py --no-ui

# Launch interactive dashboard
streamlit run app.py

# Run tests
pytest tests/ -v
```

## License

MIT
