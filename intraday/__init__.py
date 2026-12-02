"""intraday — POC research core for the Stocks-in-Play system (docs/intraday_spec.md v0.4).

Pure, offline-testable logic: labeling, volatility, quote-based fills, causal features,
day-clustered statistics (DSR/PBO), trade simulation with PDT, planted-signal power, placebos.
Data pulls (Alpaca SIP bars/quotes, EDGAR) are defined as interfaces and live elsewhere; this
package is what the pytest suite exercises on synthetic data with no network.
"""

__version__ = "0.4.0-poc"
