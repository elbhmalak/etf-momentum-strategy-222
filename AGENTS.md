# Project Guidelines

## Project objective
Develop and improve an ETF momentum investment strategy using statistical methods, machine learning and market regime detection.

## Development principles
- Work incrementally, starting with simple models before introducing complexity.
- Use notebooks for exploration and experimentation.
- Transfer validated functions into the appropriate Python modules.
- Avoid unnecessary complexity and code duplication.
- Write clear, readable and modular Python code.
- Use English for code, comments and documentation.

## Financial methodology
- Prevent look-ahead bias, survivorship bias and data leakage.
- Respect the chronological order of financial data.
- Use out-of-sample and walk-forward validation.
- Account for transaction costs and portfolio constraints.
- Compare advanced strategies against a classical momentum baseline.
- Ensure reproducibility of backtests and model results.
- Never fabricate missing financial data.

## Collaboration rules
- Do not modify unrelated files.
- Do not push directly to main.
- Explain significant methodological and architectural decisions.
- Ask for approval before changing the investment methodology.
- Test new functions before integration.
- Never commit credentials, API keys or virtual environments.

## AI assistant behaviour
- Provide concise, implementation-oriented explanations.
- Explain important code changes.
- Flag methodological weaknesses and potential biases.
- Do not make arbitrary financial assumptions without documenting them.
- Do not implement subsequent project stages without explicit approval.
