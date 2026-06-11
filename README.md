# Fire-Agent-Risk-System (FARS)

## Overview
The **Fire-Agent-Risk-System (FARS)** is an operational multi-agent framework designed to predict, evaluate, and explain daily wildfire risks for Fire and Rescue Services. Built around the Model Context Protocol (MCP) and Large Language Models (LLMs), FARS bridges the gap between pure AI predictive modeling (using GRU, RankNet, CCLLT) and actionable, operational decision-making. 

The system leverages a specialized multi-agent workflow to aggregate predictive signals, domain knowledge, and meteorological bulletins into a highly interpretable and coherent risk signal.

[📥 Download Example Operational Report (report_2023-06-18_rendered.pdf)](./report_2023-06-18_rendered.pdf)

## Current Implemented Architecture
FARS is currently implemented as a deterministic multi-agent workflow utilizing GPT-4.1 as the reasoning engine. 

> [!NOTE]
> The code in this repository only presents the agents. The Model Context Protocol (MCP) servers providing the analytical tools (e.g., SHAP explanations, threshold distributions, model diagnostics) must be added and configured depending on your specific usage environment.

The architecture is built around the following key agents:

[📥 Download Architecture Diagram (agentsystem3.pdf)](./agentsystem3.pdf)

- **Season**: Analyzes seasonal patterns and global activity trends.
- **Diagnostic**: Evaluates the predictive model's performance (monotonic consistency, F1, AUOC).
- **Feature (SHAP)**: Analyzes global variable importance for the specific model.
- **CorrTarget**: Observes correlations between variables and the target operational impact.
- **Sample**: Conducts local explainability by analyzing an individual region's specific risk factors for a given day.
- **Bulletin**: Integrates and analyzes raw Météo France weather bulletins.
- **FARS (Synthesis)**: Synthesizes input from all prior agents to produce a comprehensive operational risk evaluation.
- **Report**: Formats the dynamic text and JSON objects necessary to populate a static HTML dashboard.
- **Classifier**: Assigns the final ordinal risk class based on the synthesis.

These agents work together sequentially and in parallel (using `asyncio`) across different prediction horizons (e.g., Today, D+1, D+2, D+3) to ensure a complete spatial-temporal coverage of the territory.

## System Reproducibility
A critical requirement for operational deployment is the reproducibility of the generated risk scores. FARS addresses this by:
- **Zero-Temperature Execution**: The final FARS Classifier agent is executed in a strictly deterministic configuration (`temperature = 0`) to prevent stochastic variations native to LLMs.
- **Evaluated Consistency**: Across multiple independent executions on identical data, the variance of the predicted ordinal classes is highly concentrated around zero.
- **Ambiguity Resolution**: The minor variations observed correspond exclusively to highly ambiguous borderline situations between adjacent risk classes. In the future, this can be further mitigated by returning an "alternative plausible risk level" or employing a multi-run majority vote.

![Reproducibility Violin Plot](./violon_bulleting.png)

## Operational Cost Study
Generating daily operational reports via LLMs introduces computational and monetary costs. A detailed cost analysis based on GPT-4.1 (estimated at \$2/1M input tokens, \$8/1M output tokens) demonstrates the operational viability of the system.

### Theoretical Maximum Cost
If every agent reaches its maximum allowed token limit (4,000 tokens):
- **Fixed Diagnostic Cost**: \$0.16 (run once for global context).
- **Per Horizon Cost**: \$0.128 per prediction horizon.
- **Synthesis Report**: \$0.032 per inference.
- **Max Cost for 4 Horizons (Today to D+3)**: \$0.544 per geographic zone.
- **Total Maximum for 16 deployed zones**: **\$8.70 per day** (approx. \$3,176 per year).

### Expected Real-World Cost
In practice, the generated explanations and analyses are significantly shorter than the theoretical limits (e.g., the *Sample* agent uses approximately 1,500 tokens for 4 horizons in a given zone). The real-world volume sits around **31,000 generated tokens per day**, keeping the actual operational cost far below the theoretical maximum, making FARS a highly affordable and scalable daily aid for operational fire management.
