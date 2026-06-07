"""Streamlit version of the NPV, ARR, and Project Comparison Tool.

Run locally:
    streamlit run app.py

Deploy:
    Push app.py + requirements.txt to GitHub and deploy through Streamlit Community Cloud.
"""

from __future__ import annotations

import uuid
from typing import Any

import pandas as pd
import streamlit as st


# -----------------------------
# Core finance calculation logic
# -----------------------------

def format_number(value: float) -> str:
    """Return a finance-friendly number string."""
    return f"{value:,.2f}"


def calculate_project_metrics(
    initial_cost: float,
    revenues: list[float],
    cost_heads: list[dict[str, Any]],
    wacc: float,
    inflation: float,
) -> dict[str, Any]:
    """Calculate NPV, ARR, yearly cash flows, and decision output."""
    yearly_rows: list[dict[str, Any]] = []
    pv_total = 0.0
    total_profit = 0.0
    years = len(revenues)

    for year_index in range(1, years + 1):
        revenue = revenues[year_index - 1]
        total_base_cost = 0.0
        total_inflated_cost = 0.0
        head_breakdown = []

        for head in cost_heads:
            base_cost = head["values"][year_index - 1]
            inflated_cost = base_cost * ((1 + inflation) ** year_index)
            total_base_cost += base_cost
            total_inflated_cost += inflated_cost
            head_breakdown.append(
                {
                    "name": head["name"],
                    "base_cost": round(base_cost, 2),
                    "inflated_cost": round(inflated_cost, 2),
                }
            )

        net_cash_flow = revenue - total_inflated_cost
        present_value = net_cash_flow / ((1 + wacc) ** year_index)

        total_profit += net_cash_flow
        pv_total += present_value

        yearly_rows.append(
            {
                "Year": year_index,
                "Revenue": round(revenue, 2),
                "Total Base Variable Cost": round(total_base_cost, 2),
                "Total Inflated Variable Cost": round(total_inflated_cost, 2),
                "Net Cash Flow": round(net_cash_flow, 2),
                "Present Value": round(present_value, 2),
                "Head Breakdown": head_breakdown,
            }
        )

    average_annual_profit = total_profit / years if years else 0.0
    arr = (average_annual_profit / initial_cost) * 100 if initial_cost else 0.0
    npv = pv_total - initial_cost
    decision = "Project is Acceptable" if npv > 0 else "Project is Not Acceptable"

    return {
        "npv": round(npv, 2),
        "arr": round(arr, 2),
        "decision": decision,
        "pv_net_cash_flows": round(pv_total, 2),
        "total_profit": round(total_profit, 2),
        "average_annual_profit": round(average_annual_profit, 2),
        "yearly_rows": yearly_rows,
    }


# -----------------------------
# Streamlit helper functions
# -----------------------------

def init_session_state() -> None:
    """Initialise variables that must survive Streamlit reruns."""
    defaults = {
        "projects": [],
        "current_snapshot": None,
        "current_results": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_revenues(years: int, revenue_type: str, constant_revenue: float, yearly_revenues: list[float]) -> tuple[list[float], list[float]]:
    """Return expanded revenue values and raw user-entered revenue values."""
    if revenue_type == "Constant":
        return [float(constant_revenue)] * years, [float(constant_revenue)]
    return [float(value) for value in yearly_revenues], [float(value) for value in yearly_revenues]


def build_cost_head_values(years: int, input_type: str, constant_value: float, yearly_values: list[float]) -> tuple[list[float], list[float]]:
    """Return expanded cost-head values and raw user-entered cost-head values."""
    if input_type == "Constant":
        return [float(constant_value)] * years, [float(constant_value)]
    return [float(value) for value in yearly_values], [float(value) for value in yearly_values]


def make_yearly_dataframe(results: dict[str, Any]) -> pd.DataFrame:
    """Create a clean dataframe for yearly output."""
    rows = []
    for row in results["yearly_rows"]:
        rows.append(
            {
                "Year": row["Year"],
                "Revenue": row["Revenue"],
                "Total Base Variable Cost": row["Total Base Variable Cost"],
                "Total Inflated Variable Cost": row["Total Inflated Variable Cost"],
                "Net Cash Flow": row["Net Cash Flow"],
                "Present Value": row["Present Value"],
            }
        )
    return pd.DataFrame(rows)


def make_cost_breakdown_dataframe(results: dict[str, Any]) -> pd.DataFrame:
    """Create a long-form dataframe showing yearly cost-head inflation."""
    rows = []
    for row in results["yearly_rows"]:
        for head in row["Head Breakdown"]:
            rows.append(
                {
                    "Year": row["Year"],
                    "Cost Head": head["name"],
                    "Base Cost": head["base_cost"],
                    "Inflated Cost": head["inflated_cost"],
                }
            )
    return pd.DataFrame(rows)


def make_comparison_dataframe(projects: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a ranked comparison dataframe from saved projects."""
    sorted_projects = sorted(projects, key=lambda project: project["results"]["npv"], reverse=True)
    rows = []

    for rank, project in enumerate(sorted_projects, start=1):
        snapshot = project["snapshot"]
        results = project["results"]
        rows.append(
            {
                "Rank": rank,
                "Project Name": snapshot["project_name"],
                "NPV": results["npv"],
                "ARR (%)": results["arr"],
                "Decision": results["decision"],
                "Initial Cost": snapshot["initial_cost"],
                "Years": snapshot["years"],
                "WACC (%)": round(snapshot["wacc"] * 100, 4),
                "Inflation (%)": round(snapshot["inflation"] * 100, 4),
                "Revenue Type": snapshot["revenue_type"],
                "Cost Heads": len(snapshot["cost_heads"]),
            }
        )

    return pd.DataFrame(rows)


def validate_snapshot(snapshot: dict[str, Any]) -> list[str]:
    """Return validation errors for the current form input."""
    errors = []

    if not snapshot["project_name"].strip():
        errors.append("Project name is required.")
    if snapshot["initial_cost"] <= 0:
        errors.append("Initial cost must be greater than zero.")
    if snapshot["years"] <= 0:
        errors.append("Project period must be at least one year.")
    if snapshot["wacc"] < 0:
        errors.append("WACC must not be negative.")
    if snapshot["inflation"] < 0:
        errors.append("Inflation must not be negative.")

    for value in snapshot["revenues"]:
        if value < 0:
            errors.append("Revenue values must not be negative.")
            break

    if not snapshot["cost_heads"]:
        errors.append("At least one variable cost head is required.")

    for index, head in enumerate(snapshot["cost_heads"], start=1):
        if not head["name"].strip():
            errors.append(f"Cost Head {index} needs a name.")
        if any(value < 0 for value in head["values"]):
            errors.append(f"{head['name'] or f'Cost Head {index}'} must not contain negative values.")

    return errors


def store_project(snapshot: dict[str, Any], results: dict[str, Any]) -> None:
    """Add a calculated project to the comparison table."""
    st.session_state.projects.append(
        {
            "id": str(uuid.uuid4()),
            "snapshot": snapshot,
            "results": results,
        }
    )


def clear_projects() -> None:
    """Delete all saved comparison projects."""
    st.session_state.projects = []


def delete_project_by_name(project_name: str) -> None:
    """Delete the first saved project matching the selected project name."""
    for project in st.session_state.projects:
        if project["snapshot"]["project_name"] == project_name:
            st.session_state.projects.remove(project)
            break


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="NPV, ARR and Project Comparison Tool",
    page_icon="📊",
    layout="wide",
)

init_session_state()

st.title("NPV, ARR and Project Comparison Tool")
st.caption(
    "Compare multiple projects using NPV, ARR, WACC, inflation-adjusted variable cost heads, "
    "and project ranking by NPV."
)

with st.sidebar:
    st.header("About this app")
    st.write(
        "This web app converts a desktop financial modelling tool into a deployable Streamlit app. "
        "It is suitable for sharing as a portfolio demo with hiring managers."
    )
    st.divider()
    st.write("**Formula convention**")
    st.write("Year 1 variable cost = base cost × (1 + inflation)^1")
    st.write("NPV = Σ discounted net cash flows − initial cost")
    st.write("ARR = average annual profit ÷ initial cost")

st.subheader("Project Inputs")

with st.form("project_input_form", clear_on_submit=False):
    basic_col_1, basic_col_2, basic_col_3, basic_col_4 = st.columns(4)

    with basic_col_1:
        project_name = st.text_input("Project Name", value="Project A")
    with basic_col_2:
        initial_cost = st.number_input("Initial Cost", min_value=0.0, value=100000.0, step=1000.0)
    with basic_col_3:
        years = st.number_input("Project Period (Years)", min_value=1, max_value=30, value=5, step=1)
    with basic_col_4:
        wacc_percent = st.number_input("WACC (%)", min_value=0.0, value=10.0, step=0.25)

    assumption_col_1, assumption_col_2, assumption_col_3 = st.columns(3)
    with assumption_col_1:
        inflation_percent = st.number_input("Inflation (%)", min_value=0.0, value=5.0, step=0.25)
    with assumption_col_2:
        revenue_type = st.selectbox("Revenue Type", ["Constant", "Variable"])
    with assumption_col_3:
        cost_head_count = st.number_input("Number of Variable Cost Heads", min_value=1, max_value=10, value=2, step=1)

    st.divider()

    st.markdown("### Revenue Inputs")
    if revenue_type == "Constant":
        constant_revenue = st.number_input("Annual Revenue", min_value=0.0, value=50000.0, step=1000.0)
        yearly_revenues: list[float] = []
    else:
        revenue_columns = st.columns(min(int(years), 5))
        yearly_revenues = []
        for year_index in range(1, int(years) + 1):
            column = revenue_columns[(year_index - 1) % len(revenue_columns)]
            with column:
                yearly_revenues.append(
                    st.number_input(
                        f"Year {year_index} Revenue",
                        min_value=0.0,
                        value=50000.0,
                        step=1000.0,
                        key=f"revenue_year_{year_index}",
                    )
                )
        constant_revenue = 0.0

    st.divider()

    st.markdown("### Variable Cost Heads")
    cost_heads = []

    for head_index in range(1, int(cost_head_count) + 1):
        with st.expander(f"Cost Head {head_index}", expanded=True):
            head_col_1, head_col_2 = st.columns(2)
            with head_col_1:
                head_name = st.text_input(
                    "Cost Head Name",
                    value="Manpower" if head_index == 1 else "Raw Materials" if head_index == 2 else f"Cost Head {head_index}",
                    key=f"cost_head_name_{head_index}",
                )
            with head_col_2:
                input_type = st.selectbox(
                    "Input Type",
                    ["Constant", "Variable"],
                    key=f"cost_head_type_{head_index}",
                )

            if input_type == "Constant":
                constant_cost = st.number_input(
                    "Base Annual Cost",
                    min_value=0.0,
                    value=12000.0 if head_index == 1 else 18000.0,
                    step=500.0,
                    key=f"cost_head_constant_{head_index}",
                )
                yearly_cost_values: list[float] = []
            else:
                cost_columns = st.columns(min(int(years), 5))
                yearly_cost_values = []
                for year_index in range(1, int(years) + 1):
                    column = cost_columns[(year_index - 1) % len(cost_columns)]
                    with column:
                        yearly_cost_values.append(
                            st.number_input(
                                f"Year {year_index} Base Cost",
                                min_value=0.0,
                                value=12000.0,
                                step=500.0,
                                key=f"cost_head_{head_index}_year_{year_index}",
                            )
                        )
                constant_cost = 0.0

            expanded_values, raw_values = build_cost_head_values(
                years=int(years),
                input_type=input_type,
                constant_value=constant_cost,
                yearly_values=yearly_cost_values,
            )
            cost_heads.append(
                {
                    "name": head_name,
                    "input_type": input_type,
                    "raw_values": raw_values,
                    "values": expanded_values,
                }
            )

    calculate_button, add_button = st.columns(2)
    with calculate_button:
        calculate_submitted = st.form_submit_button("Calculate Project", use_container_width=True)
    with add_button:
        add_submitted = st.form_submit_button("Calculate and Add to Comparison", use_container_width=True)

revenues, revenue_raw_values = build_revenues(
    years=int(years),
    revenue_type=revenue_type,
    constant_revenue=constant_revenue,
    yearly_revenues=yearly_revenues,
)

snapshot = {
    "project_name": project_name.strip(),
    "initial_cost": float(initial_cost),
    "years": int(years),
    "wacc": float(wacc_percent) / 100,
    "inflation": float(inflation_percent) / 100,
    "revenue_type": revenue_type,
    "revenue_raw_values": revenue_raw_values,
    "revenues": revenues,
    "cost_heads": cost_heads,
}

if calculate_submitted or add_submitted:
    validation_errors = validate_snapshot(snapshot)

    if validation_errors:
        for error in validation_errors:
            st.error(error)
    else:
        results = calculate_project_metrics(
            initial_cost=snapshot["initial_cost"],
            revenues=snapshot["revenues"],
            cost_heads=snapshot["cost_heads"],
            wacc=snapshot["wacc"],
            inflation=snapshot["inflation"],
        )
        st.session_state.current_snapshot = snapshot
        st.session_state.current_results = results

        if add_submitted:
            store_project(snapshot, results)
            st.success(f"{snapshot['project_name']} was added to the comparison table.")
        else:
            st.success("Project calculated successfully.")

if st.session_state.current_results and st.session_state.current_snapshot:
    current_snapshot = st.session_state.current_snapshot
    current_results = st.session_state.current_results

    st.subheader("Current Project Results")

    metric_col_1, metric_col_2, metric_col_3, metric_col_4 = st.columns(4)
    metric_col_1.metric("NPV", format_number(current_results["npv"]))
    metric_col_2.metric("ARR", f"{format_number(current_results['arr'])}%")
    metric_col_3.metric("PV of Net Cash Flows", format_number(current_results["pv_net_cash_flows"]))
    metric_col_4.metric("Decision", current_results["decision"])

    with st.expander("Method and assumptions", expanded=False):
        st.write(f"**Project:** {current_snapshot['project_name']}")
        st.write(f"**Initial Cost:** {format_number(current_snapshot['initial_cost'])}")
        st.write(f"**WACC:** {format_number(current_snapshot['wacc'] * 100)}%")
        st.write(f"**Inflation:** {format_number(current_snapshot['inflation'] * 100)}%")
        st.write(f"**Revenue Type:** {current_snapshot['revenue_type']}")
        st.write(
            "**Variable Cost Heads:** "
            + ", ".join(f"{head['name']} ({head['input_type']})" for head in current_snapshot["cost_heads"])
        )
        st.write("Total Variable Cost(t) = sum of all inflated variable cost heads in year t")
        st.write("Net Cash Flow(t) = Revenue(t) − Total Variable Cost(t)")
        st.write("NPV = sum of discounted net cash flows − initial cost")
        st.write("ARR = average annual profit ÷ initial cost")

    yearly_df = make_yearly_dataframe(current_results)
    st.markdown("### Yearly Cash Flow Output")
    st.dataframe(yearly_df, use_container_width=True, hide_index=True)

    breakdown_df = make_cost_breakdown_dataframe(current_results)
    with st.expander("View cost-head breakdown by year", expanded=False):
        st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

st.subheader("Project Comparison")

if st.session_state.projects:
    comparison_df = make_comparison_dataframe(st.session_state.projects)

    st.dataframe(
        comparison_df.style.format(
            {
                "NPV": "{:,.2f}",
                "ARR (%)": "{:,.2f}",
                "Initial Cost": "{:,.2f}",
                "WACC (%)": "{:,.2f}",
                "Inflation (%)": "{:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    top_project = comparison_df.iloc[0]
    st.info(
        f"Top-ranked project by NPV: **{top_project['Project Name']}** "
        f"with NPV of **{format_number(float(top_project['NPV']))}**."
    )

    csv_data = comparison_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Comparison as CSV",
        data=csv_data,
        file_name="project_comparison.csv",
        mime="text/csv",
    )

    management_col_1, management_col_2 = st.columns(2)
    with management_col_1:
        project_names = [project["snapshot"]["project_name"] for project in st.session_state.projects]
        selected_project_name = st.selectbox("Select project to delete", project_names)
        if st.button("Delete Selected Project", use_container_width=True):
            delete_project_by_name(selected_project_name)
            st.rerun()
    with management_col_2:
        st.write(" ")
        st.write(" ")
        if st.button("Clear All Projects", use_container_width=True):
            clear_projects()
            st.rerun()
else:
    st.warning("No projects added yet. Calculate a project and add it to comparison.")
