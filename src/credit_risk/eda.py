"""Reproducible training-only financial analysis."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import BILLS, FINANCE, PAYS, STATUS, TARGET, partition


def save_fig(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=135, bbox_inches="tight")
    plt.close(fig)


def eda(cfg: dict) -> None:
    df = partition(cfg, "train")
    path = cfg["reports"]
    plots = path / "figures"
    df[TARGET].map({0: "No default", 1: "Default"}).value_counts().rename_axis("outcome").rename(
        "customers"
    ).to_csv(path / "training_target.csv")
    x = df[FINANCE]
    stats = x.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    stats["skew"] = x.skew()
    stats["missing"] = x.isna().sum()
    spread = stats["75%"] - stats["25%"]
    stats["outside_1_5_iqr"] = (
        (x < stats["25%"] - 1.5 * spread) | (x > stats["75%"] + 1.5 * spread)
    ).sum()
    stats.to_csv(path / "descriptive.csv")
    f, axes = plt.subplots(4, 5, figsize=(16, 10))
    for col, ax in zip(FINANCE, axes.flat):
        ax.hist(x[col], bins=35, log=True, color="#276f76")
        ax.set_title(col)
        ax.set_xlabel("Status code" if col in STATUS else "NT dollars")
        ax.set_ylabel("Customers (log)")
    axes.flat[-1].axis("off")
    save_fig(f, plots / "distributions.png")
    groups = {
        "utilisation": x.BILL_AMT1 / x.LIMIT_BAL,
        "delay": x.PAY_0,
        "limit": x.LIMIT_BAL,
        "bill": x.BILL_AMT1,
        "payment": x.PAY_AMT1,
    }
    rows = []
    for name, values in groups.items():
        labels = values if name == "delay" else pd.qcut(values, 5, duplicates="drop")
        for key, sub in df.groupby(labels, observed=True):
            rows.append(
                {
                    "feature": name,
                    "group": str(key),
                    "count": len(sub),
                    "default_rate": sub[TARGET].mean(),
                }
            )
    groups = pd.DataFrame(rows)
    groups.to_csv(path / "eda_groups.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (name, sub) in zip(axes.flat, groups.groupby("feature", sort=False)):
        ax.bar(sub["group"].astype(str), sub.default_rate, color="#287b77")
        ax.tick_params(axis="x", labelrotation=55, labelsize=8)
        ax.set(
            title=name.capitalize(),
            ylabel="Observed default fraction",
            xlabel="September status"
            if name == "delay"
            else "Utilisation interval"
            if name == "utilisation"
            else "Quintile range (NT$)",
        )
    axes.flat[-1].axis("off")
    fig.suptitle("Observed next-payment default rates in training customers")
    save_fig(fig, plots / "financial_groups.png")
    corr = x.corr()
    corr.to_csv(path / "correlation.csv")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(x.columns)), x.columns, rotation=90)
    ax.set_yticks(range(len(x.columns)), x.columns)
    ax.set_title("Financial histories • Pearson correlation, training customers")
    fig.colorbar(im, ax=ax)
    save_fig(fig, plots / "correlation.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    months = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
    for y, part in df.groupby(TARGET):
        for ax, cols, title in zip(axes, [BILLS, PAYS], ["Mean statement balance", "Mean payment"]):
            ax.plot(months, part[cols[::-1]].mean(), marker="o", label=f"Default = {y}")
            ax.set(title=title, ylabel="NT dollars", xlabel="2005")
            ax.legend()
    save_fig(fig, plots / "history.png")
    top = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().abs().idxmax()
    delays = groups[groups.feature.eq("delay")].set_index("group")
    (path / "eda.md").write_text(
        f"# Training cohort\n\nAmong {len(df):,} customers, {df[TARGET].mean():.2%} defaulted. "
        f"Default occurred in {delays.loc['0', 'default_rate']:.1%} of records with September status 0 "
        f"and {delays.loc['2', 'default_rate']:.1%} with status 2. "
        f"The most correlated pair was {top[0]} and {top[1]} (r = {corr.loc[top]:.3f}). "
        "Adjacent statements carry overlapping information, so importance may be shared among them. "
        "Skew and wide financial tails motivate robust group summaries. These cross-sectional associations do not identify causal effects.\n"
    )
