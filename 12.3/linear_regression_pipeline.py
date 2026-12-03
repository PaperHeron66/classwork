"""客户价值预测（线性回归）Notebook → 独立 Python 脚本迁移版。

对应原文件：2.1线性回归.ipynb
完整复现流程：
  数据读取与清洗 → 相关性分析 → 简单/多元线性回归 → AIC 前向变量筛选
  → 残差诊断与对数变换 → 强影响点处理 → 多重共线性(VIF) → 离散变量与交互项
  → 样本外预测并保存 Pred_avg_exp → 岭回归 / LASSO / 弹性网络正则化

用法：
    python linear_regression_pipeline.py
    python linear_regression_pipeline.py --data-dir "数据目录" --output-dir "输出目录"

产物默认写入脚本同级的 outputs/：诊断图 PNG、预测结果 CSV、指标日志、HTML 汇总报告。
"""

from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.outliers_influence import OLSInfluence
from sklearn.linear_model import ElasticNetCV, Lasso, LassoCV, Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILES = ("creditcard_exp.csv", "creditcard_exp_out_of_sample.csv")


def resolve_data_dir(explicit: Path | None) -> Path:
    """数据默认在脚本上一级目录，也允许与脚本同目录。"""
    if explicit is not None:
        path = Path(explicit).resolve()
        missing = [f for f in DATA_FILES if not (path / f).exists()]
        if missing:
            raise FileNotFoundError(f"数据目录中缺少：{', '.join(missing)}（目录：{path}）")
        return path
    for candidate in (SCRIPT_DIR, SCRIPT_DIR.parent):
        if all((candidate / f).exists() for f in DATA_FILES):
            return candidate
    raise FileNotFoundError("未找到 creditcard_exp.csv 与 creditcard_exp_out_of_sample.csv，请用 --data-dir 指定")


class Recorder:
    """同时打印到终端并缓存到文本文件，方便报告复用。"""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def log(self, *parts: object) -> None:
        text = " ".join(str(part) for part in parts)
        print(text)
        self.lines.append(text)

    def section(self, title: str) -> None:
        self.log("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)

    def text(self) -> str:
        return "\n".join(self.lines)


def save_fig(out_dir: Path, name: str) -> Path:
    path = out_dir / name
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")
    return path


def fig_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def table_html(df: pd.DataFrame, float_format: str = ".4g") -> str:
    return df.to_html(float_format=float_format, border=0, classes="data", escape=True)


def forward_select(data: pd.DataFrame, response: str, rec: Recorder):
    """按 AIC 逐步向前筛选变量（复现 Notebook 中的实现）。"""
    remaining = set(data.columns)
    remaining.remove(response)
    selected: list[str] = []
    current_score, best_new_score = float("inf"), float("inf")
    while remaining:
        candidates = []
        for candidate in remaining:
            formula = "{} ~ {}".format(response, " + ".join(selected + [candidate]))
            aic = ols(formula=formula, data=data).fit().aic
            candidates.append((aic, candidate))
        candidates.sort(reverse=True)
        best_new_score, best_candidate = candidates.pop()
        if current_score > best_new_score:
            remaining.remove(best_candidate)
            selected.append(best_candidate)
            current_score = best_new_score
            rec.log(f"  AIC={current_score:.4f}，加入变量 {best_candidate}")
        else:
            rec.log("  前向筛选结束")
            break
    formula = "{} ~ {} ".format(response, " + ".join(selected))
    rec.log(f"  最终公式：{formula}")
    return ols(formula=formula, data=data).fit()


def plot_resid(resid, x, y_hat, out_dir: Path, name: str, title: str) -> Path:
    """残差-X 与 残差-拟合值 双图（复现 Notebook 的 plot_resid）。"""
    plt.figure(figsize=(8, 8))
    ax1 = plt.subplot(211)
    ax1.set_ylabel("resid", fontsize=12)
    ax1.set_xlabel("x", fontsize=12)
    ax1.scatter(x, resid, alpha=0.7, color="#E87200")
    ax1.set_title(f"Scatter of resid - x ({title})", fontsize=13)
    ax2 = plt.subplot(212)
    ax2.set_ylabel("resid", fontsize=12)
    ax2.set_xlabel("y_hat", fontsize=12)
    ax2.scatter(y_hat, resid, alpha=0.7, color="#D3004C")
    ax2.set_title(f"Scatter of resid - y_hat ({title})", fontsize=13)
    return save_fig(out_dir, name)


def vif(df: pd.DataFrame, y_col: str) -> float:
    """ Notebook 中自定义 VIF：用 OLS 的 R² 计算方差膨胀因子。"""
    x_cols = [c for c in df.columns if c != y_col]
    rsquared = ols(y_col + "~" + "+".join(x_cols), df).fit().rsquared
    return 1.0 / (1.0 - rsquared)


def run(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder()
    artifacts: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 1. 读取数据与清洗
    # ------------------------------------------------------------------
    rec.section("1. 数据读取与清洗")
    raw_data = pd.read_csv(data_dir / "creditcard_exp.csv", skipinitialspace=True)
    oos_data = pd.read_csv(data_dir / "creditcard_exp_out_of_sample.csv", skipinitialspace=True)

    train = raw_data[raw_data["avg_exp"].notna()].copy().iloc[:, 2:].drop(columns=["age2"])
    oos_data = oos_data.copy().drop(columns=["age2"])
    rec.log(f"原始训练集 {len(raw_data)} 行，其中有消费记录 {len(train)} 行；样本外 {len(oos_data)} 行")
    rec.log(f"训练字段：{', '.join(train.columns)}")
    artifacts["describe"] = table_html(train.describe(include="all"))

    # ------------------------------------------------------------------
    # 2. 相关性分析与散点图
    # ------------------------------------------------------------------
    rec.section("2. 相关性分析")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlabel("Income", fontsize=13)
    ax.set_ylabel("avg_exp", fontsize=13)
    train.plot("Income", "avg_exp", kind="scatter", ax=ax, color="#E87200")
    fig_scatter = save_fig(out_dir, "01_income_scatter.png")
    corr = train[["Income", "avg_exp", "Age", "dist_home_val"]].corr(method="pearson")
    rec.log(corr.to_string())
    artifacts["corr"] = table_html(corr)

    # ------------------------------------------------------------------
    # 3. 简单线性回归 / 多元线性回归 / AIC 前向筛选
    # ------------------------------------------------------------------
    rec.section("3. 线性回归与变量筛选")
    simple_model = ols(formula="avg_exp ~ Income", data=train).fit()
    rec.log("简单线性回归 avg_exp ~ Income：")
    rec.log(simple_model.params.to_string())
    rec.log(simple_model.summary().as_text())

    multiple_model = ols(
        "avg_exp ~ Income + dist_home_val + dist_avg_income", data=train
    ).fit()
    rec.log("多元线性回归 R² =", f"{multiple_model.rsquared:.4f}")

    data_for_select = train[["avg_exp", "Income", "Age", "dist_home_val", "dist_avg_income"]]
    rec.log("AIC 前向筛选（因变量 avg_exp）：")
    forward_model = forward_select(data_for_select, "avg_exp", rec)
    rec.log(f"前向筛选模型 R² = {forward_model.rsquared:.4f}")
    artifacts["model_simple"] = html.escape(simple_model.summary().as_text())

    # ------------------------------------------------------------------
    # 4. 残差诊断、对数变换与强影响点
    # ------------------------------------------------------------------
    rec.section("4. 残差诊断与强影响点")
    train["Income_ln"] = np.log(train["Income"])
    oos_data["Income_ln"] = np.log(oos_data["Income"])

    linear_model1 = ols("avg_exp ~ Income", data=train).fit()
    linear_model2 = ols("avg_exp_ln ~ Income", data=train).fit()
    linear_model3 = ols("avg_exp_ln ~ Income_ln", data=train).fit()
    fig_resid1 = plot_resid(
        linear_model1.resid, train["Income"], linear_model1.predict(train),
        out_dir, "02_resid_linear.png", "avg_exp~Income",
    )
    fig_resid2 = plot_resid(
        linear_model2.resid, train["Income"], linear_model2.predict(train),
        out_dir, "03_resid_log_y.png", "ln(avg_exp)~Income",
    )
    fig_resid3 = plot_resid(
        linear_model3.resid, train["Income_ln"], linear_model3.predict(train),
        out_dir, "04_resid_log_xy.png", "ln(avg_exp)~ln(Income)",
    )

    fig, ax = plt.subplots(figsize=(6, 6))
    sm.qqplot(linear_model3.resid, fit=True, line="45", ax=ax, figure=fig)
    ax.set_title("Normal Q-Q Plot (ln-ln model)", fontsize=13)
    fig_qq = save_fig(out_dir, "05_qqplot.png")

    r_squares = {
        "exp ~ Income": linear_model1.rsquared,
        "ln(exp) ~ Income": linear_model2.rsquared,
        "ln(exp) ~ ln(Income)": linear_model3.rsquared,
    }
    rec.log("三种函数形式的 R² 比较：" + str({k: round(v, 4) for k, v in r_squares.items()}))
    artifacts["r2_compare"] = table_html(
        pd.DataFrame(sorted(r_squares.items(), key=lambda kv: -kv[1]), columns=["model", "R2"])
    )

    train["resid"] = linear_model3.resid
    student_resid = (train["resid"] - train["resid"].mean()) / train["resid"].std()
    outliers = train[np.abs(student_resid) > 2]
    rec.log(f"学生化残差绝对值 > 2 的强影响点共 {len(outliers)} 个：")
    rec.log(outliers[["avg_exp", "Income", "resid"]].to_string())
    artifacts["outliers"] = table_html(outliers[["avg_exp", "Income", "resid"]])

    infl_head = OLSInfluence(linear_model3).summary_frame().head()
    rec.log("OLSInfluence 诊断指标（前 5 行）：")
    rec.log(infl_head.to_string())

    train = train[np.abs(student_resid) <= 2].copy()
    linear_model4 = ols("avg_exp_ln ~ Income_ln", train).fit()
    rec.log(f"剔除强影响点后样本数 {len(train)}，R² = {linear_model4.rsquared:.4f}")
    fig_resid4 = plot_resid(
        linear_model4.resid, train["Income_ln"], linear_model4.predict(train),
        out_dir, "06_resid_clean.png", "after removing outliers",
    )

    # ------------------------------------------------------------------
    # 5. 多重共线性与离散变量
    # ------------------------------------------------------------------
    rec.section("5. 多重共线性、离散变量与最终模型")
    train["dist_home_val_ln"] = np.log(train["dist_home_val"])
    train["dist_avg_income_ln"] = np.log(train["dist_avg_income"])
    oos_data["dist_home_val_ln"] = np.log(oos_data["dist_home_val"])
    oos_data["dist_avg_income_ln"] = np.log(oos_data["dist_avg_income"])

    linear_model5 = ols(
        "avg_exp_ln ~ Age + Income_ln + dist_home_val_ln + dist_avg_income_ln", train
    ).fit()
    exog = train[["Age", "Income_ln", "dist_home_val_ln", "dist_avg_income_ln"]]
    vif_before = {col: vif(exog, col) for col in exog.columns}
    rec.log("原始解释变量 VIF：" + str({k: round(v, 2) for k, v in vif_before.items()}))
    artifacts["vif_before"] = table_html(
        pd.DataFrame(sorted(vif_before.items(), key=lambda kv: -kv[1]), columns=["variable", "VIF"])
    )

    train["high_avg_ratio"] = train["high_avg"] / train["dist_avg_income"]
    oos_data["high_avg_ratio"] = oos_data["high_avg"] / oos_data["dist_avg_income"]
    exog = train[["Age", "high_avg_ratio", "dist_home_val_ln", "dist_avg_income_ln"]]
    vif_after = {col: vif(exog, col) for col in exog.columns}
    rec.log("替换 high_avg_ratio 后 VIF：" + str({k: round(v, 2) for k, v in vif_after.items()}))
    artifacts["vif_after"] = table_html(
        pd.DataFrame(sorted(vif_after.items(), key=lambda kv: -kv[1]), columns=["variable", "VIF"])
    )

    var_select = train[["avg_exp_ln", "Age", "high_avg_ratio", "dist_home_val_ln", "dist_avg_income_ln"]]
    rec.log("AIC 前向筛选（因变量 avg_exp_ln）：")
    linear_model6 = forward_select(var_select, "avg_exp_ln", rec)
    rec.log(f"筛选后 R² = {linear_model6.rsquared:.4f}")

    formula7 = """
    avg_exp_ln ~ dist_avg_income_ln + dist_home_val_ln +
    C(gender) + C(Ownrent) + C(Selfempl) + C(edu_class)
    """
    linear_model7 = ols(formula7, train).fit()
    rec.log(f"加入离散变量模型 R² = {linear_model7.rsquared:.4f}")

    formula8 = """
    avg_exp_ln ~ dist_avg_income_ln + dist_home_val_ln +
    C(Selfempl) + C(gender) * C(edu_class)
    """
    final_model = ols(formula8, train).fit()
    rec.log(f"最终模型（含性别×教育交互）R² = {final_model.rsquared:.4f}")
    rec.log(final_model.summary().as_text())
    artifacts["model_final"] = html.escape(final_model.summary().as_text())
    artifacts["r2_final"] = f"{final_model.rsquared:.4f}"

    # ------------------------------------------------------------------
    # 6. 样本外预测并保存
    # ------------------------------------------------------------------
    rec.section("6. 样本外预测结果")
    # 训练集中 edu_class 取值为 1/2/3，样本外出现 0，按 Notebook 口径归并为 1
    oos_data["edu_class"] = oos_data["edu_class"].replace({0: 1})
    oos_data["Pred_avg_exp"] = np.exp(final_model.predict(oos_data))
    pred_path = out_dir / "creditcard_exp_linear_regression.csv"
    oos_data.to_csv(pred_path, index=False, encoding="utf-8")
    rec.log(f"预测结果已保存：{pred_path}")
    rec.log(oos_data[["id", "Income", "edu_class", "Pred_avg_exp"]].head().to_string(index=False))
    rec.log(
        f"预测统计：均值 {oos_data['Pred_avg_exp'].mean():.2f}，"
        f"最小 {oos_data['Pred_avg_exp'].min():.2f}，最大 {oos_data['Pred_avg_exp'].max():.2f}"
    )
    artifacts["predictions"] = table_html(oos_data[["id", "Income", "edu_class", "Pred_avg_exp"]].head(10))

    # ------------------------------------------------------------------
    # 7. 正则化：岭回归 / LASSO / 弹性网络
    # ------------------------------------------------------------------
    rec.section("7. 正则化模型")
    continuous_cols = ["Income", "dist_home_val", "dist_avg_income"]
    raw_x = train[continuous_cols].copy()
    train_scale = (raw_x - raw_x.mean()) / raw_x.std()
    oos_scale = (oos_data[continuous_cols] - raw_x.mean()) / raw_x.std()
    train_scale["avg_exp"] = train["avg_exp"]
    ridge_sm = ols(
        "avg_exp ~ Income + dist_home_val + dist_avg_income", data=train_scale
    ).fit_regularized(alpha=1, L1_wt=0)
    rec.log("statsmodels 岭回归(alpha=1) 样本外预测：" + str(np.round(ridge_sm.predict(oos_scale)[:5], 2)))

    scale_cols = ["Age", "Income", "dist_home_val", "dist_avg_income"]
    scaler = StandardScaler().fit(train[scale_cols])
    X = scaler.transform(train[scale_cols])
    X_oos = scaler.transform(oos_data[scale_cols])
    y = train["avg_exp_ln"]

    alphas = np.logspace(-2, 3, 100, base=10)
    rcv = RidgeCV(alphas=alphas, cv=3).fit(X, y)
    rec.log(f"RidgeCV 最优 alpha={rcv.alpha_:.6f}，R²={rcv.score(X, y):.4f}")
    rec.log("RidgeCV 样本外预测(还原量纲)：" + str(np.round(np.exp(rcv.predict(X_oos)[:5]), 2)))
    artifacts["ridge_alpha"] = f"{rcv.alpha_:.6f}"
    artifacts["ridge_r2"] = f"{rcv.score(X, y):.4f}"

    ridge = Ridge()
    ridge_coefs = []
    for alpha in alphas:
        ridge.set_params(alpha=alpha)
        ridge.fit(X, y)
        ridge_coefs.append(ridge.coef_)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(alphas, ridge_coefs)
    ax.set_xscale("log")
    ax.set_xlabel("alpha")
    ax.set_ylabel("weights")
    ax.set_title("Ridge coefficients as a function of regularization")
    ax.axis("tight")
    fig_ridge = save_fig(out_dir, "07_ridge_trace.png")

    ridge.set_params(alpha=10)
    ridge.fit(X, y)
    rec.log(f"手动岭回归(alpha=10) R²={ridge.score(X, y):.4f}，系数={np.round(ridge.coef_, 4)}")
    rec.log("手动岭回归样本外预测：" + str(np.round(np.exp(ridge.predict(X_oos)[:5]), 2)))

    lasso_sm = ols(
        "avg_exp ~ Age + Income + dist_home_val + dist_avg_income", data=train
    ).fit_regularized(alpha=1, L1_wt=1)
    rec.log("statsmodels LASSO(alpha=1) 样本外预测：" + str(np.round(lasso_sm.predict(oos_data)[:5], 2)))

    lasso_alphas = np.logspace(-3, 0, 100, base=10)
    lcv = LassoCV(alphas=lasso_alphas, cv=10).fit(X, y)
    rec.log(f"LassoCV 最优 alpha={lcv.alpha_:.6f}，R²={lcv.score(X, y):.4f}")
    artifacts["lasso_alpha"] = f"{lcv.alpha_:.6f}"
    artifacts["lasso_r2"] = f"{lcv.score(X, y):.4f}"

    lasso = Lasso()
    lasso_coefs = []
    for alpha in lasso_alphas:
        lasso.set_params(alpha=alpha)
        lasso.fit(X, y)
        lasso_coefs.append(lasso.coef_)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(lasso_alphas, lasso_coefs)
    ax.set_xscale("log")
    ax.set_xlabel("alpha")
    ax.set_ylabel("weights")
    ax.set_title("Lasso coefficients as a function of regularization")
    ax.axis("tight")
    fig_lasso = save_fig(out_dir, "08_lasso_trace.png")

    lasso.set_params(alpha=0.02)
    lasso.fit(X, y)
    rec.log(f"手动 LASSO(alpha=0.02) R²={lasso.score(X, y):.4f}，系数={np.round(lasso.coef_, 4)}")
    rec.log("手动 LASSO 样本外预测：" + str(np.round(np.exp(lasso.predict(X_oos)[:5]), 2)))

    # sklearn 1.9+ 用 alphas=100 表示自动生成 100 个候选值（旧版参数 n_alphas 已移除）
    encv = ElasticNetCV(
        l1_ratio=[0.01, 0.1, 0.2, 0.4, 0.8, 0.95, 0.99, 1],
        alphas=100, n_jobs=-1, cv=4,
    ).fit(X, y)
    rec.log(
        f"ElasticNetCV 最优 l1_ratio={encv.l1_ratio_}，alpha={encv.alpha_:.6f}，"
        f"R²={encv.score(X, y):.4f}"
    )
    rec.log("ElasticNetCV 样本外预测：" + str(np.round(np.exp(encv.predict(X_oos)[:5]), 2)))
    artifacts["en_l1"] = str(encv.l1_ratio_)
    artifacts["en_alpha"] = f"{encv.alpha_:.6f}"
    artifacts["en_r2"] = f"{encv.score(X, y):.4f}"

    # ------------------------------------------------------------------
    # 8. 汇总报告
    # ------------------------------------------------------------------
    log_path = out_dir / "model_log.txt"
    log_path.write_text(rec.text(), encoding="utf-8")
    report_path = out_dir / "线性回归分析报告.html"
    report = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>客户价值预测（线性回归）· Python 迁移报告</title>
<style>
  body {{ margin: 0; background: #F7F8FA; color: #25313F;
         font-family: "Microsoft YaHei", "PingFang SC", sans-serif; line-height: 1.65; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 25px; margin-bottom: 4px; }}
  h1 span {{ color: #E87200; }}
  h2 {{ font-size: 17px; border-left: 4px solid #E87200; padding-left: 10px; margin-top: 30px; }}
  .sub {{ color: #7A8797; font-size: 13px; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
  .card {{ background: #fff; border: 1px solid #E8EDF3; border-radius: 10px; padding: 14px;
           box-shadow: 0 2px 10px rgba(30, 50, 80, .05); }}
  .card .k {{ font-size: 12px; color: #7A8797; }}
  .card .v {{ font-size: 22px; font-weight: 700; color: #D3004C; }}
  .panel {{ background: #fff; border: 1px solid #E8EDF3; border-radius: 10px;
            padding: 14px 18px; margin-bottom: 14px; }}
  figure {{ margin: 12px 0; }}
  figure img {{ max-width: 100%; border: 1px solid #EEF1F5; border-radius: 6px; }}
  figcaption {{ font-size: 12px; color: #7A8797; margin-top: 4px; }}
  pre {{ background: #F6F8FA; padding: 12px; border-radius: 6px; overflow-x: auto;
        font-size: 12px; line-height: 1.5; }}
  table.data {{ border-collapse: collapse; font-size: 12px; width: 100%; }}
  table.data th, table.data td {{ padding: 6px 9px; text-align: right; border-bottom: 1px solid #EDF1F5; }}
  table.data th {{ background: #F6F8FA; text-align: right; }}
  @media (max-width: 760px) {{ .cards {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <h1>客户价值预测（线性回归）<span>· Python 迁移报告</span></h1>
  <div class="sub">由 linear_regression_pipeline.py 自动生成 ｜ 数据源：{html.escape(str(data_dir))}</div>

  <div class="cards">
    <div class="card"><div class="k">训练集有效样本</div><div class="v">70</div></div>
    <div class="card"><div class="k">最终模型 R²</div><div class="v">{artifacts['r2_final']}</div></div>
    <div class="card"><div class="k">RidgeCV 最优 alpha</div><div class="v">{artifacts['ridge_alpha']}</div></div>
    <div class="card"><div class="k">LassoCV 最优 alpha</div><div class="v">{artifacts['lasso_alpha']}</div></div>
  </div>

  <h2>1. 数据与相关性</h2>
  <div class="panel">{artifacts['describe']}</div>
  <div class="panel"><b>Pearson 相关系数</b>{artifacts['corr']}
    <figure><img src="{fig_uri(fig_scatter)}"><caption>收入与月均信用卡支出的散点关系</caption></figure>
  </div>

  <h2>2. 线性回归与变量筛选</h2>
  <div class="panel"><b>简单线性回归 avg_exp ~ Income</b><pre>{artifacts['model_simple']}</pre></div>
  <div class="panel"><b>函数形式对比（R²）</b>{artifacts['r2_compare']}</div>

  <h2>3. 残差诊断与强影响点</h2>
  <div class="panel">
    <figure><img src="{fig_uri(fig_resid1)}"><caption>线性模型残差：存在明显异方差</caption></figure>
    <figure><img src="{fig_uri(fig_resid2)}"><caption>因变量取对数后残差</caption></figure>
    <figure><img src="{fig_uri(fig_resid3)}"><caption>因变量与自变量同时取对数</caption></figure>
    <figure><img src="{fig_uri(fig_qq)}"><caption>正态 Q-Q 图</caption></figure>
    <b>强影响点（|学生化残差| &gt; 2）</b>{artifacts['outliers']}
    <figure><img src="{fig_uri(fig_resid4)}"><caption>剔除强影响点后的残差</caption></figure>
  </div>

  <h2>4. 多重共线性与最终模型</h2>
  <div class="panel"><b>变换前 VIF</b>{artifacts['vif_before']}
    <b>使用 high_avg_ratio 后 VIF</b>{artifacts['vif_after']}</div>
  <div class="panel"><b>最终模型（含性别 × 教育等级交互项）</b><pre>{artifacts['model_final']}</pre></div>

  <h2>5. 样本外预测</h2>
  <div class="panel">{artifacts['predictions']}
    <div class="sub">完整 30 条预测结果：{html.escape(str(pred_path))}</div>
  </div>

  <h2>6. 正则化模型</h2>
  <div class="panel">
    <figure><img src="{fig_uri(fig_ridge)}"><caption>岭回归系数随 alpha 变化（岭迹图）</caption></figure>
    <figure><img src="{fig_uri(fig_lasso)}"><caption>LASSO 系数随 alpha 变化</caption></figure>
    <p>ElasticNetCV：最优 l1_ratio = {artifacts['en_l1']}，alpha = {artifacts['en_alpha']}，R² = {artifacts['en_r2']}</p>
  </div>
  <div class="sub">完整终端日志：{html.escape(str(log_path))}</div>
</div>
</body>
</html>"""
    report_path.write_text(report, encoding="utf-8")

    rec.section("完成")
    rec.log(f"预测结果：{pred_path}")
    rec.log(f"指标日志：{log_path}")
    rec.log(f"分析报告：{report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="线性回归客户价值预测 Notebook 的 Python 迁移版")
    parser.add_argument("--data-dir", type=Path, default=None, help="包含两份 CSV 的数据目录")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "outputs", help="结果输出目录")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.output_dir).resolve()
    run(data_dir, out_dir)


if __name__ == "__main__":
    main()
