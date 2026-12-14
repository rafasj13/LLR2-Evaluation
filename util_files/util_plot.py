from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DEFAULT_KNOWN_DRIFTS = {
    "incremental": [5000, 7000, 8000, 9000, 13000, 15000],
    "gradual": [5000, 7000, 8000, 9000, 13000, 15000],
    "sudden": [5000, 7000, 8000, 8666, 9000, 13000, 15000, 15666],
    "incremental_reocurring": [5000, 8000, 9000, 13000, 15000],
}

DEFAULT_METHOD_LABELS = {
    "LLR2": "LLR2",
    "LLR2-BH": "LLR2-BH",
    "SemiParametricLogLikelihood": "SPLL",
    "DiscriminativeDriftDetector2019": "D3",
    "KSWINDetector": "KSWIN",
    "BayesianNonparametricDetectionMethod": "BNDM",
}

DEFAULT_METHOD_COLORS = {
    "LLR2": "#1f77b4",
    "LLR2-BH": "#17becf",
    "SPLL": "#ff7f0e",
    "D3": "#2ca02c",
    "KSWIN": "#d62728",
    "BNDM": "#9467bd",
}

DEFAULT_LINESTYLES = {
    "LLR2": "-",
    "SPLL": "--",
    "D3": "-.",
    "KSWIN": (0, (1, 6)),
    "BNDM": (0, (1, 3)),
    "LLR2-BH": ":",
}
DEFAULT_METRICMAP = {
    'mtrd': 'MTRd',
    'mtd': 'MTD',
    'fa_count': 'False Alarms',
    'logl lpd': r"$\mathrm{lpd}_{0.99}\mathcal{L}(\boldsymbol{\theta})$",
    'time': 'Speed (ms)',
    'ndrifts': 'Drifts',
    'mtfa': 'MTFA'
}
DEFAULT_ORDER_METHODS = ["BNDM", "D3","KSWIN", "SPLL", "LLR2", "LLR2-BH"]

DEFAULT_PARAMETERS = {
    "LLR2": ["seed", "n_samples", "step", "threshold"],
    "LLR2-BH": ["seed", "n_samples", "step", "threshold", "fdr_on", "fdr_method"],
    "SemiParametricLogLikelihood": ["seed", "n_clusters", "n_samples", "threshold"],
    "DiscriminativeDriftDetector2019": ["seed", "n_reference_samples", "recent_samples_proportion", "threshold"],
    "KSWINDetector": ["seed", "alpha", "stat_size", "window_size"],
    "BayesianNonparametricDetectionMethod": ["seed", "const", "max_depth", "n_samples", "threshold"],
}


class ResultsPlotter:
    """Shared parsing, ranking, and plotting utilities for the notebooks.

    The class is intentionally configuration-driven so the notebooks can reuse the
    same logic for synthetic, FDR, and industrial experiments without copying
    nearly identical helper functions.
    """

    def __init__(
        self,
        *,
        known_drifts: Mapping[str, Sequence[int]] | None = None,
        method_labels: Mapping[str, str] | None = None,
        method_colors: Mapping[str, str] | None = None,
        method_order: Sequence[str] | None = None,
        metric_plotmap: Mapping[str, str] | None = None,
        default_parameters: Mapping[str, Sequence[str]] | None = None,
        linestyles: Mapping[str, str] | None = None,
    ):
        self.known_drifts = dict(known_drifts or DEFAULT_KNOWN_DRIFTS)
        self.method_labels = dict(method_labels or DEFAULT_METHOD_LABELS)
        self.method_colors = dict(method_colors or DEFAULT_METHOD_COLORS)
        self.method_order = list(method_order or DEFAULT_ORDER_METHODS)
        self.metric_plotmap = dict(metric_plotmap or DEFAULT_METRICMAP)
        self.default_parameters = {
            key: list(value) for key, value in (default_parameters or DEFAULT_PARAMETERS).items()
        }
        self.linestyles = dict(linestyles or DEFAULT_LINESTYLES)

    @staticmethod
    def _ensure_dir(path: str | os.PathLike[str]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _maybe_literal_eval(value):
        if isinstance(value, str):
            return ast.literal_eval(value)
        return value

    def parse_drifts(self, frame: pd.DataFrame, column: str = "drifts") -> pd.DataFrame:
        frame = frame.copy()
        if column in frame.columns and frame[column].apply(type).eq(str).any():
            frame[column] = frame[column].apply(self._maybe_literal_eval)
        return frame

    def parse_time_column(self, frame: pd.DataFrame, column: str = "time (s)") -> pd.DataFrame:
        frame = frame.copy()
        if column not in frame.columns:
            return frame

        if frame[column].apply(type).eq(str).any():
            frame[column] = frame[column].apply(
                lambda value: ast.literal_eval(value.replace("nan", "0.0")) if isinstance(value, str) else value
            )

        first_value = frame[column].iloc[0]
        is_scalar_time = isinstance(first_value, (int, float, np.integer, np.floating))

        if is_scalar_time:
            frame["processT"] = pd.to_numeric(frame[column], errors="coerce")
            frame["processT_std"] = np.nan
            frame["retrainT"] = np.nan
            frame["retrainT_std"] = np.nan
            return frame

        time_array = np.array(list(frame[column].values), dtype=float)
        frame["processT"] = time_array[:, 0, 0]
        frame["processT_std"] = time_array[:, 0, 1]
        frame["retrainT"] = time_array[:, 1, 0]
        frame["retrainT_std"] = time_array[:, 1, 1]
        return frame

    def add_lpd(
        self,
        frame: pd.DataFrame,
        *,
        ratio: float = 1.0,
        logl_col_dd: str = "logl (dd)",
        logl_col_no_dd: str = "logl (no-dd)",
    ) -> pd.DataFrame:
        frame = frame.copy()
        if ratio == 1:
            frame["lpd (logl)"] = (frame[logl_col_dd] - frame[logl_col_no_dd]) / frame["n_drifts"]
        else:
            frame["lpd (logl)"] = (frame[logl_col_dd] - frame[logl_col_no_dd]) * (1 - ratio) / (
                1 - pow(ratio, frame["n_drifts"])
            )
        return frame

    @staticmethod
    def calculate_drift_metrics(known_drifts: Sequence[int], detections: Sequence[int]):
        detection_times = []
        false_detections = []

        was_drift = False
        previous_drift = 0

        unique_timesteps = sorted(set(list(known_drifts) + list(detections)))
        for timestep in unique_timesteps:
            if timestep in known_drifts:
                was_drift = True
                previous_drift = timestep
            if timestep in detections:
                if was_drift:
                    detection_times.append(timestep - previous_drift)
                else:
                    false_detections.append(timestep)
                was_drift = False

        mtfa = (
            np.mean(np.array(false_detections[1:]) - np.array(false_detections[:-1]))
            if len(false_detections) > 1
            else np.nan
        )
        fa_count = len(false_detections)
        mtd = np.mean(detection_times) if len(detection_times) > 0 else np.nan
        mdr = 1 - len(detection_times) / len(known_drifts)
        mtr = mtfa / mtd * (1 - mdr)
        return mtd, mdr, mtr, mtfa, fa_count

    @staticmethod
    def calculate_industrial_drift_metrics(known_drift_areas: Sequence[Sequence[int]], detections: Sequence[int]):
        detection_times = []
        false_detections = []
        detections_abs = []

        intervals = [tuple(interval) for interval in known_drift_areas]
        interval_hits = [False] * len(intervals)
        detections = sorted(detections)

        for timestep in detections:
            matched_interval = None
            for idx, (start, end) in enumerate(intervals):
                if start <= timestep <= end:
                    matched_interval = idx
                    break

            if matched_interval is None:
                false_detections.append(timestep)
                continue

            if not interval_hits[matched_interval]:
                start, _ = intervals[matched_interval]
                detection_times.append(timestep - start)
                detections_abs.append(timestep)
                interval_hits[matched_interval] = True

        mtfa = (
            np.mean(np.array(false_detections[1:]) - np.array(false_detections[:-1]))
            if len(false_detections) > 1
            else np.nan
        )
        mtd = np.mean(detection_times) if len(detection_times) > 0 else np.nan
        mdr = 1 - sum(interval_hits) / len(intervals)
        mtr = mtfa / mtd * (1 - mdr)
        fa_count = len(false_detections)
        return mtd, mdr, mtr, mtfa, fa_count, detections_abs

    def prepare_results_frame(
        self,
        frame: pd.DataFrame,
        *,
        ratio: float = 1.0,
        parse_drifts: bool = True,
        parse_time: bool = True,
        drift_type: str | None = None,
        industrial_areas: Sequence[Sequence[int]] | None = None,
        compute_lpd: bool = True,
    ) -> pd.DataFrame:
        frame = frame.copy()
        if parse_drifts and "drifts" in frame.columns:
            frame = self.parse_drifts(frame)
            frame["n_drifts"] = frame["drifts"].apply(len)

        if parse_time and "time (s)" in frame.columns:
            frame = self.parse_time_column(frame)

        if compute_lpd and {"logl (dd)", "logl (no-dd)", "n_drifts"}.issubset(frame.columns):
            frame = self.add_lpd(frame, ratio=ratio)
        
        if industrial_areas is not None:
            for idx, row in frame.iterrows():
                mtd, mdr, mtr, mtfa, fa_count, first_drifts = self.calculate_industrial_drift_metrics(
                    industrial_areas, row["drifts"]
                    )
     
                frame.at[idx, 'mtd'] = mtd
                frame.at[idx, 'mdr'] = mdr
                frame.at[idx, 'mtr'] = mtr
                frame.at[idx, 'mtr_new'] = mtr/row['n_drifts'] if row['n_drifts'] > 0 else np.nan
                frame.at[idx, 'mtfa'] = mtfa
                frame.at[idx, 'fa_count'] = fa_count
                frame.at[idx, 'first_drifts'] = str(first_drifts)
                
        elif drift_type is not None:
            for idx, row in frame.iterrows():
                mtd, mdr, mtr, mtfa, fa_count = self.calculate_drift_metrics(
                    self.known_drifts[drift_type], row["drifts"]
                    )
                
                frame.at[idx, 'mtd'] = mtd
                frame.at[idx, 'mdr'] = mdr
                frame.at[idx, 'mtr'] = mtr
                frame.at[idx, 'mtr_new'] = mtr/row['n_drifts'] if row['n_drifts'] > 0 else np.nan
                frame.at[idx, 'mtfa'] = mtfa
                frame.at[idx, 'fa_count'] = fa_count
                
        return frame

    def sort_mtrd_with_nan(self, frame: pd.DataFrame) -> pd.DataFrame:
        is_candidate = frame["mtr_new"].isna() & (frame["mdr"] == 0)
        is_zero_ok = (~frame["mtr_new"].isna()) & (frame["mdr"] == 0)
        is_other = ~is_candidate & ~is_zero_ok

        candidates = frame[is_candidate].copy()
        base_zeros = frame[is_zero_ok].copy()
        others = frame[is_other].copy()

        base_zeros = base_zeros.sort_values(by=["mtr_new", "mtd"], ascending=[False, True]).reset_index(drop=True)
        others = (
            others.sort_values(by=["mdr", "mtr_new", "mtd"], ascending=[True, False, True], na_position="last")
            .reset_index(drop=True)
        )

        buckets = [[] for _ in range(len(base_zeros) + 1)]
        if not candidates.empty:
            candidates = candidates.sort_values(by=["mtd"]).reset_index(drop=True)
            anchor_mtd = base_zeros["mtd"].to_numpy()
            for _, candidate in candidates.iterrows():
                threshold = float(candidate["mtd"])
                mask = anchor_mtd > threshold
                position = int(np.argmax(mask)) if mask.any() else len(base_zeros)
                buckets[position].append(candidate)

        pieces = []
        for idx in range(len(base_zeros)):
            if buckets[idx]:
                pieces.append(pd.DataFrame(buckets[idx]))
            pieces.append(base_zeros.iloc[[idx]])
        if buckets[len(base_zeros)]:
            pieces.append(pd.DataFrame(buckets[len(base_zeros)]))

        zeros_block = pd.concat(pieces, ignore_index=True, sort=False) if pieces else candidates.reset_index(drop=True)
        return pd.concat([zeros_block, others], ignore_index=True, sort=False)

    @staticmethod
    def sort_mtfa(frame: pd.DataFrame) -> pd.DataFrame:
        stream = frame.copy()
        stream_nans = stream[stream["mtfa"].isna()]
        stream_valid = stream[~stream["mtfa"].isna()].sort_values(by=["mdr", "mtfa"], ascending=[True, False])
        stream_nans = stream_nans.sort_values(by=["mdr", "mtd"], ascending=[True, True])

        nan_first, nan_last = [], []
        for _, row in stream_nans.iterrows():
            if row["mdr"] > 0:
                nan_last.append(row)
            else:
                nan_first.append(row)

        joined = pd.concat([pd.DataFrame(nan_first), stream_valid, pd.DataFrame(nan_last)], axis=0).reset_index(drop=True)
        return joined


    def get_final_winners(self, data: pd.DataFrame, *, industrial: bool = False) -> pd.DataFrame:
        best_rows = []
        final_winners = []
        if industrial:
            grouping = data.groupby(["dataset", "method"])
            for _, group in grouping:
                sorted_stream = group.sort_values(by=["mdr","lpd (logl)"], ascending=[True,False]) 
                best_row = sorted_stream.iloc[0]
                best_rows.append(best_row)
            bestdf = pd.DataFrame(best_rows)
            
            for dataset, group in bestdf.groupby("dataset"):
                sorted_stream = group.sort_values(by=["mdr","lpd (logl)"], ascending=[True,False]).reset_index(drop=True).reset_index()
                sorted_stream['index'] = sorted_stream['index'] + 1
                final_winners.append(sorted_stream)

        else:
            grouping = data.groupby(["stream", "type", "method"])
            for _, group in grouping:
                best_row = self.sort_mtrd_with_nan(group).iloc[0]
                best_rows.append(best_row)
            best_df = pd.DataFrame(best_rows)

            for name, group in best_df.groupby(["stream", "type"]):
                sorted_group = self.sort_mtrd_with_nan(group).reset_index(drop=True).reset_index()
                sorted_group["index"] = sorted_group["index"] + 1
                final_winners.append(sorted_group)


        return pd.concat(final_winners, ignore_index=True)

    def build_ranking_outputs(
        self,
        final_winners: pd.DataFrame,
        industrial: bool = False,
    ):
        mapped_methods = list(dict.fromkeys(self.method_labels.values()))
        metrics = ["mtrd", "mtd", "mtfa", "fa_count", "logl lpd", "ndrifts", "time", "retrain"]
        base_count = {method: 0 for method in mapped_methods}
        radar_count = {metric: base_count.copy() for metric in metrics}
        ranking_list = []
        all_sorted = []

        if industrial:
            grouped = final_winners.groupby("dataset")
        else:
            grouped = final_winners.groupby(["type", "stream"])
        for name, group in grouped:       
            sorters = {
                "mtrd": self.sort_mtrd_with_nan(group).reset_index(drop=True),
                "mtd": group.sort_values(by=["mdr", "mtd"], ascending=[True, True]).reset_index(drop=True),
                "fa_count": group.sort_values(by=["mdr", "fa_count", "n_drifts"], ascending=[True, True, True]).reset_index(drop=True),
                "mtfa": self.sort_mtfa(group),
                "logl lpd": group.sort_values(by=["mdr", "lpd (logl)"], ascending=[True, False]).reset_index(drop=True),
                "ndrifts": group.sort_values(by=["mdr", "n_drifts"], ascending=[True, True]).reset_index(drop=True),
                "time": group.sort_values(by=["mdr", "processT"], ascending=[True, True]).reset_index(drop=True),
                "retrain": group.sort_values(by=["mdr", "retrainT"], ascending=[True, True]).reset_index(drop=True),
            }
        
            sorted_method = group.copy()
            str_processT = (group["processT"] * 1000).apply(lambda x: f"{x:.2f}")
            str_processT_std = (group["processT_std"] * 1000).apply(lambda x: f"{x:.2f}")
            sorted_method["processT"] = (str_processT + " ± " + str_processT_std)

            str_retrainT = group["retrainT"].apply(lambda x: f"{x:.2f}")
            str_retrainT_std = group["retrainT_std"].apply(lambda x: f"{x:.2f}")
            sorted_method["retrainT"] = ( str_retrainT + " ± " + str_retrainT_std)


            sorted_method["method"] = sorted_method["method"].replace(self.method_labels)
            sorted_method["method"] = pd.Categorical(sorted_method["method"], categories=self.method_order, ordered=True)
            sorted_method = sorted_method.sort_values(by=["method"]).reset_index(drop=True)
            all_sorted.append(sorted_method)

            ranking_table = pd.DataFrame(columns=metrics, index=self.method_order)
            if industrial:
                ranking_table["typestream"] =name 
            else:
                ranking_table["typestream"] = f"{name[0]}_{name[1]}"
            
            for metric in metrics:
                ranking_methods = sorters[metric]["method"].reset_index(drop=True)
                n = len(ranking_methods)
                for idx, method_name in ranking_methods.items():
                    method_name = self.method_labels[method_name]
                    radar_count[metric][method_name] += (n - idx) / n
                    ranking_table.loc[method_name, metric] = idx + 1
            ranking_list.append(ranking_table.copy())

        return ranking_list, radar_count, all_sorted

    def build_mdr_no_drift_summary(self,
        results,
        industrial):
        """
        Returns:
        - summary_by_group: dict[group_name][metric][method] -> percentage
        - metrics: list of metric keys to plot
        """
        detectors = list(self.default_parameters.keys())


        def _new_metric_dict(metrics_):
            return {m: {self.method_labels[mk]: 0.0 for mk in detectors} for m in metrics_}


        metrics = ["mdr_zero", "no_drift"]  # mdr_zero == all true drifts detected
        summary_by_group = {}

        if industrial:
            grouping = results.groupby("dataset")
        else:
            grouping = results.groupby("type")
            
        for drift_type, group in grouping:
            group_counts = _new_metric_dict(metrics)
            total_lens = {mk: 0 for mk in detectors}
            for method, group2 in group.groupby(["method"]):

                group_counts["mdr_zero"][self.method_labels[method[0]]] = float((group2["mdr"] == 0.0).sum())
                group_counts["no_drift"][self.method_labels[method[0]]] = float((group2["n_drifts"] == 0).sum())
                total_lens[self.method_labels[method[0]]] = len(group2)
            
            for mk, denom in total_lens.items():
                if denom > 0:
                    group_counts["mdr_zero"][mk] = 100.0 * group_counts["mdr_zero"][mk] / denom
                    group_counts["no_drift"][mk] = 100.0 * group_counts["no_drift"][mk] / denom

            summary_by_group[drift_type] = group_counts.copy()
        return summary_by_group, metrics

    def plot_synthetic_ranking(
        self,
        subplots,
        ranking_list,
        maptypestream,
        orderstreams,
        metricsorder,
        savepath="results/imgs/ranking_synthetic.pdf",
    ):
        _, axes = subplots
        plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14})
        axesflat = axes.flatten()
        for i in range(len(axesflat)):
            typestream = ranking_list[i]["typestream"].iloc[0]
            ax = axesflat[orderstreams[typestream]]
            rankdf = ranking_list[i].drop(columns=["typestream"])
            rankdf = rankdf[metricsorder]
            rankdf.columns = [self.metric_plotmap.get(col, col) for col in rankdf.columns]
            sns.heatmap(rankdf.astype(float), annot=True, fmt=".0f", cmap="YlGnBu", cbar=True, ax=ax)
            ax.set_title(maptypestream[typestream])
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va="center")
        plt.suptitle("\n", fontsize=5)
        plt.tight_layout()
        self._ensure_dir(savepath)
        plt.savefig(savepath, bbox_inches="tight", format="pdf")
        plt.show()

    def plot_aingura_ranking(
        self,
        ranking_list,
        maptypestream,
        orderstreams,
        metricsorder,
        savepath="results/imgs/ranking_aingura.pdf",
    ):
        plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13})
        fig = plt.figure(figsize=(13, 6))
        gs = fig.add_gridspec(2, 6, wspace=1.4, hspace=1)

        axes_by_order = [None] * 5
        axes_by_order[0] = fig.add_subplot(gs[0, 0:2])
        axes_by_order[1] = fig.add_subplot(gs[0, 2:4])
        axes_by_order[2] = fig.add_subplot(gs[0, 4:6])
        axes_by_order[3] = fig.add_subplot(gs[1, 1:3])
        axes_by_order[4] = fig.add_subplot(gs[1, 3:5])

        for i in range(5):
            typestream = ranking_list[i]["typestream"].iloc[0]
            ax = axes_by_order[orderstreams[typestream]]
            rankdf = ranking_list[i].drop(columns=["typestream"])
            rankdf = rankdf[metricsorder]
            rankdf.columns = [self.metric_plotmap.get(col, col) for col in rankdf.columns]
            sns.heatmap(rankdf.astype(float), annot=True, fmt=".0f", cmap="YlGnBu", cbar=True, ax=ax)
            ax.set_title(maptypestream[typestream])
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va="center")

        plt.suptitle(" ")
        plt.tight_layout()
        self._ensure_dir(savepath)
        plt.savefig(savepath, bbox_inches="tight", format="pdf")
        plt.show()


    def plot_radarchart(
        self,
        radar_count,
        categorieslist,
        vmax,
        savepath,
        box_anchor=(1.4, 0.35),
    ):  
        
        categories = [self.metric_plotmap[key] for key in categorieslist]
        n_cat = len(categories)
        method_values = {method: np.array([float(radar_count[value][method]) for value in categorieslist], dtype=float) for method in self.method_order}

        angles = np.linspace(0, 2 * np.pi, n_cat, endpoint=False)
        angles_plot = np.concatenate([angles, angles[:1]])

        fig = plt.figure(figsize=(6, 6))
        ax = plt.subplot(111, polar=True)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles), categories, fontsize=12)
        ax.fill(angles_plot, [vmax] * len(angles_plot), alpha=0.15, color="#7f7f7f", label="Optimal")

        for method in self.method_order:
            values = method_values[method]
            x = values * np.cos(np.linspace(0, 2 * np.pi, n_cat, endpoint=False))
            y = values * np.sin(np.linspace(0, 2 * np.pi, n_cat, endpoint=False))
            x_closed = np.concatenate([x, x[:1]])
            y_closed = np.concatenate([y, y[:1]])
            area = 0.5 * np.abs(np.dot(x_closed[:-1], y_closed[1:]) - np.dot(y_closed[:-1], x_closed[1:]))
            print(method, area)
            values_plot = np.concatenate([values, values[:1]])
            ax.plot(
                angles_plot,
                values_plot,
                linewidth=2,
                label=method,
                color=self.method_colors.get(method, "#7f7f7f"),
                linestyle=self.linestyles.get(method, "-"),
            )
            ax.fill(angles_plot, values_plot, alpha=0.15, color=self.method_colors.get(method, "#7f7f7f"))

        ax.set_ylim(0.0, vmax)
        ax.legend(loc="upper right", bbox_to_anchor=box_anchor, fontsize=11)
        plt.tight_layout()
        self._ensure_dir(savepath)
        plt.savefig(savepath, format="pdf")
        plt.show()

    def plot_mdr_no_drift_summary(
        self,
        summary_by_group,
        metrics,
        labels,
        industrial=False,
        save_dir="results/imgs",
        
    ):
        titles = {"mdr_zero": "All drifts detected", "no_drift": "No drifts detected"}
        if not summary_by_group:
            print("summary_by_group is empty.")
            return

        x = np.arange(1)
        n_methods = len(self.method_order)
        total_width = 1.0
        width = total_width / n_methods

        for group_name, group_data in summary_by_group.items():
            fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5), sharey=True)
            if len(metrics) == 1:
                axes = [axes]

            for ax, metric in zip(axes, metrics):
                values = np.array([group_data[metric].get(method, 0.0) for method in self.method_order], dtype=float)
                for i, method in enumerate(self.method_order):
                    offsets = x - total_width / 2 + i * width * 1.1 + width / 2
                    bars = ax.bar(
                        offsets,
                        values[i],
                        width=width,
                        color=self.method_colors.get(method, "#7f7f7f"),
                        edgecolor="k",
                        alpha=0.7,
                        linewidth=1.5,
                        label=method,
                    )
                    for bar in bars:
                        height = bar.get_height()
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            height + 0.8,
                            f"{height:.0f}%",
                            ha="center",
                            va="bottom",
                            fontsize=11,
                        )

                ax.set_xticks(x)
                ax.set_xticklabels([""], rotation=45, ha="right")
                ax.set_title(titles.get(metric, metric), fontsize=18)
                ax.set_xlabel("Method", fontsize=17)
                ax.set_ylabel("Configuration [%]", fontsize=17)
                ax.grid(axis="y", linestyle="-", alpha=0.3)
                ax.set_ylim(0, 110)
                ax.tick_params(axis="y", labelsize=17)

            axes[-1].legend(bbox_to_anchor=(1, 1), loc="upper left", fontsize=13)
            fig.suptitle(labels.get(group_name, group_name), fontsize=17)
            plt.tight_layout()
            
                
            if industrial:
                savepath = f"{save_dir}/aingura_configs_analysis_{group_name}.pdf"
            else:
                savepath = f"{save_dir}/synthetic_configs_analysis_{group_name}.pdf"

            self._ensure_dir(savepath)
            plt.savefig(savepath, format="pdf")
            plt.show()
            
    def compare_drifts(self, dataset, stream, methods, drift_areas, map_dataset, smooth=100, figsize=(15,9), textsize=15):
        
        no_dd = False
        plt.figure(figsize=figsize)
        plt.rcParams.update({'font.size': textsize, 'xtick.labelsize': textsize-1, 'ytick.labelsize': textsize-1})
        plt.title(f"{map_dataset[dataset['dataset'].values[0]]}. {self.method_labels[methods[0]]} vs {self.method_labels[methods[1]]}", fontsize=textsize)
        
        customleg = []
        for idx, method in dataset.iterrows():
            if method['method'] not in methods:
                continue
            
            seed = method['seed']
            params = self.default_parameters[method['method']]
            dict_params = {param: method.get(param, None) for param in params}
            print(dict_params)
            
            methodnam = method['method']
            logl = pd.read_csv(f"./results/networks2/aingura/{stream}/{methodnam}/drifts{seed}/logl_{seed}.csv")

            func = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            drifts = func(method['first_drifts'])
            if not no_dd:
                plt.plot(logl['logl (no-dd)'].rolling(window=smooth).mean(), color='gray', linewidth=2, label='No updated')
                no_dd = True
            
            color = self.method_colors[self.method_labels[method['method']]]
            for d in drifts:
                plt.axvline(x=d, color=color, linestyle='--', linewidth=2, alpha=0.8)
            
            mappedname = self.method_labels[method['method']]
            customleg.append(plt.Line2D([0], [0], color=color, linestyle='--', lw=2, label=f"{mappedname} (FA: {method['fa_count']})"))

        plt.ylabel("Log-Likelihood")
        plt.xlabel("Index")
        for d in drift_areas[stream]:
            plt.axvspan(d[0], d[1], color='red', alpha=0.05)
            plt.axvline(x=d[0], color='red', linewidth=1, linestyle='-', alpha=.2)
            plt.axvline(x=d[1], color='red', linewidth=1, linestyle='-', alpha=.2)
            
        customleg.append(plt.Line2D([0], [0], color='gray', lw=2, label='No updated'))
        plt.legend(handles=customleg,fontsize=textsize-2, ncol=3, loc="lower center",bbox_to_anchor=(0.5, -0.02), bbox_transform= plt.gcf().transFigure, frameon=False)
        plt.tight_layout()


DEFAULT_PLOTTER = ResultsPlotter()
