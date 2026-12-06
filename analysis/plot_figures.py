"""Regenerate the Murphy manuscript vector figures from the accompanying figure data."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

from revision_summary import summary as revision_summary
from whole_histories import whole_history_scores
from summarize import elapsed_time_estimates, read, shape_change


HERE = Path(__file__).resolve().parent
MM = 1 / 25.4
INK = "#233039"
SECONDARY = "#515d65"
GRID = "#e9edf0"
NEUTRAL = "#8c969c"
TRACKED = "#126b70"
TRACK_FILL = "#b5dbdc"
LOCAL = "#604394"
BERGER = "#ad6028"
NEIGHBOR_FILL = "#f4dec5"
GAP_FILL = "#e8e1f2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.labelsize": 8.4,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": .62,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.width": .55,
    "ytick.major.width": .55,
    "legend.fontsize": 7.6,
    "text.color": INK,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "path.simplify": False,
})


def read_csv(data, name):
    with (data / name).open() as source:
        return list(csv.DictReader(source))


def values(rows, key):
    return np.asarray([float(row[key]) for row in rows])


def figure(width, height):
    return plt.figure(figsize=(width * MM, height * MM), facecolor="white")


def panel(fig, x, y, label, title, subtitle=None):
    fig.text(x, y, f"({label})", ha="left", va="baseline", size=9.5, weight="bold")
    fig.text(x + .047, y, title, ha="left", va="baseline", size=8.4, weight="semibold")
    if subtitle:
        fig.text(x + .047, y - .069, subtitle, ha="left", va="baseline", size=7.7, color=SECONDARY)


def pdf(fig, out, name, title):
    fig.savefig(out / name, format="pdf", metadata={"Title": title, "Creator": "Matplotlib",
                                                       "CreationDate": None, "ModDate": None})
    plt.close(fig)


def legend(fig, handles, y, *, size=7.6, columns=None):
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.52, y), frameon=False,
               ncol=len(handles) if columns is None else columns, fontsize=size,
               columnspacing=1.65, handletextpad=.55, handlelength=1.65, borderaxespad=0.)


def experimental_field(data, measurements, out):
    example = read("fig1_outlines.json", data)["case"]
    tracking = read("movie_tracking.json", measurements)["cases"]
    pitch = read("cases.json", measurements)["pixel_um"]
    fig = figure(155, 67)
    panel(fig, .049, .92, "a", "Terrace cross-section")
    panel(fig, .552, .92, "b", "Locations of tracked mergers")
    profile = fig.add_axes([.057, .242, .447, .54], xlim=(-.20, 10.05), ylim=(-.34, 1.54))
    profile.set_axis_off()
    profile.add_patch(Rectangle((0, -.31), 10., .31, facecolor="#dbe2e7", edgecolor=NEUTRAL, lw=.7))
    x = np.array([0., 3.45, 3.83, 7.12, 7.50, 10.])
    surface = np.array([1., 1., .49, .49, 1., 1.])
    profile.fill_between(x, 0., surface, color=TRACK_FILL)
    profile.plot(x, surface, color=TRACKED, lw=1.35)
    profile.text(.25, -.155, "Silicon substrate", ha="left", va="center", size=8)
    profile.text(.30, .26, "PS-b-PMMA", ha="left", va="center", size=8)
    profile.annotate("Upper terrace", xy=(1.41, 1.01), xytext=(.19, 1.33), ha="left", va="center",
                     arrowprops={"arrowstyle": "-", "color": SECONDARY, "lw": .65}, fontsize=8)
    profile.text(5.45, .26, "Lower terrace\n(hole)", ha="center", va="center", size=8)
    profile.annotate("", xy=(8.67, 1.), xytext=(8.67, .49),
                     arrowprops={"arrowstyle": "<->", "color": INK, "lw": .8, "shrinkA": 0, "shrinkB": 0})
    profile.plot([7.11, 8.89], [.49, .49], lw=.55, ls=":", color=SECONDARY)
    profile.text(8.98, .745, r"$\Delta h$", va="center", size=8.6)

    field = fig.add_axes([.641, .255, .243, .243 * 155 / 67])
    field.set_aspect("equal")
    categories = [("another merger", "Another merger", "o", TRACKED),
                  ("movie end", "Movie end", "s", LOCAL),
                  ("scan or overlay boundary", "Scan edge", "^", BERGER)]
    for outcome, label, marker, color in categories:
        positions = pitch * np.asarray([case["seed_xy"] for case in tracking.values()
                                        if case["end_reason"] == outcome])
        field.scatter(*positions.T, label=label, marker=marker, s=13, color=color,
                      lw=.3, edgecolors="white", zorder=3)
    point = pitch * np.asarray(tracking[example]["seed_xy"])
    field.scatter(*point, marker="o", s=72, edgecolors=INK, facecolors="none",
                  lw=1., label="Fig. 2 example", zorder=4)
    field.set(xlim=(0, 20), ylim=(20, 0), xticks=(0, 10, 20), yticks=(0, 10, 20),
              xlabel="x (µm)", ylabel="y (µm)")
    field.set_axisbelow(True)
    field.grid(color=GRID, lw=.55)
    handles, _ = field.get_legend_handles_labels()
    legend(fig, handles, .048, size=7.5)
    pdf(fig, out, "fig_experimental_field.pdf", "Polymer terraces and the AFM analysis field")


def merge_outlines(data, out):
    source = json.loads((data / "fig1_outlines.json").read_text())
    panels = source["panels"]
    forecast = json.loads((data / "fig1_forecast.json").read_text())
    if forecast["case"] != source["case"] or forecast["frame"] != panels[1]["frame"]:
        raise ValueError("The illustrated forecast must match the observed case and exposure.")
    fig = figure(155, 62)
    width = .290
    display_height = (155 / 62) * width * (2.11 / 3.90)
    all_vertices = np.vstack([shape["vertices_um"] for p in panels for shape in p["outlines"]])
    origin = all_vertices.min(axis=0)

    def rotate(coordinates):
        return (np.asarray(coordinates) - origin)[:, ::-1]

    for i, (start, entry, title) in enumerate(zip((.038, .355, .672), panels,
                                                 ("Forecast starts", "Before next merger", "Next merger"))):
        minute = entry["minutes_from_first_joined_outline"]
        panel(fig, start, .912, "abc"[i], title, f"{minute:.2f} min" if i else "0 min")
        ax = fig.add_axes([start, .28, width, display_height])
        ax.set(xlim=(-.20, 3.70), ylim=(-.29, 1.82), aspect="equal")
        ax.set_axis_off()
        for shape in entry["outlines"]:
            if shape["role"] == "tracked":
                hull = rotate(shape["hull_vertices_um"])
                ax.add_patch(Polygon(hull, closed=True, ec="#9988b4", fc=GAP_FILL, lw=.7, ls=(0, (2.5, 2.2))))
                h = 100 * shape["hull_fraction_missing"]
                q = shape["elongation"]
                fig.text(start + .052, .225, rf"$H$ = {h:.1f}%      $Q$ = {q:.3f}", va="center", size=8.)
            neighbor = shape["role"] == "neighbor"
            ax.add_patch(Polygon(rotate(shape["vertices_um"]), closed=True, lw=1.0,
                                 ec=BERGER if neighbor else TRACKED,
                                 fc=NEIGHBOR_FILL if neighbor else TRACK_FILL))
        if i == 1:
            ax.add_patch(Polygon(rotate(forecast["vertices_um"]), closed=True, fill=False,
                                 ec=LOCAL, lw=1.25, ls=(0, (3.0, 1.9)), zorder=4))
        if i == 0:
            ax.plot([2.46, 3.46], [.10, .10], color=INK, lw=1.25, solid_capstyle="butt")
            ax.text(2.96, .015, "1 µm", ha="center", va="top", fontsize=7.6)
    for x in (.33, .647):
        fig.add_artist(Line2D([x, x], [.215, .90], transform=fig.transFigure, color=GRID, lw=.8))
    legend(fig, [Patch(ec=TRACKED, fc=TRACK_FILL, label="Tracked patch"),
                 Patch(ec=BERGER, fc=NEIGHBOR_FILL, label="Next neighbor"),
                 Patch(ec="#9988b4", fc=GAP_FILL, ls="--", label="Missing hull area"),
                 Line2D([], [], color=LOCAL, lw=1.25, ls=(0, (3.0, 1.9)), label="Forecast outline")], .086,
           size=7.2)
    pdf(fig, out, "fig01_merge_outlines.pdf", "Measured terrace outlines around a subsequent contact")


def scatter_axes(ax, limits, ticks):
    ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks)
    ax.plot(limits, limits, color=NEUTRAL, ls=(0, (3., 2.5)), lw=.7, zorder=1)
    ax.grid(color=GRID, lw=.55)


def fraction_losses(data, out):
    rows = read_csv(data, "fig2_losses.csv")
    fig = figure(155, 67)
    starts, width, base = (.092, .405, .718), .250, .235
    height = 155 / 67 * width
    series = (("measured", "Measured", TRACKED), ("forecast", "Curvature", LOCAL),
              ("uniform", "Uniform growth", "#846125"))
    axes = [fig.add_axes([x, base, width, height]) for x in starts]
    for i, (x0, ax, (key, label, color)) in enumerate(zip(starts, axes, series)):
        panel(fig, x0, .887, "abc"[i], label)
        scatter_axes(ax, (-15, 106), (0, 50, 100))
        x, y = values(rows, f"{key}_Q_loss_pct"), values(rows, f"{key}_H_loss_pct")
        ax.scatter(x, y, marker="o", s=17, color=color, alpha=.86, edgecolors="white", lw=.28, zorder=3)
        ax.scatter(np.median(x), np.median(y), marker="D", s=19, facecolor="white", edgecolor=INK, lw=.85, zorder=5)
        case = next(j for j, row in enumerate(rows) if row["case"] == "f92_p40_31")
        ax.scatter(x[case], y[case], marker="o", s=51, facecolor="none", edgecolor=INK, lw=.8, zorder=4)
        if i:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel(r"Indentation filled (% of initial $H$)", labelpad=6.)
    fig.text(.529, .113, r"Decrease in elongation (% of initial $Q$)", size=8.4, va="center", ha="center")
    legend(fig, [Line2D([], [], color=NEUTRAL, lw=.7, ls=(0, (3., 2.5)), label="Equal losses"),
                 Line2D([], [], color=INK, marker="D", markerfacecolor="white", ls="", ms=4.4, label="Marginal medians"),
                 Line2D([], [], color=INK, marker="o", markerfacecolor="none", ls="", ms=5.4, label="Figure 2 case")], .039)
    pdf(fig, out, "fig02_shape_retention.pdf", "Measured and forecast dent and elongation loss")


def area_comparison(data, measurements, out):
    inputs = read("cases.json", measurements)
    cases = inputs["cases"]
    observed = read("microscope_series.json.gz", measurements)
    tracking = read("movie_tracking.json", measurements)["cases"]
    computed = read("reference_forecasts.json.gz", measurements)
    archive = json.loads((data / "elapsed_time_comparison.json").read_text())
    rows = read_csv(data, "fig2_losses.csv")
    names = [r["case"] for r in rows]
    time_estimates = elapsed_time_estimates(cases, observed, tracking, archive, names)

    fig = figure(179, 77)
    panel(fig, .079, .934, "a", "Forecast area")
    panel(fig, .380, .934, "b", "Measured area")
    panel(fig, .697, .934, "c", "Whole-history error")
    axes = [fig.add_axes([x, .248, .241, .603]) for x in (.079, .380)]
    for ax in axes:
        scatter_axes(ax, (-1.35, 21.4), (0, 5, 10, 15, 20))
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel("Estimated change (pp)")
    fig.text(.350, .137, "Measured indentation change (pp of hull area)", ha="center", va="center")
    measured, local = [], []
    for name in names:
        age = cases[name]["last_age"]
        measured.append(shape_change(observed[name][0], observed[name][age])[2])
        scores = computed[name]["separate_hole_rate"]["scores"]
        local.append(shape_change(scores["0"], scores[str(age)])[2])
    imposed = read("observed_area_results.json", data)
    series = (
        ("uniform", "^", "#886626", "none", "Uniform growth", values(rows, "uniform_H_change_pp")),
        (None, "s", "#28718b", "none", "Other mergers", [time_estimates[n] for n in names]),
        ("curvature", "o", LOCAL, LOCAL, "Curvature", local),
    )
    for key, marker, color, fill, label, estimate in series:
        settings = dict(marker=marker, s=20, edgecolors=color, facecolors=fill, lw=.74, alpha=.83, zorder=3)
        axes[0].scatter(measured, estimate, label=label, **settings)
        if key is not None:
            changes = [shape_change(imposed[n][key]["first"], imposed[n][key]["last"])[2] for n in names]
            axes[1].scatter(measured, changes, **settings)
    report = whole_history_scores(measurements)
    error_ax = fig.add_axes([.728, .248, .244, .603])
    error_ax.set_axisbelow(True)
    error_ax.grid(axis="y", color=GRID)
    for j, (marker, color) in enumerate([("o", LOCAL), ("s", "#28718b"), ("^", "#886626")]):
        mean = report["means"][j]
        low, high = report["intervals"][:, j]
        error_ax.errorbar(j, mean, yerr=[[mean-low], [high-mean]], fmt=marker, capsize=3.3,
                          markersize=5.5, elinewidth=1.25, color=color, mfc=color if j == 0 else "white")
        error_ax.text(j, high+.18, f"{mean:.2f}", ha="center", va="bottom", size=7.6, color=color)
    error_ax.set(xlim=(-.49, 2.49), ylim=(0, 6.2), yticks=(0, 2, 4, 6), ylabel="Mean absolute error (pp)")
    error_ax.set_xticks([0, 1, 2], ["Curvature", "Other\nmergers", "Uniform\ngrowth"])
    error_ax.tick_params(axis="x", labelsize=7.0, length=0, pad=4)
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles=handles[::-1], loc="center", bbox_to_anchor=(.35, .050), frameon=False,
               ncol=3, fontsize=7.3, columnspacing=1.0, handletextpad=.2)
    pdf(fig, out, "fig_area_comparison.pdf", "Endpoint and whole-history indentation forecasts")



def calibration_profile(data, measurements, scan, out):
    separate = read("separate_hole_intervals.json", measurements)
    checks = read("calibration_checks.json", data)
    match = read("matched_calibration.json", measurements)
    period = read("cases.json", measurements)["exposure_s"]
    rate = separate["fit"]["B_um2_s"]
    fig = figure(155, 82)
    panel(fig, .101, .942, "a", "Rate from separate-hole growth")
    panel(fig, .605, .942, "b", "Sensitivity to the rate")
    left = fig.add_axes([.101, .228, .379, .648])
    right = fig.add_axes([.605, .228, .352, .648])
    for w, marker, color in ((0, "o", TRACKED), (1, "s", LOCAL), (2, "^", BERGER)):
        rows = [r for r in separate["intervals"] if r["window"] == w]
        x = np.array([2 * np.pi / r["mean_P_um"] for r in rows])
        v = [6e4 * r["delta_area_um2"] / (r["mean_P_um"] * r["frames"] * period) for r in rows]
        label = f"Frames {rows[0]['start']}–{rows[0]['end']}"
        left.scatter(x, v, marker=marker, s=12, color=color, alpha=.53, lw=0, label=label, zorder=3)
        x_fit = np.array([x.min(), x.max()])
        left.plot(x_fit, separate["fit"]["bulk_drive_nm_min"][w] - 6e4 * rate * x_fit, color=color, lw=1.12)
    left.axhline(0, color=NEUTRAL, ls=":", lw=.65)
    left.set(xlabel=r"Mean curvature, $2\pi/\bar P$ ($\mu$m$^{-1}$)",
             ylabel=r"Mean edge speed, $\Delta A/(\Delta t\,\bar P)$ (nm/min)")
    left.legend(loc="center", bbox_to_anchor=(.285, .062), bbox_transform=fig.transFigure,
                frameon=False, ncol=2, fontsize=7.0, borderaxespad=0., columnspacing=.8, handletextpad=.25)

    low, high = np.array(checks["within_film_B_95_um2_s"]) * 1e5
    right.axvspan(low, high, facecolor=TRACK_FILL, alpha=.50, zorder=0)
    right.axvline(rate * 1e5, color=TRACKED, lw=1.1, zorder=1)
    right.axvline(match["locked"]["phase_field"]["rate"] * 1e5, color=NEUTRAL, ls="--", lw=.95, zorder=1)
    x = [r["rate_um2_s"] * 1e5 for r in scan]
    for key, color, marker, label in (
        ("next_contact", LOCAL, "o", "All 29 forecasts"),
        ("later_starts", TRACKED, "s", "8 later starts"),
        ("28_min", BERGER, "^", "10 at 28 min"),
    ):
        right.plot(x, [r[key] for r in scan], marker=marker, ms=3.2, lw=1.,
                   label=label, color=color, zorder=3)
    right.set(xlim=(1.12, 3.62), ylim=(.45, 3.78), xticks=(1.5, 2., 2.5, 3., 3.5),
              xlabel=r"Curvature coefficient, $B$ ($10^{-5}\,\mu$m$^2$/s)",
              ylabel="Family-weighted error (pp of hull area)")
    right.legend(loc="center", bbox_to_anchor=(.772, .062), bbox_transform=fig.transFigure,
                 frameon=False, ncol=2, fontsize=7., borderaxespad=0., columnspacing=.85, handletextpad=.35)
    for ax in (left, right):
        ax.grid(color=GRID, lw=.55)
    pdf(fig, out, "fig_calibration_profile.pdf", "Separate-hole calibration and forecast sensitivity")


def relaxation_events(measurements, report, out):
    tracking = read("movie_tracking.json", measurements)["cases"]
    period = read("cases.json", measurements)["exposure_s"] / 60
    events, curve = report["first_events"], report["incidence"]
    fig = figure(155, 83)
    panel(fig, .108, .941, "a", "Which event comes first?")
    panel(fig, .606, .941, "b", "Shape at last separate frame")
    left = fig.add_axes([.108, .279, .362, .594])
    right = fig.add_axes([.606, .279, .326, .594])
    x = [r["age"] * period for r in curve]
    for key, color, style, label in (
        ("half", TRACKED, "-", "Half filling confirmed"),
        ("contact", BERGER, "--", "Collision before half filling"),
    ):
        left.step(x, [100 * r[key] for r in curve], where="post", lw=1.3, color=color, ls=style, label=label)
    ticks = (0, 10, 20, 30, 40, 50)
    left.set(xlim=(0, 55.5), ylim=(0, 70), xticks=ticks, yticks=(0, 20, 40, 60),
             xlabel="Minutes from first scored outline", ylabel="Cumulative incidence (%)")
    left.grid(color=GRID, lw=.55)
    fig.text(.087, .118, "At risk", size=7., ha="right", va="center")
    for position in ticks:
        count = sum(e["age"] * period >= position for e in events)
        left.text(position, -.273, str(count), transform=left.get_xaxis_transform(),
                  ha="center", va="center", fontsize=7.)
    left.legend(loc="center", bbox_to_anchor=(.302, .04), bbox_transform=fig.transFigure,
                frameon=False, ncol=2, fontsize=6.8, borderaxespad=0., columnspacing=.85,
                handletextpad=.35, handlelength=1.55)

    scatter_axes(right, (-6, 103), (0, 25, 50, 75, 100))
    right.set(xlabel=r"Elongation lost (% of initial $Q$)", ylabel=r"Indentation filled (% of initial $H$)")
    for endpoint, marker, color, fill, label in (
        ("another merger", "o", TRACKED, TRACKED, "Another merger observed"),
        ("movie end", "D", BERGER, "none", "Still separate at movie end"),
    ):
        rows = [shape_change(t["first_shape"], t["last_shape"])[:2] for t in tracking.values()
                if t["end_reason"] == endpoint]
        dent, elongation = np.asarray(rows).T
        right.scatter(elongation, dent, marker=marker, s=16, edgecolor=color, facecolor=fill,
                      lw=.74, alpha=.84, label=label, zorder=3)
    right.legend(loc="center", bbox_to_anchor=(.777, .081), bbox_transform=fig.transFigure,
                 frameon=False, ncol=1, fontsize=7.0, borderaxespad=0., handletextpad=.4)
    pdf(fig, out, "fig_relaxation_events.pdf", "Competing events and elongation in the complete image cohort")


def model_comparison(data, measurements, out):
    rows = read_csv(data, "fig3_predictions.csv")
    summaries = read_csv(data, "fig3_uncertainty.csv")
    evidence = read("revision_evidence.json", data)
    reference = read("reference_forecasts.json.gz", measurements)
    joint = read("two_stage_uncertainty.json", measurements)["comparison"]
    exterior_color = "#28718b"
    fig = figure(155, 123)
    left, right, width, base = .125, .596, .375, .422
    height = 155 / 123 * width
    axes = [fig.add_axes([x, base, width, height]) for x in (left, right)]
    for i, (x0, ax, key, title) in enumerate(zip((left, right), axes, ("next_contact", "later_64"),
                                                 ("Before next contact", "28 min"))):
        cohort = [row for row in rows if row["cohort"] == key]
        panel(fig, x0, .922, "ab"[i], f"{title}  (n = {len(cohort)})")
        scatter_axes(ax, (-1, 20.4), (0, 5, 10, 15, 20))
        measured = values(cohort, "observed_H_change_pp")
        local = values(cohort, "local_H_change_pp")
        berger = values(cohort, "interior_H_change_pp")
        exterior = []
        for row in cohort:
            series = reference[row["case"]]["exterior"]["scores"]
            exterior.append(shape_change(series["0"], series[row["ages_in_frames"]])[2])
        low, high = np.min([local, berger, exterior], axis=0), np.max([local, berger, exterior], axis=0)
        ax.vlines(measured, low, high, color="#a6adb3", lw=.60, zorder=2)
        ax.scatter(measured, local, color=LOCAL, s=19, marker="o", linewidth=.3, edgecolor="white", zorder=4)
        ax.scatter(measured, berger, color=BERGER, s=24, marker="^", linewidth=.3, edgecolor="white", zorder=4)
        ax.scatter(measured, exterior, edgecolor=exterior_color, facecolor="none", s=20,
                   marker="s", linewidth=.7, zorder=5)
        if i:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Predicted change (pp of hull area)", labelpad=6.)
    fig.text(.548, .336, "Measured change (pp of hull area)", ha="center", va="center", size=8.4)
    legend(fig, [Line2D([], [], color=LOCAL, marker="o", ms=4.5, ls="", label="Local curvature"),
                 Line2D([], [], color=BERGER, marker="^", ms=5.0, ls="", label="Interior pressure"),
                 Line2D([], [], color=exterior_color, marker="s", ms=4., markerfacecolor="none",
                        ls="", label="Exterior pressure"),
                 Line2D([], [], color=NEUTRAL, lw=.7, ls=(0, (3., 2.5)), label="Perfect prediction")], .976)
    panel(fig, left, .264, "c", "Family-weighted error difference")
    ax = fig.add_axes([.270, .073, .688, .168])
    ax.set(xlim=(-1.1, 3.65), ylim=(-.3, 3.3), yticks=[2.6, .4],
           yticklabels=["Before next contact", "28 min"], xticks=[-1, 0, 1, 2, 3])
    ax.axvline(0., color=NEUTRAL, lw=.7, ls=(0, (3., 2.5)))
    ax.xaxis.grid(color=GRID, lw=.55)
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    for j, row in enumerate(summaries):
        cohort = [r for r in rows if r["cohort"] == row["cohort"]]
        differences = {}
        for r in cohort:
            series = reference[r["case"]]["exterior"]["scores"]
            error = abs(shape_change(series["0"], series[r["ages_in_frames"]])[2] - float(r["observed_H_change_pp"]))
            differences.setdefault(r["dependence_block"], []).append(error)
        exterior_point = np.mean([np.mean(err) for err in differences.values()]) - float(row["local_mae_pp"])
        intervals = ((float(row["advantage_pp"]), float(row["joint_ci_lower_pp"]),
                      float(row["joint_ci_upper_pp"]), BERGER, "^"),
                     (exterior_point, *(joint["exterior"]["rival_minus_local_pp_95"] if j == 0
                                        else evidence["exterior_64_joint_interval_pp"]), exterior_color, "s"))
        for k, (point, lo, hi, color, marker) in enumerate(intervals):
            ax.errorbar(point, 3 - 2.2 * j - .8 * k, xerr=[[point - lo], [hi - point]], color=color,
                        marker=marker, ms=3.5, lw=1., capsize=2.1, zorder=4)
    ax.set_xlabel("Pressure error minus local-curvature error (pp of hull area)", labelpad=3.)
    pdf(fig, out, "fig03_model_comparison.pdf", "Local-curvature and pressure-driven forecasts")


def size_censoring(data, out):
    rows = read_csv(data, "figS1_half_fill.csv")
    info = json.loads((data / "figS1_scaling.json").read_text())
    fig = figure(126, 77)
    ax = fig.add_axes([.142, .175, .82, .636])
    for row in rows:
        dent_length = float(row["dent_length_um"])
        lo, hi = float(row["lower_minutes"]), row["upper_minutes"]
        if hi:
            hi = float(hi)
            ax.vlines(dent_length, lo, hi, color=TRACKED, lw=.95, zorder=4)
            ax.scatter(dent_length, math.sqrt(lo * hi), color=TRACKED, s=12, zorder=5)
        else:
            ax.annotate("", (dent_length, lo * 1.19), (dent_length, lo), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", lw=.8, color=SECONDARY, shrinkA=0, shrinkB=0, mutation_scale=6.5))
    certain = [float(row["dent_length_um"]) for row in rows if row["upper_minutes"]]
    x = np.geomspace(min(certain), max(certain), 130)
    curves = [(info["fits"]["free"], INK, "-", "Fitted exponent"),
              (info["fits"]["fixed"]["2"], LOCAL, (0, (4., 2.5)), "Square law"),
              (info["fits"]["fixed"]["3"], BERGER, (0, (1.1, 2.4)), "Cubic law")]
    handles = [Line2D([], [], marker="o", color=TRACKED, ms=4.0, ls="", label="Confirmed interval"),
               Line2D([], [], marker="^", color=SECONDARY, ms=4.0, ls="", label="Right-censored")]
    for model, color, style, label in curves:
        time = model["median_minutes_at_reference_size"] * (x / model["reference_length_um"]) ** model["exponent"]
        line, = ax.plot(x, time, color=color, ls=style, lw=.94, label=label, zorder=2)
        handles.append(line)
    ax.set(xscale="log", yscale="log", xlim=(.234, 1.60), ylim=(1.24, 64),
           xlabel="Initial indentation length (µm)", ylabel="Time to half filling (min)")
    ax.set_xticks([.25, .35, .5, .7, 1, 1.4])
    ax.set_yticks([2, 5, 10, 20, 50])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_minor_formatter(NullFormatter())
        axis.set_tick_params(which="minor", length=0)
    ax.grid(color=GRID, lw=.55)
    legend(fig, handles, .907, size=7.3, columns=3)
    pdf(fig, out, "figS1_size_censoring.pdf", "Size dependence of measured half-fill times")


def graphical_abstract(data, measurements, out):
    example = read("fig1_outlines.json", data)["case"]
    paths = read("whole_histories.json.gz", measurements)[example]
    dt_minutes = read("cases.json", measurements)["exposure_s"] / 60
    time = np.arange(len(paths["measured"])) * dt_minutes
    report = whole_history_scores(measurements)
    fig = figure(150, 60)
    fig.text(.055, .885, "Separate-hole growth predicts the rate of junction filling",
             fontsize=11.4, weight="semibold", color=INK)
    fig.text(.055, .803, "PS-b-PMMA at 200 °C   ·   AFM measurements from Murphy et al. (2023)",
             fontsize=7.5, color=SECONDARY)
    trace = fig.add_axes([.118, .201, .337, .438])
    trace.set_title("One merger", loc="left", fontweight="semibold", fontsize=8.4, pad=4)
    trace.plot(time, 100 * np.asarray(paths["curvature"]), color=LOCAL, lw=1.45,
               label="Forecast", zorder=3)
    trace.scatter(time, 100 * np.asarray(paths["measured"]), color=TRACKED, s=5.7,
                  linewidths=0, label="Measured", zorder=4)
    trace.set(xlabel="Time from initial outline (min)", ylabel="Dent (% of hull area)",
              xlim=(-.4, 17.9), xticks=(0, 5, 10, 15), ylim=(5.6, 18.5), yticks=(7, 12, 17))
    trace.grid(axis="y", color=GRID, lw=.6)
    trace.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.1,
                 borderpad=.05, handletextpad=.35, labelspacing=.25)
    errors = fig.add_axes([.672, .201, .278, .438])
    errors.set_title("54 mergers (95% intervals)", loc="left", fontweight="semibold", fontsize=8.4, pad=4)
    for position, (value, interval, color) in enumerate(
            zip(report["means"], report["intervals"].T, (LOCAL, TRACKED, BERGER))):
        lo, hi = interval
        errors.errorbar(value, position, xerr=[[value-lo], [hi-value]], fmt="o",
                        color=color, ms=4.5, capsize=2.5, lw=1.1)
    errors.set(xlim=(0, 6), xticks=(0, 2, 4, 6), ylim=(2.55, -.55),
               yticks=(0, 1, 2), yticklabels=("Curvature", "Other mergers", "Uniform growth"),
               xlabel="Mean error (percentage points)")
    errors.tick_params(axis="y", length=0, labelsize=7.)
    errors.grid(axis="x", color=GRID, lw=.6)
    fig.savefig(out, format="pdf", metadata={"Title": "Predicting junction filling in a terraced polymer film",
                "Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "figure_data")
    parser.add_argument("--measurements", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    parser.add_argument("--graphical-abstract", type=Path, help="Also write the separate journal graphic to this PDF.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    experimental_field(args.data, args.measurements, args.output)
    merge_outlines(args.data, args.output)
    fraction_losses(args.data, args.output)
    report = revision_summary(args.measurements, args.data)
    calibration_profile(args.data, args.measurements, report["rate_scan"], args.output)
    area_comparison(args.data, args.measurements, args.output)
    relaxation_events(args.measurements, report, args.output)
    model_comparison(args.data, args.measurements, args.output)
    size_censoring(args.data, args.output)
    if args.graphical_abstract:
        graphical_abstract(args.data, args.measurements, args.graphical_abstract)


if __name__ == "__main__":
    main()
